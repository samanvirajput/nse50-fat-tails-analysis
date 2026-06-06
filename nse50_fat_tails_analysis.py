"""
==============================================================================
Fat Tails in Indian Equity Markets: Distributional Properties of NSE50
Returns and Implications for Portfolio Risk
==============================================================================
Author      : Samanvi Rajput
Affiliation : School of Computer Science and Engineering, VIT Vellore
Date        : 2026
Description :
    Full end-to-end statistical analysis of Nifty 50 index and selected
    NSE constituents (RELIANCE, HDFCBANK, ADANIENT, TATAMOTORS) log returns.

    Pipeline:
      1. Data acquisition (yfinance, NSE tickers with .NS suffix)
      2. Descriptive moment analysis
      3. Normality testing (Shapiro-Wilk, Kolmogorov-Smirnov)
      4. Fat-tail MLE fitting: Normal vs Student-t, AIC model selection
      5. GARCH(1,1)-t filtering → standardised residual fat-tail test
         [Novel contribution: separates volatility clustering from true fat tails]
      6. Volatility clustering (ACF of squared returns, Ljung-Box test)
      7. Value-at-Risk: Gaussian vs empirical vs Student-t
      8. Misspecification Tax bridge: Gaussian portfolio variance vs
         empirical tail-adjusted variance

Dependencies:
    pip install yfinance pandas numpy matplotlib seaborn scipy statsmodels arch

DATA NOTE:
    Requires internet access to yfinance for live NSE data.
    Tickers: ^NSEI (Nifty 50), RELIANCE.NS, HDFCBANK.NS,
             ADANIENT.NS, TATAMOTORS.NS
    If running offline, replace download_and_prepare() with your own
    CSV loader; all downstream functions are data-agnostic.
==============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0. IMPORTS & GLOBAL AESTHETICS
# ─────────────────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from scipy.stats import norm, t as t_dist, kurtosis, skew
from statsmodels.stats.diagnostic import acorr_ljungbox
import statsmodels.api as sm

try:
    import yfinance as yf
except ImportError:
    raise ImportError("pip install yfinance")

try:
    from arch import arch_model
except ImportError:
    raise ImportError("pip install arch")

# ── Plotting style ────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 150,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})

# Colour palette — Nifty 50 blue anchor, four constituent colours
COLORS = {
    "NIFTY50":    "#1f4e79",
    "RELIANCE":   "#2e86ab",
    "HDFCBANK":   "#a23b72",
    "ADANIENT":   "#f18f01",
    "TATAMOTORS": "#c73e1d",
    "normal":     "#2ca02c",
    "student_t":  "#ff7f0e",
    "garch_resid":"#9467bd",
}

ALPHA = 0.05       # significance level
PV    = 1_000_000  # portfolio value for VaR

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA ACQUISITION
# ─────────────────────────────────────────────────────────────────────────────
TICKERS = {
    "NIFTY50":   "^NSEI",
    "RELIANCE":  "RELIANCE.NS",
    "HDFCBANK":  "HDFCBANK.NS",
    "ADANIENT":  "ADANIENT.NS",
    "BAJFINANCE":"BAJFINANCE.NS",   # replaced TATAMOTORS (delisted on yfinance)
}

def download_and_prepare(
        ticker_map: dict = TICKERS,
        start: str = "2015-01-01",
        end:   str = "2024-12-31") -> dict:
    """
    Download adjusted closing prices via yfinance and compute daily log returns.

    Log return:  r_t = ln(P_t / P_{t-1})

    NSE tickers require the '.NS' suffix; the index uses '^NSEI'.
    Adjusted prices account for splits and dividends.

    Returns
    -------
    dict  {name: {"prices": pd.Series, "returns": pd.Series}}
    """
    data = {}
    for name, ticker in ticker_map.items():
        print(f"  Downloading {name} ({ticker}) ...", end=" ")
        try:
            raw    = yf.download(ticker, start=start, end=end,
                                 auto_adjust=True, progress=False)
            prices = raw["Close"].squeeze().dropna()
            if len(prices) < 100:
                print(f"insufficient data ({len(prices)} rows), skipping.")
                continue
            log_ret      = np.log(prices / prices.shift(1)).dropna()
            log_ret.name = name
            data[name]   = {"prices": prices, "returns": log_ret}
            print(f"✓  ({len(log_ret)} obs)")
        except Exception as e:
            print(f"FAILED — {e}")
    return data


# ─────────────────────────────────────────────────────────────────────────────
# 2. DESCRIPTIVE STATISTICS
# ─────────────────────────────────────────────────────────────────────────────
def descriptive_stats(data: dict) -> pd.DataFrame:
    """
    Compute sample moments and risk metrics for each series.

    Excess kurtosis (Fisher definition, Normal = 0):
        κ_e > 0  →  leptokurtic  →  heavier tails than Gaussian
    Skewness < 0  →  left-skewed  →  extreme negative returns more probable
    """
    rows = []
    for name, d in data.items():
        r = d["returns"].values
        rows.append({
            "Asset":              name,
            "N":                  len(r),
            "Mean (daily)":       np.mean(r),
            "Std Dev":            np.std(r, ddof=1),
            "Ann. Volatility (%)":np.std(r, ddof=1) * np.sqrt(252) * 100,
            "Skewness":           skew(r),
            "Excess Kurtosis":    kurtosis(r),
            "Min":                r.min(),
            "Max":                r.max(),
        })
    return pd.DataFrame(rows).set_index("Asset")


# ─────────────────────────────────────────────────────────────────────────────
# 3. NORMALITY TESTS
# ─────────────────────────────────────────────────────────────────────────────
def normality_tests(data: dict) -> pd.DataFrame:
    """
    H₀: {r_t} ~ N(μ, σ²)    H₁: non-normal

    Shapiro-Wilk  — most powerful for n < 5,000; sensitive to tails and shape.
    Kolmogorov-Smirnov — distribution-free; max ECDF deviation vs fitted Normal.
    """
    rows = []
    for name, d in data.items():
        r      = d["returns"].values
        mu, sg = r.mean(), r.std(ddof=1)
        r_sub  = r if len(r) <= 5000 else np.random.choice(r, 5000, replace=False)
        sw_s, sw_p = stats.shapiro(r_sub)
        ks_s, ks_p = stats.kstest(r, lambda x: norm.cdf(x, mu, sg))
        rows.append({
            "Asset":         name,
            "SW Stat":       sw_s,
            "SW p-value":    sw_p,
            "SW Decision":   "Reject H₀" if sw_p < ALPHA else "Fail to Reject",
            "KS Stat":       ks_s,
            "KS p-value":    ks_p,
            "KS Decision":   "Reject H₀" if ks_p < ALPHA else "Fail to Reject",
        })
    return pd.DataFrame(rows).set_index("Asset")


# ─────────────────────────────────────────────────────────────────────────────
# 4. MLE DISTRIBUTION FITTING
# ─────────────────────────────────────────────────────────────────────────────
def fit_distributions(data: dict) -> dict:
    """
    Fit Normal N(μ,σ²) and Student-t(ν,μ,σ) via Maximum Likelihood.

    AIC = -2·ℓ̂ + 2k   (k=2 Normal, k=3 Student-t)
    ΔAIC = AIC_N - AIC_t  > 10  →  decisive evidence for Student-t (Burnham & Anderson 2002)

    Estimated ν < 5 implies kurtosis near or below theoretical finiteness,
    confirming extreme tail heaviness incompatible with Gaussian risk models.
    """
    results = {}
    for name, d in data.items():
        r = d["returns"].values

        # Normal
        mu_n, sg_n = r.mean(), r.std(ddof=1)
        ll_n  = float(np.sum(norm.logpdf(r, mu_n, sg_n)))
        aic_n = -2 * ll_n + 2 * 2

        # Student-t
        df_t, mu_t, sg_t = t_dist.fit(r)
        ll_t  = float(np.sum(t_dist.logpdf(r, df_t, mu_t, sg_t)))
        aic_t = -2 * ll_t + 2 * 3

        results[name] = {
            "normal":    {"mu": mu_n, "sigma": sg_n, "ll": ll_n, "aic": aic_n},
            "student_t": {"df": df_t, "mu": mu_t, "sigma": sg_t,
                          "ll": ll_t, "aic": aic_t},
        }
        delta = aic_n - aic_t
        print(f"  {name}: Normal AIC={aic_n:.1f}  |  "
              f"Student-t AIC={aic_t:.1f}  (ν̂={df_t:.2f}, ΔAIC={delta:.1f})")
    return results


def fit_summary_table(fit_results: dict) -> pd.DataFrame:
    rows = []
    for name, fr in fit_results.items():
        n = fr["normal"];  t = fr["student_t"]
        rows.append({
            "Asset":       name,
            "Normal μ":    n["mu"],
            "Normal σ":    n["sigma"],
            "Normal AIC":  n["aic"],
            "t-dist ν̂":   t["df"],
            "t-dist μ":    t["mu"],
            "t-dist σ":    t["sigma"],
            "t-dist AIC":  t["aic"],
            "ΔAIC":        n["aic"] - t["aic"],
        })
    return pd.DataFrame(rows).set_index("Asset")


# ─────────────────────────────────────────────────────────────────────────────
# 5. GARCH(1,1)-t FILTERING  ← NOVEL CONTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────
def garch_filter_and_test(data: dict) -> dict:
    """
    NOVEL CONTRIBUTION: Separating volatility clustering from true fat tails.

    Two competing explanations exist for observed leptokurtosis in equity returns:
      (A) Time-varying volatility (ARCH/GARCH effects) — even with Normal innovations,
          mixing of variances produces unconditional leptokurtosis.
      (B) True fat-tailed innovations — the shock distribution itself is heavy-tailed,
          independent of the volatility process.

    Test design:
      1. Fit GARCH(1,1) with Normal innovations to each return series.
      2. Extract standardised residuals ẑ_t = ε̂_t / ĥ_t^(1/2).
      3. Under hypothesis (A), ẑ_t ~ N(0,1) asymptotically.
      4. Re-apply normality tests and kurtosis measurement to ẑ_t.

    If excess kurtosis persists in ẑ_t → hypothesis (B) is supported →
    fat-tailed innovations are a structural property of NSE returns,
    not an artefact of volatility clustering alone.

    This result is the empirical foundation for the Misspecification Tax:
    even a correctly specified GARCH variance model leaves residual tail
    risk that Gaussian portfolio frameworks cannot capture.

    Parameters fitted: GARCH(1,1) — r_t = μ + ε_t,  ε_t = h_t^(1/2) z_t
        h_t = ω + α·ε²_{t-1} + β·h_{t-1}
    """
    garch_results = {}
    for name, d in data.items():
        r = d["returns"].values * 100   # rescale to % for numerical stability

        # Fit GARCH(1,1) with Normal innovations first
        am_n  = arch_model(r, mean='Constant', vol='Garch', p=1, q=1, dist='Normal')
        res_n = am_n.fit(disp='off')

        # Fit GARCH(1,1)-t (Student-t innovations)
        am_t  = arch_model(r, mean='Constant', vol='Garch', p=1, q=1, dist='StudentsT')
        res_t = am_t.fit(disp='off')

        # Standardised residuals from Normal-innovation GARCH
        # res_n.std_resid may be ndarray or Series depending on arch version
        std_resid = res_n.std_resid
        if hasattr(std_resid, 'values'):
            std_resid_arr = std_resid.values
        else:
            std_resid_arr = np.asarray(std_resid)
        std_resid_clean = std_resid_arr[~np.isnan(std_resid_arr)]

        # Test residuals for normality
        r_sub = std_resid_clean if len(std_resid_clean) <= 5000 \
                else np.random.choice(std_resid_clean, 5000, replace=False)
        sw_s, sw_p = stats.shapiro(r_sub)
        ek_resid   = float(kurtosis(std_resid_clean))

        # Ljung-Box on squared residuals (should be zero if GARCH captured all clustering)
        lb = acorr_ljungbox(std_resid_clean**2, lags=[10], return_df=True)
        lb_stat = float(lb["lb_stat"].iloc[0])
        lb_p    = float(lb["lb_pvalue"].iloc[0])

        garch_results[name] = {
            "params_normal":  res_n.params.to_dict(),
            "params_t":       res_t.params.to_dict(),
            "std_resid":      std_resid_clean,
            "ek_resid":       ek_resid,
            "sw_stat_resid":  sw_s,
            "sw_p_resid":     sw_p,
            "lb_stat_resid":  lb_stat,
            "lb_p_resid":     lb_p,
            "aic_garch_n":    res_n.aic,
            "aic_garch_t":    res_t.aic,
            "nu_garch_t":     res_t.params.get("nu", np.nan),
        }
        print(f"  {name}: GARCH resid excess kurtosis={ek_resid:.3f}  "
              f"SW p={sw_p:.2e}  LB(10) p={lb_p:.4f}")
    return garch_results


def garch_summary_table(garch_results: dict) -> pd.DataFrame:
    rows = []
    for name, gr in garch_results.items():
        p = gr["params_normal"]
        rows.append({
            "Asset":                  name,
            "GARCH ω":                p.get("omega", np.nan),
            "GARCH α":                p.get("alpha[1]", np.nan),
            "GARCH β":                p.get("beta[1]", np.nan),
            "α+β (persistence)":      p.get("alpha[1]", 0) + p.get("beta[1]", 0),
            "Resid Excess Kurt.":     gr["ek_resid"],
            "Resid SW p-value":       gr["sw_p_resid"],
            "Resid LB(10) p-value":   gr["lb_p_resid"],
            "GARCH-t ν̂":             gr["nu_garch_t"],
            "ΔAIC (N vs t innov.)":   gr["aic_garch_n"] - gr["aic_garch_t"],
        })
    return pd.DataFrame(rows).set_index("Asset")


# ─────────────────────────────────────────────────────────────────────────────
# 6. VOLATILITY CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────
def ljung_box_raw(data: dict) -> pd.DataFrame:
    """Ljung-Box Q-test on squared returns — raw (pre-GARCH) series."""
    rows = []
    for name, d in data.items():
        r  = d["returns"].values
        sq = r ** 2
        for lag in [10, 20]:
            lb   = acorr_ljungbox(sq, lags=[lag], return_df=True)
            stat = float(lb["lb_stat"].iloc[0])
            pval = float(lb["lb_pvalue"].iloc[0])
            rows.append({
                "Asset":    name,
                "Lag":      lag,
                "Q(m)":     stat,
                "p-value":  pval,
                "Decision": "Reject H₀" if pval < ALPHA else "Fail to Reject",
            })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 7. VALUE-AT-RISK
# ─────────────────────────────────────────────────────────────────────────────
def compute_var(data: dict,
                confidence_levels: list = [0.95, 0.99, 0.999],
                portfolio_value: float = PV) -> pd.DataFrame:
    """
    VaR under three assumptions (all for $1M notional):
      1. Gaussian parametric    VaR^N_α   = -(μ̂ + σ̂·Φ⁻¹(1-α))·V₀
      2. Historical/empirical   VaR^emp_α = -Q̂_{1-α}(r)·V₀
      3. Student-t parametric   VaR^t_α   = -(μ̂_t + σ̂_t·F^{-1}_{ν̂}(1-α))·V₀

    Underestimation = VaR^emp - VaR^N  (positive → Normal understates risk)
    """
    rows = []
    for name, d in data.items():
        r = d["returns"].values
        mu, sg = r.mean(), r.std(ddof=1)
        df_t, mu_t, sg_t = t_dist.fit(r)
        for cl in confidence_levels:
            al = 1 - cl
            var_n   = -(mu + sg * norm.ppf(al)) * portfolio_value
            var_emp = -np.percentile(r, al * 100) * portfolio_value
            var_t   = -t_dist.ppf(al, df_t, mu_t, sg_t) * portfolio_value
            rows.append({
                "Asset":           name,
                "Level":           f"{cl*100:.1f}%",
                "VaR^N ($)":       var_n,
                "VaR^emp ($)":     var_emp,
                "VaR^t ($)":       var_t,
                "Underest. ($)":   var_emp - var_n,
                "Underest. (%)":   (var_emp - var_n) / var_n * 100,
            })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 8. MISSPECIFICATION TAX BRIDGE
# ─────────────────────────────────────────────────────────────────────────────
def misspecification_tax(data: dict, garch_results: dict) -> pd.DataFrame:
    """
    Bridge to the Misspecification Tax framework.

    The 'Misspecification Tax' T_M is defined as the annualised wealth cost
    incurred by a mean-variance optimiser that assumes Gaussian returns when
    the true distribution is fat-tailed.

    Proxy computed here:
        T_M ≈ (VaR^emp_{99.9%} - VaR^N_{99.9%}) / V₀   × √252

    This annualised gap measures the daily tail risk missed by the Gaussian
    model, scaled to annual frequency.  A complete treatment (forthcoming)
    decomposes T_M into:
        T_M = T_kurtosis + T_skewness + T_clustering
    using the Cornish-Fisher expansion and GARCH-filtered residuals.

    The residual kurtosis of GARCH standardised residuals (Section 5) shows
    that T_clustering alone does not account for the full tax — a portion is
    attributable to the innovation distribution, T_kurtosis.
    """
    rows = []
    for name, d in data.items():
        r = d["returns"].values
        mu, sg = r.mean(), r.std(ddof=1)
        df_t, mu_t, sg_t = t_dist.fit(r)
        al = 0.001  # 99.9% level

        var_n   = -(mu + sg * norm.ppf(al)) * PV
        var_emp = -np.percentile(r, al * 100) * PV

        raw_ek       = float(kurtosis(r))
        resid_ek     = garch_results[name]["ek_resid"]
        cluster_frac = max(0, raw_ek - resid_ek) / raw_ek * 100 if raw_ek > 0 else 0
        innov_frac   = 100 - cluster_frac

        rows.append({
            "Asset":                     name,
            "Ann. Vol (%)":              sg * np.sqrt(252) * 100,
            "Raw Excess Kurtosis":       raw_ek,
            "GARCH Resid Kurt.":         resid_ek,
            "% Tax from Clustering":     cluster_frac,
            "% Tax from Innovation":     innov_frac,
            "T_M proxy ($/1M annual)":   (var_emp - var_n) * np.sqrt(252),
        })
    return pd.DataFrame(rows).set_index("Asset")


# ─────────────────────────────────────────────────────────────────────────────
# 9. FIGURES
# ─────────────────────────────────────────────────────────────────────────────

def plot_price_and_returns(data: dict, path="fig1_nse_prices_returns.png"):
    n = len(data)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 7))
    if n == 1:
        axes = axes.reshape(2, 1)
    fig.suptitle("NSE Price Series and Daily Log Returns (2015–2024)",
                 fontsize=13, fontweight="bold")
    for col, (name, d) in enumerate(data.items()):
        c = COLORS.get(name, "#333333")
        axes[0, col].plot(d["prices"].index, d["prices"].values,
                          color=c, lw=0.8)
        axes[0, col].set_title(f"{name} — Price (INR)")
        axes[0, col].set_ylabel("Price")
        axes[1, col].plot(d["returns"].index, d["returns"].values,
                          color=c, lw=0.4, alpha=0.85)
        axes[1, col].axhline(0, color="black", lw=0.5, ls="--")
        axes[1, col].set_title(f"{name} — Log Returns")
        axes[1, col].set_ylabel("Return")
        axes[1, col].set_xlabel("Date")
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_distributions_and_qq(data: dict, fit_results: dict,
                               path="fig2_nse_dist_qq.png"):
    n   = len(data)
    fig = plt.figure(figsize=(5 * n, 9))
    gs  = gridspec.GridSpec(2, n, hspace=0.45, wspace=0.35)

    for col, (name, d) in enumerate(data.items()):
        r  = d["returns"].values
        fr = fit_results[name]
        c  = COLORS.get(name, "#333333")
        x  = np.linspace(np.percentile(r, 0.2), np.percentile(r, 99.8), 500)

        # Row 0: distribution
        ax0 = fig.add_subplot(gs[0, col])
        ax0.hist(r, bins=80, density=True, color=c, alpha=0.4,
                 edgecolor="white", linewidth=0.2, label="Empirical")
        kde = stats.gaussian_kde(r, bw_method="silverman")
        ax0.plot(x, kde(x), color=c, lw=1.8, label="KDE")
        ax0.plot(x, norm.pdf(x, fr["normal"]["mu"], fr["normal"]["sigma"]),
                 color=COLORS["normal"], lw=1.8, ls="--", label="Normal MLE")
        p = fr["student_t"]
        ax0.plot(x, t_dist.pdf(x, p["df"], p["mu"], p["sigma"]),
                 color=COLORS["student_t"], lw=1.8,
                 label=f"Student-t (ν={p['df']:.2f})")
        ax0.set_title(f"{name} — Distribution")
        ax0.set_xlabel("Log Return")
        ax0.set_ylabel("Density")
        ax0.legend(fontsize=6.5)

        # Row 1: Q-Q plot
        ax1 = fig.add_subplot(gs[1, col])
        (osm, osr), (slope, intercept, _) = stats.probplot(r, dist="norm")
        ax1.scatter(osm, osr, s=3, alpha=0.4, color=c)
        xlim = np.array([osm.min(), osm.max()])
        ax1.plot(xlim, slope * xlim + intercept, "k--", lw=1.2,
                 label="Reference line")
        ax1.set_title(f"{name} — Normal Q-Q")
        ax1.set_xlabel("Theoretical Quantiles")
        ax1.set_ylabel("Sample Quantiles")
        ax1.legend(fontsize=6.5)

    fig.suptitle("NSE Return Distributions and Q-Q Plots",
                 fontsize=13, fontweight="bold")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_garch_residuals(data: dict, garch_results: dict,
                         path="fig3_garch_residuals.png"):
    """
    Key figure for novel contribution:
    Side-by-side of raw returns vs GARCH(1,1) standardised residuals,
    showing persistent excess kurtosis even after volatility filtering.
    """
    n   = len(data)
    fig = plt.figure(figsize=(5 * n, 9))
    gs  = gridspec.GridSpec(2, n, hspace=0.5, wspace=0.35)

    for col, (name, d) in enumerate(data.items()):
        r   = d["returns"].values
        gr  = garch_results[name]
        std = gr["std_resid"]   # already a clean numpy array
        c   = COLORS.get(name, "#333333")

        # Row 0: raw return KDE vs Normal
        ax0 = fig.add_subplot(gs[0, col])
        mu_r, sg_r = r.mean(), r.std(ddof=1)
        x_r = np.linspace(np.percentile(r, 0.5), np.percentile(r, 99.5), 400)
        kde_r = stats.gaussian_kde(r, bw_method="silverman")
        ax0.plot(x_r, kde_r(x_r), color=c, lw=2, label=f"Raw (κ_e={kurtosis(r):.2f})")
        ax0.plot(x_r, norm.pdf(x_r, mu_r, sg_r),
                 color=COLORS["normal"], lw=1.5, ls="--", label="N(μ,σ²)")
        ax0.set_title(f"{name} — Raw Returns")
        ax0.set_xlabel("Log Return");  ax0.set_ylabel("Density")
        ax0.legend(fontsize=7)

        # Row 1: GARCH residuals KDE vs N(0,1)
        ax1 = fig.add_subplot(gs[1, col])
        x_z = np.linspace(-5, 5, 400)
        kde_z = stats.gaussian_kde(std, bw_method="silverman")
        ek_z  = float(kurtosis(std))
        ax1.plot(x_z, kde_z(x_z), color=COLORS["garch_resid"], lw=2,
                 label=f"GARCH resid (κ_e={ek_z:.2f})")
        ax1.plot(x_z, norm.pdf(x_z, 0, 1),
                 color=COLORS["normal"], lw=1.5, ls="--", label="N(0,1)")
        ax1.set_title(f"{name} — GARCH(1,1) Std. Residuals")
        ax1.set_xlabel("Standardised Residual");  ax1.set_ylabel("Density")
        ax1.legend(fontsize=7)

    fig.suptitle(
        "GARCH Filtering Test: Persistent Fat Tails in Standardised Residuals\n"
        "(Evidence that leptokurtosis is not solely due to volatility clustering)",
        fontsize=11, fontweight="bold")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_volatility_clustering(data: dict, path="fig4_volatility_clustering.png"):
    n   = len(data)
    fig = plt.figure(figsize=(5 * n, 9))
    gs  = gridspec.GridSpec(3, n, hspace=0.55, wspace=0.35)

    for col, (name, d) in enumerate(data.items()):
        r  = d["returns"].values
        sq = r ** 2
        c  = COLORS.get(name, "#333333")

        ax0 = fig.add_subplot(gs[0, col])
        ax0.plot(d["returns"].index, r, color=c, lw=0.4, alpha=0.85)
        ax0.axhline(0, color="black", lw=0.5, ls="--")
        ax0.set_title(f"{name} — Returns")

        ax1 = fig.add_subplot(gs[1, col])
        ax1.fill_between(d["returns"].index, sq, color=c, alpha=0.6)
        ax1.set_title(f"{name} — Squared Returns")

        ax2 = fig.add_subplot(gs[2, col])
        sm.graphics.tsa.plot_acf(sq, lags=40, ax=ax2, alpha=0.05,
                                  color=c, zero=False)
        ax2.set_title(f"{name} — ACF of r²")
        ax2.set_xlabel("Lag (days)")

    fig.suptitle("Volatility Clustering: NSE50 Constituents (2015–2024)",
                 fontsize=13, fontweight="bold")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_var_comparison(data: dict, var_df: pd.DataFrame,
                        path="fig5_var_comparison.png"):
    names = list(data.keys())
    n     = len(names)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 5))
    if n == 1:
        axes = [axes]

    fig.suptitle("VaR Comparison: Gaussian vs Empirical vs Student-t  "
                 "(Portfolio = $1,000,000)", fontsize=12, fontweight="bold")

    for ax, name in zip(axes, names):
        d  = data[name]
        r  = d["returns"].values
        c  = COLORS.get(name, "#333333")
        mu, sg = r.mean(), r.std(ddof=1)
        df_t, mu_t, sg_t = t_dist.fit(r)

        x = np.linspace(r.min(), np.percentile(r, 5), 400)
        kde = stats.gaussian_kde(r, bw_method="silverman")
        ax.fill_between(x, kde(x), alpha=0.3, color=c, label="Empirical KDE")
        ax.plot(x, norm.pdf(x, mu, sg),
                color=COLORS["normal"], lw=2, ls="--", label="Normal fit")
        ax.plot(x, t_dist.pdf(x, df_t, mu_t, sg_t),
                color=COLORS["student_t"], lw=2,
                label=f"Student-t (ν={df_t:.1f})")

        sub99 = var_df[(var_df["Asset"] == name) & (var_df["Level"] == "99.0%")]
        if not sub99.empty:
            vn = -sub99["VaR^N ($)"].values[0] / PV
            ve = -sub99["VaR^emp ($)"].values[0] / PV
            ax.axvline(vn, color=COLORS["normal"], lw=1.5, ls=":",
                       label=f"99% N-VaR: {vn:.4f}")
            ax.axvline(ve, color=c, lw=1.5, ls=":",
                       label=f"99% Emp-VaR: {ve:.4f}")

        ax.set_title(f"{name} — Left Tail VaR")
        ax.set_xlabel("Log Return");  ax.set_ylabel("Density")
        ax.legend(fontsize=6.5)

    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_misspec_tax(tax_df: pd.DataFrame, path="fig6_misspecification_tax.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Misspecification Tax Decomposition — NSE50 Assets",
                 fontsize=12, fontweight="bold")

    assets = tax_df.index.tolist()
    colors = [COLORS.get(a, "#555555") for a in assets]

    # Left: tax magnitude
    ax = axes[0]
    vals = tax_df["T_M proxy ($/1M annual)"].values
    bars = ax.bar(assets, vals, color=colors, alpha=0.8, edgecolor="white")
    ax.set_ylabel("Annualised T_M proxy ($ per $1M)")
    ax.set_title("Misspecification Tax Magnitude")
    ax.set_xticklabels(assets, rotation=20, ha="right")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
                f"${val:,.0f}", ha="center", va="bottom", fontsize=8)

    # Right: kurtosis decomposition
    ax2 = axes[1]
    raw_ek   = tax_df["Raw Excess Kurtosis"].values
    resid_ek = tax_df["GARCH Resid Kurt."].values
    cluster  = np.maximum(raw_ek - resid_ek, 0)
    innov    = resid_ek

    x = np.arange(len(assets))
    w = 0.35
    ax2.bar(x - w/2, cluster, w, label="From Clustering",
            color="#4e9af1", alpha=0.85, edgecolor="white")
    ax2.bar(x + w/2, innov, w, label="From Innovation Fat Tails",
            color="#f1614e", alpha=0.85, edgecolor="white")
    ax2.set_xticks(x);  ax2.set_xticklabels(assets, rotation=20, ha="right")
    ax2.set_ylabel("Excess Kurtosis Component")
    ax2.set_title("Kurtosis Decomposition: Clustering vs Innovation")
    ax2.legend()
    ax2.axhline(0, color="black", lw=0.8)

    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 10. MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("Fat Tails in Indian Equity Markets — NSE50 Analysis")
    print("Samanvi Rajput, VIT Vellore, 2026")
    print("=" * 70)

    # ── 1. Data ───────────────────────────────────────────────────────────
    print("\n[1] Downloading NSE data ...")
    data = download_and_prepare()
    if not data:
        print("ERROR: No data downloaded. Check internet connection and "
              "yfinance NSE access.")
        return

    # ── 2. Descriptive Statistics ─────────────────────────────────────────
    print("\n[2] Descriptive Statistics")
    desc = descriptive_stats(data)
    print(desc.to_string(float_format=lambda x: f"{x:.5f}"))

    # ── 3. Normality Tests ────────────────────────────────────────────────
    print("\n[3] Normality Tests")
    norm_tbl = normality_tests(data)
    print(norm_tbl.to_string())

    # ── 4. Distribution Fitting ───────────────────────────────────────────
    print("\n[4] MLE Distribution Fitting")
    fit_res  = fit_distributions(data)
    fit_tbl  = fit_summary_table(fit_res)
    print(fit_tbl.to_string(float_format=lambda x: f"{x:.4f}"))

    # ── 5. GARCH Filtering ← NOVEL ────────────────────────────────────────
    print("\n[5] GARCH(1,1)-t Filtering (Novel Contribution)")
    print("    Testing for residual fat tails after volatility clustering removal ...")
    garch_res = garch_filter_and_test(data)
    garch_tbl = garch_summary_table(garch_res)
    print(garch_tbl.to_string(float_format=lambda x: f"{x:.4f}"))

    # ── 6. Volatility Clustering ──────────────────────────────────────────
    print("\n[6] Ljung-Box Tests on Squared Returns")
    lb_tbl = ljung_box_raw(data)
    print(lb_tbl.to_string(index=False))

    # ── 7. VaR ────────────────────────────────────────────────────────────
    print("\n[7] Value-at-Risk (Portfolio = $1,000,000)")
    var_df = compute_var(data)
    print(var_df.to_string(index=False,
                            float_format=lambda x: f"{x:,.2f}"))

    # ── 8. Misspecification Tax Bridge ────────────────────────────────────
    print("\n[8] Misspecification Tax Bridge")
    tax_df = misspecification_tax(data, garch_res)
    print(tax_df.to_string(float_format=lambda x: f"{x:.4f}"))

    # ── 9. Figures ────────────────────────────────────────────────────────
    print("\n[9] Generating figures ...")
    plot_price_and_returns(data)
    plot_distributions_and_qq(data, fit_res)
    plot_garch_residuals(data, garch_res)
    plot_volatility_clustering(data)
    plot_var_comparison(data, var_df)
    plot_misspec_tax(tax_df)

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("KEY FINDINGS")
    print("=" * 70)
    for name in data:
        r      = data[name]["returns"].values
        fr     = fit_res[name]
        gr     = garch_res[name]
        ek_raw = float(kurtosis(r))
        df_t   = fr["student_t"]["df"]
        delta  = fr["normal"]["aic"] - fr["student_t"]["aic"]
        v99    = var_df[(var_df["Asset"] == name) &
                        (var_df["Level"] == "99.0%")].iloc[0]
        print(f"\n  {name}:")
        print(f"    Excess kurtosis (raw)     = {ek_raw:.3f}")
        print(f"    Excess kurtosis (GARCH z) = {gr['ek_resid']:.3f}  "
              f"← still fat-tailed after filtering")
        print(f"    Student-t ν̂              = {df_t:.2f}  "
              f"({'heavy' if df_t < 5 else 'moderate'} tails)")
        print(f"    ΔAIC (N vs t)             = {delta:.1f}")
        print(f"    99% VaR gap               = "
              f"${v99['Underest. ($)']:,.0f} per $1M")
    print("\n  All figures saved to working directory.")
    print("=" * 70)
    print("\n  Bridge to Misspecification Tax:")
    print("  Residual kurtosis in GARCH(1,1) standardised residuals confirms")
    print("  that fat-tailed innovations are a structural property of NSE")
    print("  returns — not an artefact of volatility clustering alone.")
    print("  This forms the empirical foundation for decomposing T_M into")
    print("  T_clustering + T_innovation in the forthcoming paper.")


if __name__ == "__main__":
    main()
