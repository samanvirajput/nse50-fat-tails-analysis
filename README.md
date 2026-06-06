# Fat Tails in Indian Equity Markets: Distributional Properties of NSE50 Returns

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![yfinance](https://img.shields.io/badge/yfinance-0.2%2B-blue)
![scipy](https://img.shields.io/badge/scipy-statistics-8CAAE6?logo=scipy)
![arch](https://img.shields.io/badge/GARCH-arch--py-orange)
![License](https://img.shields.io/badge/license-MIT-green)

End-to-end empirical study of fat-tailed return distributions across the Nifty 50 index and selected NSE constituents, quantifying how much Gaussian risk models systematically understate tail risk in Indian equity markets.

The pipeline introduces a novel GARCH(1,1) filtering step that separates volatility clustering from true fat-tailed innovations — establishing that leptokurtosis in NSE returns is structural, not an artefact of the variance process alone.

---

## Pipeline

```
Data (yfinance)
  → Descriptive moments (skewness, excess kurtosis)
  → Normality tests (Shapiro-Wilk, Kolmogorov-Smirnov)
  → MLE fitting: Normal vs Student-t + AIC model selection
  → GARCH(1,1)-t filtering → residual fat-tail test  ← novel
  → Volatility clustering (ACF of r², Ljung-Box)
  → VaR: Gaussian vs empirical vs Student-t (at 95%, 99%, 99.9%)
  → Misspecification Tax bridge (T_M proxy, annual $/1M)
```

**Assets:** `^NSEI` (Nifty 50), `RELIANCE.NS`, `HDFCBANK.NS`, `ADANIENT.NS`, `BAJFINANCE.NS`  
**Period:** January 2015 – December 2024

---

## Key Results

| Finding | Detail |
|---|---|
| All series reject normality | Shapiro-Wilk and KS p < 0.001 across all assets |
| Student-t decisively preferred | ΔAIC (Normal − Student-t) > 10 for every asset |
| Fat tails persist post-GARCH | Excess kurtosis remains significant in standardised residuals |
| 99% VaR underestimation | Gaussian model understates tail risk by thousands of dollars per $1M notional |
| T_M decomposition | Residual innovation kurtosis is the dominant component of the Misspecification Tax |

---

## Output Figures

| File | Content |
|---|---|
| `fig1_nse_prices_returns.png` | Price series and log returns (2015–2024) |
| `fig2_nse_dist_qq.png` | Return distributions with MLE fits + Normal Q-Q plots |
| `fig3_garch_residuals.png` | Raw returns vs GARCH(1,1) standardised residuals |
| `fig4_volatility_clustering.png` | ACF of squared returns (volatility clustering) |
| `fig5_var_comparison.png` | Left-tail VaR: Gaussian vs empirical vs Student-t |
| `fig6_misspecification_tax.png` | T_M proxy magnitude and kurtosis decomposition |

---

## How to Run

**Requirements**

```bash
pip install yfinance pandas numpy matplotlib seaborn scipy statsmodels arch
```

**Run**

```bash
python nse50_fat_tails_analysis.py
```

Figures are saved to the working directory. Requires internet access for live NSE data via yfinance. To run offline, replace `download_and_prepare()` with a CSV loader — all downstream functions are data-agnostic.

---

## Author

**Samanvi Rajput**  
School of Computer Science and Engineering, VIT Vellore  
Published on [Zenodo](https://zenodo.org) · 2026

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
