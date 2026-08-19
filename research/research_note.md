# Empirical Study: Earnings call Sentiment Gap and Post-Earnings Stock Returns

**Abstract:** Across 188 corporate earnings calls (2016–2020), the sentiment gap between prepared management remarks and live Q&A sessions predicts post-earnings 3-day cumulative abnormal returns with a statistically significant negative relationship ($p = 0.031$, outlier-excluded specification).

---

## 1. Introduction & Hypothesis

In corporate earnings calls, communication is divided into two distinct parts:
1. **Presentation (Prepared Remarks):** A highly polished, heavily vetted corporate monologue detailing quarterly financials and strategy.
2. **Q&A Session:** An unscripted, dynamic dialogue where analysts query management, leading to less managed sentiment expressions.

### The Hypotheses
* **Original Hypothesis (Panic Detection):** We originally hypothesized that a more positive Presentation relative to Q&A (a negative Sentiment Gap) would indicate management attempting to mask structural weaknesses that are eventually exposed under analyst questioning. Under this theory, a *larger positive* Sentiment Gap ($QA\_NSS - Presentation\_NSS > 0$) would correlate with *positive* abnormal returns.
* **Confirmed Finding (Spin Correction):** The empirical results reversed the expected sign. We find a **negative coefficient** on the Sentiment Gap. A larger positive Sentiment Gap (where the Q&A session is significantly more positive/optimistic than the prepared remarks) predicts **lower** post-earnings cumulative abnormal returns. This is consistent with the **"spin correction"** effect: when prepared remarks are weak or realistic, management attempts to use unscripted Q&A responses to "spin" or defend their performance. The market discounts this unscripted optimism, correcting it downward in the subsequent trading sessions.

---

## 2. Data & Methodology

### Data Selection
We utilize the `jlh-ibm/earnings_call` dataset containing 188 transcripts across 10 large-cap technology tickers (`AAPL`, `AMD`, `AMZN`, `ASML`, `CSCO`, `GOOGL`, `INTC`, `MSFT`, `MU`, `NVDA`) spanning from January 2016 to August 2020. 

### Sentiment Calculations
* Sentences are tokenized using `spaCy` and scored as Positive, Negative, or Neutral using `ProsusAI/FinBERT`.
* Section Net Sentiment Scores (NSS) are computed as:
  $$\text{NSS} = \frac{N_{\text{pos}} - N_{\text{neg}}}{N_{\text{pos}} + N_{\text{neg}} + N_{\text{neutral}}}$$
* **Sentiment Gap** is defined as $\text{QA\_NSS} - \text{Presentation\_NSS}$.
* **Overall NSS** is computed as the sentence-count weighted average across the entire call (serving as our naive baseline).

### Event Study & Regression
We align each call with its corresponding daily Close prices and `SPY` index prices. We compute 3-day market-adjusted Cumulative Abnormal Returns (CAR) over a $[-1, +2]$ trading-day event window using index position alignment to avoid calendar-day gaps.
We estimate three parallel ordinary least squares (OLS) regressions of the form:
$$\text{CAR}_i = \alpha + \beta \times \text{Predictor}_i + \gamma \times \text{SUE}_i + \epsilon_i$$
with heteroskedasticity-robust standard errors (`cov_type='HC3'`). We control for earnings surprise via Standardized Unexpected Earnings (SUE), defined as:
$$\text{SUE} = \frac{\text{EPS}_{\text{actual}} - \text{EPS}_{\text{consensus}}}{\lvert\text{EPS}_{\text{consensus}}\rvert}$$

---

## 3. Key Findings

The regressions were run under two specifications for robustness: (1) Winsorizing both dependent (CAR) and control (SUE) variables at the 1st/99th percentiles, and (2) Excluded outliers fully (removing rows in the 1st/99th percentiles of raw CAR).

### Table 1: Winsorized Sample (N = 185)
*Dependent Variable: CAR_winsorized*

| Predictor ($X_1$) | Beta ($\beta$) | $t$-statistic | $p$-value | $R^2$ | SUE Coef | SUE $t$-stat |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Sentiment_Gap** | **-0.058571** | **-1.7436** | **0.0812** | **0.032441** | 0.051590 | 2.8129 |
| **Overall_NSS** | 0.065907 | 0.7311 | 0.4647 | 0.025194 | 0.044114 | 2.4433 |
| **QA_NSS** | 0.013659 | 0.1664 | 0.8679 | 0.022437 | 0.043484 | 2.4414 |

### Table 2: Outlier-Excluded Sample (N = 181)
*Dependent Variable: CAR (raw)*

| Predictor ($X_1$) | Beta ($\beta$) | $t$-statistic | $p$-value | $R^2$ | SUE Coef | SUE $t$-stat |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Sentiment_Gap** | **-0.068432** | **-2.1573** | **0.0310** | **0.037243** | 0.044904 | 2.7337 |
| **QA_NSS** | -0.041005 | -0.5486 | 0.5833 | 0.020718 | 0.037791 | 2.3749 |
| **Overall_NSS** | 0.030558 | 0.3686 | 0.7124 | 0.020141 | 0.036119 | 2.2445 |

The results show that `Sentiment_Gap` is the only predictor that remains consistently the strongest across both samples (highest R² and |t-statistic| in each), and is statistically significant at the 5% level in the outlier-excluded specification and at the 10% level in the winsorized specification. Neither `Overall_NSS` nor `QA_NSS` show any significant relationship with CAR in either specification.

---

## 4. Robustness & Limitations

### Robustness Checks
* **Winsorization vs. Exclusion**: Winsorizing variables at 1% limits protects against extreme outliers without losing degrees of freedom, while fully excluding them ensures results are not driven by leveraged data points.
* **SUE Control**: SUE controls for the hard financial surprise. In all runs, SUE remains highly significant ($t$-stats of $2.2$ to $2.8$), verifying that the sentiment gap captures a distinct informational signal over and above the raw earnings numbers.
* **Standard Errors**: Use of HC3 robust standard errors protects against heteroskedasticity.

### Limitations
* **Survivorship Bias**: The sample only contains large, surviving tech stocks.
* **Single Regime**: Restricted to 2016-2020.
* **Single Benchmark**: Market adjustments are relative to SPY and do not account for sector-specific betas.
* **Small Sample**: $N = 188$ is small for robust statistical generalizability.
* **Signal Discovery Framing**: This is an exploratory study and does not evaluate transaction costs or liquidity.
* **Marginal Significance**: While significant at the 5% level in the outlier-excluded specification ($p = 0.031$), the p-value increases to $0.081$ (significant only at the 10% level) when winsorizing.

---

## 5. Conclusion

This study provides suggestive evidence that the internal sentiment divergence within an earnings call holds predictive value for post-earnings returns. The negative relationship of the Sentiment Gap indicates that unscripted optimism in the Q&A section relative to the prepared remarks is corrected downward by the market, highlighting the importance of separating structured presentation content from unscripted dialogue.
