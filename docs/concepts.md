# Nifty 50 Volatility Forecasting — Concept Journal
**Date: 2026-12-07**

## 1. Stock Index and Free-Float Weighting
**One-line definition:** Nifty 50 is a free-float market-cap-weighted index of 50 NSE-listed companies.

**Derivation / why it is true:** Larger companies have larger index weights, so their price movements contribute more to index returns.

**When it fails / assumptions:** Index weights change; constituent correlations also affect index volatility.

**Where it shows up in this project:** Defines the asset whose volatility I forecast.

**Self-check:** Why does Nifty 50 move disproportionately with its largest constituents?

My answer: ___

## 2. Price Index vs TRI
**One-line definition:** Price Index excludes dividends; TRI assumes dividends are reinvested.

**Derivation / why it is true:** TRI captures both capital appreciation and dividend returns.

**When it fails / assumptions:** TRI is not the same as an actual investor's after-tax return.

**Where it shows up in this project:** Price Index for price volatility; TRI for total investment performance.

**Self-check:** Why can TRI be higher over 10 years while daily volatility remains similar?

My answer: ___

## 3. OHLC Data
**One-line definition:** OHLC represents a day's Open, High, Low and Close prices.

**Derivation / why it is true:** High-low ranges capture intraday price movements that closing prices alone miss.

**When it fails / assumptions:** Observed ranges can miss actual extremes and overnight movements.

**Where it shows up in this project:** Parkinson, Garman-Klass and Rogers-Satchell range estimators.

**Self-check:** How can two days have identical closing returns but different intraday volatility?

My answer: ___

## 4. Trading Sessions and Overnight Gaps
**One-line definition:** Overnight gaps are price changes between yesterday's close and today's open.

**Derivation / why it is true:** News arrives while NSE is closed, appearing as a jump at the next opening.

**When it fails / assumptions:** Intraday range estimators do not directly capture overnight gaps.

**Where it shows up in this project:** Important limitation when comparing OHLC-based and close-to-close volatility.

**Self-check:** On a day with major overnight news but a quiet session, which proxy might underestimate volatility?

My answer: ___

## 5. Simple vs Log Returns
**One-line definition:** Simple return is \((P_t-P_{t-1})/P_{t-1}\); log return is \(\ln(P_t/P_{t-1})\).

**Derivation / why it is true:** Log returns add across time; simple and log returns are nearly equal for small daily movements.

**When it fails / assumptions:** Their difference becomes larger for large returns.

**Where it shows up in this project:** Return calculation for GARCH-family models.

**Self-check:** Why do log returns add over time, and why are they nearly equal to simple returns daily?

My answer: ___

## 6. Discrete Trading and Bid-Ask Bounce
**One-line definition:** Prices are observed at discrete trades; bid-ask bounce is noise caused by transactions alternating between bid and ask.

**Derivation / why it is true:** Sparse observations can miss true intraday extremes; bid-ask bounce can create artificial price fluctuations.

**When it fails / assumptions:** These are distinct effects. Their severity depends on liquidity and data frequency.

**Where it shows up in this project:** A data-quality limitation for OHLC-based estimators; no explicit correction needed initially.

**Self-check:** Would missing price extremes be a bigger concern for a liquid index or an illiquid stock?

My answer: ___

## 7. Market Efficiency and Predictability
**One-line definition:** Predicting market returns consistently is difficult because available information is reflected in prices.

**Derivation / why it is true:** New information is incorporated into prices, making future returns difficult to predict.

**When it fails / assumptions:** Markets are not perfectly efficient; some predictability may exist.

**Where it shows up in this project:** Motivation for forecasting volatility rather than returns.

**Self-check:** Why can volatility be predictable even when returns are difficult to predict?

My answer: ___

## 8. Volatility and Annualisation
**One-line definition:** Volatility is the standard deviation of returns; annualised volatility is approximately daily sigma × √252.

**Derivation / why it is true:**

\[
\sigma_{\text{daily}}=\frac{\sigma_{\text{annual}}}{\sqrt{252}}
\]

16% annualised volatility ≈ 1.008% daily volatility.

**When it fails / assumptions:** Square-root-of-time scaling relies on assumptions about return dependence and variance.

**Where it shows up in this project:** Main quantity being forecast.

**Self-check:** What does 1.008% daily volatility actually mean?

My answer: ___

## 9. Rolling Volatility and Time-Varying Sigma
**One-line definition:** Sigma changes over time; rolling volatility estimates it using a moving historical window.

**Derivation / why it is true:** A 20-day rolling SD drops the oldest return and adds the newest each day.

**When it fails / assumptions:** Short windows are noisy; long windows react slowly.

**Where it shows up in this project:** Historical volatility baselines (20, 60 and 252 days).

**Self-check:** How does changing the rolling window affect volatility estimates?

My answer: ___

## 10. Historical, Realised, Conditional and Implied Volatility
**One-line definition:** Four different ways of describing past volatility, model-based volatility and market expectations.

**Derivation / why it is true:**
- Historical: Estimated from past returns.
- Realised: Volatility that actually occurred over a period.
- Conditional: Estimated given information available now (e.g. GARCH).
- Implied: Inferred from option prices (e.g. India VIX).

**When it fails / assumptions:** Implied volatility is not a guaranteed forecast; historical and realised terminology can overlap.

**Where it shows up in this project:** GARCH, OHLC-based realised volatility and India VIX provide different sources of information.

**Self-check:** Which is forward-looking by construction, and how is it different from GARCH conditional volatility?

My answer: ___

## 11. Volatility Clustering
**One-line definition:** Large return movements tend to follow large movements; small movements tend to follow small movements.

**Derivation / why it is true:** Turbulent and calm market periods tend to persist.

**When it fails / assumptions:** It does not mean return direction is predictable.

**Where it shows up in this project:** Motivation for GARCH models.

**Self-check:** Why can volatility be persistent even when returns change direction?

My answer: ___

## 12. Fat Tails
**One-line definition:** Extreme returns occur more frequently than a normal distribution predicts.

**Derivation / why it is true:** Financial returns exhibit heavier tails than the normal distribution.

**When it fails / assumptions:** Student-t errors accommodate heavy tails but do not independently capture volatility clustering or asymmetry.

**Where it shows up in this project:** Student-t GARCH versus normal GARCH.

**Self-check:** Why might a normal distribution underestimate financial market risk?

My answer: ___

## 13. Leverage Effect
**One-line definition:** Negative return shocks can increase future volatility more than positive shocks of equal magnitude.

**Derivation / why it is true:** Falling equity value while debt remains relatively fixed increases financial leverage, potentially making equity riskier.

**When it fails / assumptions:** This is an empirical pattern, not a universal rule.

**Where it shows up in this project:** GJR-GARCH captures the additional effect of negative shocks.

**Self-check:** Give one economic explanation for the leverage effect.

My answer: ___

## 14. GARCH(1,1) and Persistence
**One-line definition:** GARCH(1,1) sets today's variance from a constant, yesterday's squared shock and yesterday's variance: σ²ₜ = ω + α·ε²ₜ₋₁ + β·σ²ₜ₋₁.

**Derivation / why it is true:** It is a model for volatility clustering: a large shock raises tomorrow's variance (α), and variance carries over (β). Its long-run variance is ω/(1−α−β) and the effect of a shock halves after ln(0.5)/ln(α+β) days.

**When it fails / assumptions:** Needs ω>0, α,β≥0, α+β<1 for a stable positive variance. The response is symmetric, so it misses the leverage effect. If α+β is close to 1, the long-run variance and half-life are very sensitive to small estimation changes.

**Where it shows up in this project:** `src/models/garch.py`. Fitted: α = 0.050, β = 0.941, persistence 0.991, half-life about 78 days (EXP-03).

**Self-check:** If α+β = 0.99, roughly how long until a volatility spike has mostly faded, and why is that long?

My answer: ___

## 15. Gaussian Maximum Likelihood for GARCH
**One-line definition:** Choose (ω, α, β) that make the observed returns most likely, assuming r_t = σ_t·z_t with z_t standard normal.

**Derivation / why it is true:** Each day contributes −½[ln 2π + ln σ²ₜ + r²ₜ/σ²ₜ]. A variance that is too small is punished by the r²/σ² term when a large return arrives; one that is too large is punished by ln σ². The variances are not observed, so the optimiser tries parameters, rebuilds the whole variance series each time, and keeps the best.

**When it fails / assumptions:** Returns are not normal (fat tails, skew), so this is a quasi-likelihood: estimates remain usable but standard errors and the t-statistics need to be robust. Needs a starting variance for day one; its effect fades.

**Where it shows up in this project:** `log_likelihood` and `fit_garch`; checked against `arch` (EXP-04).

**Self-check:** Why can't we estimate α and β by directly regressing something on the true variance?

My answer: ___

## 16. QLIKE Loss
**One-line definition:** QLIKE = ln h + x/h, where h is the variance forecast and x the actual (proxy) variance. Lower is better.

**Derivation / why it is true:** It is the Gaussian negative log-likelihood without constants. Its ranking of forecasts stays the same when the proxy x is noisy but unbiased (Patton, 2011; not yet read for this project), unlike squared-error losses. It penalises under-forecasting more than over-forecasting.

**When it fails / assumptions:** Needs a positive forecast; its value is not on a meaningful scale (negative values are normal), so only differences within the same actual measure are meaningful.

**Where it shows up in this project:** Main loss in EXP-02 to EXP-04; `qlike_loss` in `src/evaluation.py`.

**Self-check:** Why is a forecast that is half the true variance punished more than one that is double?

My answer: ___

## 17. News Impact Curve and Asymmetric GARCH
**One-line definition:** A news impact curve plots next-day variance against today's shock, holding yesterday's variance fixed.

**Derivation / why it is true:** GARCH gives a symmetric parabola. GJR adds γ·1[ε<0]·ε², so falls have extra impact (α+γ against α). EGARCH models ln σ² with a term γ·z, so the curve is exponential and the sign of γ for leverage is negative.

**When it fails / assumptions:** It holds only one lagged variance fixed, so it describes the model, not data. EGARCH's constant √(2/π) in `arch` assumes normal errors even when t errors are used.

**Where it shows up in this project:** `news_impact` in `src/models/arch_models.py`. In the fitted GJR the α term is about zero, so a 2% rise barely moves volatility (15.2%) while a 2% fall raises it to 18.5% (EXP-04).

**Self-check:** Why does GJR react more than EGARCH to a very large fall?

My answer: ___

## 18. Diagnostics on Standardised Residuals
**One-line definition:** ẑ = r/σ should look like independent draws from the assumed distribution if the model is adequate.

**Derivation / why it is true:** Ljung-Box on ẑ tests leftover predictability of returns; on ẑ² it tests leftover volatility clustering. A QQ plot compares the shape of ẑ with the assumed distribution, so it checks tails, not clustering.

**When it fails / assumptions:** A small number of extreme days can drive a Ljung-Box result on ẑ². The tests were applied to the training sample the parameters were fitted on, and separately to the test sample where they were not. With estimated parameters the Ljung-Box null distribution is only approximate.

**Where it shows up in this project:** `src/diagnostics.py`, `ljung_box_table` (EXP-03, EXP-04).

**Self-check:** A model has a clean ACF of ẑ² but a QQ plot that bends: what has it captured and what has it missed?

My answer: ___

## 19. Diebold-Mariano Test
**One-line definition:** Tests whether two forecasts have equal average loss, using the daily loss differences and a Newey-West variance.

**Derivation / why it is true:** The mean loss difference divided by its long-run standard error is approximately standard normal. Negative favours the first model; an absolute value above about 2 is significant at roughly 5%.

**When it fails / assumptions:** Daily losses are autocorrelated, so the standard error must allow for it (10 lags here). Many comparisons raise the chance of a false positive. Comparing models whose parameters were estimated on training data only is a standard use; the test result is about forecast accuracy, not which model is "true".

**Where it shows up in this project:** `dm_stat` in `src/evaluation.py`; EXP-02 to EXP-04.

**Self-check:** Why can a model have a lower average QLIKE and still not be significantly better?

My answer: ___

## 20. Range Estimators and Discretisation Bias
**One-line definition:** Parkinson, Garman-Klass and Rogers-Satchell estimate a day's variance from the high, low (and open, close) instead of only the close-to-close return.

**Derivation / why it is true:** For a driftless Brownian motion with no gaps, the squared log range has expected value proportional to the variance, and the extra information makes the estimates less noisy than r². Simulated efficiencies against r²: Parkinson 4.9, Garman-Klass 7.4, Rogers-Satchell 6.0. With only N observations of the path, the observed high is too low and the low too high, so the estimators are biased down by about 1.5/√N for Parkinson (the shift 0.5826 σ√Δt restores them; Broadie, Glasserman and Kou, 1997).

**When it fails / assumptions:** Needs no drift, no jumps and no overnight gap. A gap between the previous close and today's open is invisible to them, so on real data they sit below r² (about 23% to 27% over the whole Nifty sample, 40% in 2019 to 2026). Efficiency cannot be judged from the sample variance of real estimates, because the true variance is unobserved.

**Where it shows up in this project:** `src/estimators.py`, `src/simulation.py`, notebook 06 (sections 1 and 2). One erroneous day (5 Oct 2012) dominates the range estimators.

**Self-check:** Why can a quiet-session day with a big overnight gap give a large r² but a small Parkinson estimate?

My answer: ___

## 21. HAR (Heterogeneous Autoregressive) Model
**One-line definition:** A regression of future average variance on yesterday's variance, the last 5 days' average and the last 22 days' average.

**Derivation / why it is true:** Traders with different horizons (daily, weekly, monthly) react to volatility differently, so three overlapping averages capture long memory with a simple linear model. The target is the mean of the next h days.

**When it fails / assumptions:** OLS can forecast a negative variance. Targets for h > 1 overlap, so residuals are autocorrelated. Parameters are fixed after training, so a change in the level of volatility or of the measure (for example the rising overnight share) makes the intercept and scale stale.

**Where it shows up in this project:** `src/models/har.py`; 24 models in notebook 06. The monthly coefficient carries most weight without VIX and nearly vanishes with it.

**Self-check:** Why does a daily squared return add almost nothing once the weekly and monthly averages are in the model?

My answer: ___

## 22. Implied Variance from India VIX
**One-line definition:** IV_t = (VIX_t / 100)² / 252, the daily variance implied by the annualised volatility quote.

**Derivation / why it is true:** VIX is an annualised volatility in percent, so dividing by 100 and squaring gives annualised variance and dividing by 252 gives a daily figure on the same scale as the historical variances.

**When it fails / assumptions:** VIX is option-implied and includes a risk premium (positive on average, see experiment 1), so it is a biased forecast of realised variance. The coefficient on IV captures this, and a regression is needed. The 252-day convention is a choice.

**Where it shows up in this project:** `implied_variance` in `src/models/har.py`; HAR-VIX models.

**Self-check:** If VIX is 16, what daily variance and daily volatility does it imply?

My answer: ___

## 23. Newey-West Standard Errors with Overlapping Targets
**One-line definition:** A covariance estimator for regression coefficients that allows for heteroskedasticity and autocorrelation up to a chosen lag.

**Derivation / why it is true:** When the target is the mean of the next h days, consecutive targets share h - 1 days, so residuals are correlated up to lag h - 1. A Bartlett-weighted sum of residual autocovariances up to a lag L gives a consistent, positive-definite estimate. It changes standard errors and p-values, not the forecasts.

**When it fails / assumptions:** The lag must be large enough to cover the overlap and persistence; too few lags understate uncertainty. With many overlapping observations the effective number of independent observations is small. The same lag logic applies to the Diebold-Mariano test of forecasts.

**Where it shows up in this project:** `hac_lags` in `src/models/har.py` (7, 11 and 28 lags for h = 1, 5, 22); the VIX coefficient's significance does not change under h - 1 or twice the chosen lag.

**Self-check:** Why is a lag of h - 1 the minimum for an h-day-ahead target, and why might it not be enough?

My answer: ___

