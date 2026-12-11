# Week 6 implementation: VaR / ES and the volatility-targeted portfolio

Describes what is actually in the repository. Results and their interpretation are in `results/week6_findings.md`.
Run: `python -m src.run_week6` (about 1 minute; deterministic, seeds in `config.yaml`). Tests: `python -m pytest`.

## 1. Repository changes

| File | Change |
|---|---|
| `src/risk.py` | was a stub; now predictive-distribution tails, FHS, Kupiec / Christoffersen / CC, McNeil-Frey ES bootstrap, tick loss |
| `src/strategy.py` | was a stub; now exposure, portfolio returns, performance measures, circular block bootstrap, paired Sharpe difference |
| `src/run_week6.py`, `src/plots_week6.py` | pipeline (reads the Week 4 table, writes `10_*` tables and figures) and figures |
| `tests/test_risk.py`, `tests/test_strategy.py` | 43 new tests |
| `config.yaml` | `strategy` (was "NOT FROZEN"), `risk`, `bootstrap` blocks added and frozen 2026-12-10. Nothing else in the file changed. |
| `LOG.md`, `README.md`, `ENGINE.md` | EXP-09 entry; Week 6 section; strategy status line |

Weeks 3-5 code and outputs are untouched (`git status` shows no other modified file). No new forecasting pipeline: every variance forecast is read
from `results/tables/08_forecast_table.csv`.

## 2. Frozen parameters (`config.yaml`, owner decisions of 2026-12-10)

| Parameter | Value | Source |
|---|---|---|
| sigma_target | **0.154050** (annualised) | std (ddof 1) of the 2,098 daily Nifty log returns 2010-07-19 .. 2018-12-31, x sqrt(252). Training window only. A test recomputes it from the data and compares with the config. |
| L_max | 1.0 | owner |
| c | 0.001 (10 bps) per unit of exposure traded | owner |
| rebalancing | daily, exposure from that day's close forecast | assumption, see 8 |
| initial exposure | 0 (cash); first trade costs c w_0 | assumption, see 8 |
| r_f | constant 6% p.a.; daily (1+rf)^(1/252) - 1 = 0.00023 | owner; **placeholder, no T-bill series in the repo** |
| FHS / ES-test / bootstrap settings | `risk`, `bootstrap` blocks | see 4, 5, 6 |

## 3. VaR and ES

Notation: loss = -r, r = log return of the Nifty price index; origin t forecasts r(t+1). `h` = engine forecast of the mean daily variance (h = 1).
q_z(p) = p-quantile and ES_z(p) = E[z | z <= q_z] of the standardised innovation z (negative numbers).

    VaR_p(t+1) = -(mu + q_z(p) sqrt(h))        ES_p(t+1) = -(mu + ES_z(p) sqrt(h))

* **mu = 0 for every model.** Every engine model is zero-mean (GARCH manual MLE, GJR-t via `arch` with `mean="Zero"`, EWMA, HV20, VIX-only, HAR, COMB are variance forecasts only). Using one convention keeps families comparable; a non-zero sample mean (about +0.044% a day over 2019-2026) is ignored.
* **GARCH (normal):** q_z = Phi^-1(p), ES_z = -phi(q_z)/p.
* **GJR-t (Student-t):** `arch` uses the unit-variance t, so z = T sqrt((nu-2)/nu). q_z = t_nu^-1(p) sqrt((nu-2)/nu); ES_z = -[(nu + t_q^2)/(nu-1)] f_nu(t_q)/p x sqrt((nu-2)/nu). nu is the monthly estimate from `08_fit_log.csv` (refit in force on each origin; 7.7 to 10.2). Tests check the variance normalisation and both tail values against a 4M-draw simulation.
* **Filtered Historical Simulation** (HAR-RV, HAR-VIX, and as the stated extension EWMA, HV20, VIX-only, COMB):
  1. z_s = r(s+1) / sqrt(h_s), the realised next-day return over the variance forecast made before it.
  2. Pool at origin t = residuals z_s with s < t only (known by the close of t). Expanding.
  3. q_z = linear-interpolated empirical p-quantile of the pool; ES_z = mean of the pool values <= q_z.
  4. Apply the formulas above with the origin's own h.
* **FHS seed.** The engine table starts on 2019-01-01, so the first OOS pool would be empty. The pool is seeded with residuals from the engine's own first fit (data up to 2018-12-31), run once through `default_models()`; `10_checks.csv` shows this reproduces the table's first forecast of every model exactly. The seed residuals are therefore **in-sample** (about 2,100 of them, mixed with true out-of-sample residuals as the window expands); the first pool has 2,098 values, so the 1% tail starts from about 21 observations.
* GARCH and GJR-t are also reported with FHS (`method = FHS`) so all eight models can be compared with one method. "Headline" method = parametric for GARCH / GJR-t, FHS for the others.
* The hit is I = 1 if r(t+1) < -VaR (strict). Tests use the 1,965 origins 2019-01-01 .. 2026-12-03; the last origin has no next-day return.
  The spec's "about 2,500 days" is 1,965 here.

## 4. VaR backtests (`risk.py`)

* **Kupiec:** LR_uc = -2[l(p) - l(x/n)], l(pi) = x ln pi + (n-x) ln(1-pi), chi2(1). Computed with `xlogy` / `xlog1py`, so 0 ln 0 = 0; zero exceptions give LR = -2n ln(1-p) exactly.
* **Christoffersen:** n_ij transition counts, pi01 = n01/(n00+n01), pi11 = n11/(n10+n11), pi = (n01+n11)/(n-1); LR_ind = -2[l(pi) - l(pi01, pi11)], chi2(1), conditioning on the first day. If there are no hits after the first day, or no non-hit days, LR_ind = 0 and `ind_testable = False`.
* **Conditional coverage:** LR_cc = LR_uc + LR_ind, chi2(2) (UC uses n days, IND the n-1 transitions: the standard textbook combination).
* **Power (simulated at n = 1,965, 5% test):** if the true exception rate is 1.5% instead of 1%, Kupiec rejects 56% of the time; at 2% 96%. At 5% vs a true 6%: 52%. A model whose rate is 1.3% is therefore not distinguishable from correct. Failing to reject is not evidence of correctness; the independence test has less power still.
* Every row also carries the quantile (tick) loss, which is a consistent scoring function for the VaR quantile; it is used in Investigation E.

## 5. ES backtest (McNeil-Frey 2000)

On exception days: residual e = (L - ES) / sqrt(h), L = -r. If ES is right E[e] = 0; H1: E[e] > 0 (ES too low). t = mean(e) / (sd(e)/sqrt(k)).
Null distribution: i.i.d. bootstrap (B = 10,000, seed 0) of the residuals re-centred to mean zero; p = (1 + #{t* >= t}) / (B + 1), so the smallest p is 0.0001. A two-sided p is also saved.
The test is not run with fewer than 5 exceptions (not triggered here: 23-167 exceptions). Assumption: exceedance residuals are i.i.d.; this is not tested. Also reported: mean realised tail loss and mean predicted ES on exception days. A passed VaR test says nothing about ES; both are shown side by side.

## 6. Strategy

    w_t = min(sigma_target / sqrt(252 h_(t+1)), L_max),    R_p(t+1) = w_t R_TRI(t+1) + (1 - w_t) rf_d - c |w_t - w_(t-1)|

* h is the engine's **mean daily variance** over t+1..t+h for both h = 1 and h = 22 (`config.yaml: horizons`), so sqrt(252 h) is already a comparable annualised daily-vol forecast; **no further conversion** is applied to the 22-day forecast. EWMA and HV20 forecasts are flat in h, so their 1-day and 22-day strategies are identical by construction (flagged in `10_investigation_F.csv`).
* Signals: all 8 engine models (GARCH, GJR-t, EWMA, HV20, VIX-only, HAR-RV, HAR-VIX, COMB) at h = 1 and 22; **VIX-raw** = (VIX_t/100)^2/252 with no calibration (a literal India-VIX signal; it overstates variance because of the variance premium); buy-and-hold TRI (w = 1, pays c once on entry).
  VIX-only is the engine's training-calibrated VIX model.
* R_TRI is the simple daily return of the Nifty 50 TRI. VaR/ES use the price index (as does every Week 3-5 forecast); the difference is the dividend yield.
* Timing: row t holds the exposure chosen at the close of t and the TRI return of t+1; reported dates are the return dates (2019-01-02 .. 2026-12-04, 1,965 days, identical for all strategies).
* Metrics: net annualised return (geometric), gross, annualised vol (std x sqrt 252), Sharpe = mean(R - rf_d)/std x sqrt(252) (arithmetic, net and gross), max drawdown of the wealth curve, turnover (sum of |dw|, and per year), costs (sum of c|dw|), worst compounded calendar month, realised vol / sigma_target, exposure mean / std / share at the cap.

## 7. Block bootstrap

Circular moving-block bootstrap of the dates, **block length 22 (default; one trading month and the longest horizon)**, 5,000 replications, seed 0, 95% percentile interval. Sensitivity: blocks 5 and 44 (rows in `10_sharpe_bootstrap.csv`). The same resampled dates are used for both strategies (one index matrix), so the Sharpe difference keeps their covariance. p = 2 min(P*(d <= 0), P*(d >= 0)). Not i.i.d.; tests show an AR(1) series keeps autocorrelation 0.8 under the block bootstrap and about 0 under block length 1. Comparisons: every strategy vs buy-and-hold, every h=1 strategy vs EWMA, 22-day minus 1-day for each model. About 33 comparisons per block length and no multiplicity adjustment.

## 8. Assumptions needing your approval

1. Daily rebalancing and a start from cash with entry cost c w_0 (not in the Week 4 design).
2. r_f = constant 6% a year (placeholder). A real series (RBI 91-day T-bill) would change every Sharpe level; ranking is unaffected by a constant but not by a time-varying rate.
3. sigma_target uses price-index log returns (the return the models forecast), not TRI returns.
4. mu = 0 for all models; FHS also applied to EWMA, HV20, VIX-only, COMB.
5. FHS seed is in-sample residuals from the first fit.
6. The ES test min exceptions (5), B = 10,000 and block length 22 are mine.
7. "India VIX" signal reported two ways (calibrated VIX-only and raw).

## 9. Tests

`python -m pytest`: **145 passed** (102 existing + 43 new, no regressions). New tests: normal and t quantiles/ES (known values, simulation), t variance normalisation, t to normal limit, VaR formula, FHS standardisation / empirical quantile / equivariance, FHS uses only earlier residuals (wrecking later residuals changes nothing earlier), pipeline no-leak test (corrupting all returns after 2022-06-30 leaves every earlier VaR/ES identical), Kupiec against a direct formula incl. zero exceptions, exact coverage, all hits and size near 5%, Christoffersen counts / formula / clustering / edge cases, CC = UC + IND with chi2(2), strict hit rule, ES bootstrap (accepts correct ES, rejects ES 15% too low, sign convention, reproducibility, too few exceptions), tick-loss minimum, target-vol window, daily/annual conversions, exposure cap, risk-free compounding, portfolio return and cost arithmetic by hand, initial trade, next-day alignment, drawdown / worst month / Sharpe, block bootstrap dependence and pairing, config target equals recomputed value, identical dates across models, return alignment.

## 10. Outputs

`results/tables/` (all `10_*`): `var_es_forecasts` (every origin, model, method, p), `var_es_backtest` (A: exceptions, rates, Kupiec / Christoffersen / CC statistics and p-values, ES test), `strategy_results` (B), `sharpe_bootstrap`, `investigation_E`, `investigation_E_rank_corr`, `investigation_E_tick_dm`, `investigation_F`, `strategy_exposure`, `strategy_net_returns`, `checks`, `run_config.json`.
`results/figures/10_fig1 .. fig7`: returns vs VaR, exception timeline, exposure paths, cumulative net wealth, drawdowns, 1-day vs 22-day exposure, turnover / cost / Sharpe by horizon.
`results/week6_findings.md`: Investigations E and F.

## 11. Known limitations

* 1,965 OOS days; the 1% tests have 20 expected exceptions and low power; the ES test has 23-61 exceptions at 1%.
* The seed of the FHS pool is in-sample; 1% FHS quantiles rest on few tail points early in 2019.
* HAR-VIX (levels) is floored on 28% of h = 1 origins (LOG EXP-07, not fixed): it fails VaR badly (3.1% / 8.5% exceptions). This reflects that model, not FHS.
* Mean-zero assumption; no model-specific mean.
* Constant risk-free placeholder; no cost model beyond a linear 10 bps; no financing spread, taxes or capacity.
* Sharpe-difference intervals are bootstrap percentile intervals with no multiplicity correction; the OOS period was seen in Weeks 5-6 research, so results are exploratory in the PLAN-01 sense.
* The Week 5 QLIKE sample drops one origin (r2 = 0) that the VaR sample keeps (1,964 vs 1,965).
