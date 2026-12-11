# Week 6 findings (preliminary, exploratory)

Everything below is read from `results/tables/10_*.csv`; sample = 1,965 one-day forecasts (2019-01-02 .. 2026-12-04), zero-mean models,
strategy parameters as frozen in `config.yaml` (sigma_target 15.4%, L_max 1, c = 10 bps, rf 6% placeholder). **Verified** = computed and unit-tested;
**interpretation** = my reading, not tested.

## A. VaR / ES backtest (headline method per model), 1% and 5%

Exceptions (expected 19.65 at 1%, 98.25 at 5%), Kupiec p (UC), Christoffersen p (IND), conditional-coverage p (CC), ES-test p (one-sided, H1 ES too low):

| Model | method | 1%: exc | UC | IND | CC | ES p | 5%: exc | UC | IND | CC | ES p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GARCH | normal | 34 | 0.003 | 0.27 | 0.007 | <0.001 | 96 | 0.82 | 0.73 | 0.92 | <0.001 |
| GJR-t | Student-t | 28 | 0.075 | 0.37 | 0.14 | 0.16 | 97 | 0.90 | 0.32 | 0.60 | 0.053 |
| EWMA | FHS | 28 | 0.075 | 0.37 | 0.14 | 0.43 | 101 | 0.78 | 0.93 | 0.96 | 0.16 |
| HV20 | FHS | 27 | 0.11 | 0.39 | 0.20 | 0.43 | 102 | 0.70 | 0.75 | 0.88 | 0.18 |
| VIX-only | FHS | 25 | 0.24 | 0.42 | 0.37 | 0.22 | 102 | 0.70 | 0.12 | 0.28 | 0.36 |
| HAR-RV | FHS | 23 | 0.46 | 0.46 | 0.58 | 0.11 | 91 | 0.45 | 0.39 | 0.52 | 0.13 |
| HAR-VIX | FHS | 61 | <0.001 | 0.050 | <0.001 | 0.25 | 167 | <0.001 | <0.001 | <0.001 | <0.001 |
| COMB | FHS | 28 | 0.075 | 0.37 | 0.14 | 0.20 | 107 | 0.37 | 0.19 | 0.29 | 0.16 |

Verified:
* Normal-error GARCH under-covers at 1% (34 vs 19.65, UC p = 0.003) and its normal ES is rejected at both levels (ES p < 0.001): the realised average loss on exception days (3.47% at 1%) exceeds the predicted ES (2.81%).
* HAR-VIX fails everything (3.1% and 8.5% exception rates, independence p = 0.0007 at 5%). This is the model with the known floor problem (LOG EXP-07), so this is a statement about that model, not about FHS or HAR in general.
* The other six models have exception rates between 1.17% and 1.42% at 1% and 4.6% to 5.5% at 5%, and none is rejected by UC, IND or CC at 5%.
* Applying FHS to GARCH and GJR-t (`method = FHS` rows) also fixes the GARCH ES rejection (ES p = 0.43 at 1%, 0.19 at 5%) and gives 28 / 25 exceptions at 1%: the GARCH problem is the normal error distribution, not the variance forecast.

Not established: **low power.** Simulated at n = 1,965, a Kupiec test at 1% rejects a true exception rate of 1.5% only 56% of the time (96% at 2%). Not rejecting a model at 1% is therefore weak evidence; the ES test (23 to 61 exceptions at 1%) is weaker still. Across 16 headline tests at the 5% level, one or two rejections would be expected by chance; I did not adjust for multiplicity. Nothing here shows any model's ES is correct, only that most are not rejected.

## Investigation E: QLIKE ranking against VaR performance

Files: `10_investigation_E.csv`, `10_investigation_E_rank_corr.csv`, `10_investigation_E_tick_dm.csv`.

* Week 5 h = 1 QLIKE ranking (this repo's evaluation sample): COMB 1, VIX-only 2, GJR-t 3, GARCH 4, EWMA 5, HV20 6, HAR-RV 7, HAR-VIX 8.
* **Does the best QLIKE model have the best VaR?** COMB (QLIKE rank 1) has the 4th-best 1% coverage error (28 exceptions, the same as GJR-t, EWMA and GARCH-FHS), 7th at 5% (107 exceptions, 5.45%), and 4th / 3rd on quantile loss. HAR-RV is 7th on QLIKE but has the closest 1% coverage (1.17%) and passes every test. GJR-t has the best 5% coverage and the best 1% quantile loss at QLIKE rank 3. So no, not in coverage.
* **Rank correlations** (Spearman, 8 models, QLIKE vs measure; positive = agreement): quantile loss 0.60 (1%, p = 0.12) and 0.88 (5%, p = 0.004); coverage error 0.10 (1%) and 0.31 (5%); CC p-value ordering 0.10 and 0.00. The 5% quantile-loss correlation is mostly HAR-VIX (worst on both); without it, 0.39 (1%, p = 0.38) and 0.82 (5%, p = 0.023, n = 7). Coverage correlations without HAR-VIX are -0.37 and -0.04. With 7-8 models these are weakly informative.
* **Can a model win on QLIKE but fail independence?** In this sample no QLIKE leader fails Christoffersen at 5% (COMB p = 0.19). The only independence rejection (5%, p = 0.0007; 1% borderline 0.050) is the worst QLIKE model, HAR-VIX. So the question is answered "not observed here"; the test has low power at 1%.
* **Do families give different tail-risk estimates, and meaningfully?** Mean 1% VaR / ES differ across models (columns `mean_var`, `mean_es`): GARCH-normal has the lowest (2.26% / 2.59%) against 2.31-2.64% / 3.00-3.33% for the others; the 5% VaRs are within 1.35-1.64%. Paired Diebold-Mariano tests on quantile loss against COMB with FHS used for every model: HAR-VIX is significantly worse at both levels (p = 0.007, 0.0001); HAR-RV is worse at 5% (p = 0.021); all other differences have p > 0.07 and the mean differences are tiny. Interpretation: apart from the degenerate HAR-VIX (and weakly HAR-RV at 5%), the QLIKE gaps and VaR gaps between models are not statistically separable at this sample size.

Interpretation (not tested): better variance forecasts did not translate into better coverage ranks among the six sound models; the choice of distribution (normal vs t / FHS) mattered more for tails than the choice of variance model.

## B. Strategy results (net of 10 bps costs, 1,965 days, h = 1 unless stated)

| Strategy | Net return | Vol | Sharpe | Max DD | Turnover/yr | Costs/yr | Worst month | Vol / target |
|---|---|---|---|---|---|---|---|---|
| Buy-and-hold TRI | 12.9% | 17.3% | 0.454 | -38.3% | 0.13 | 0.01% | -23.0% | 1.12 |
| GARCH | 10.5% | 13.4% | 0.379 | -23.1% | 2.9 | 0.29% | -12.8% | 0.87 |
| GJR-t | 10.5% | 13.2% | 0.381 | -20.0% | 3.5 | 0.35% | -9.9% | 0.85 |
| EWMA | 10.6% | 13.4% | 0.386 | -22.9% | 2.2 | 0.22% | -12.6% | 0.87 |
| HV20 | 11.1% | 13.4% | 0.417 | -22.6% | 2.2 | 0.22% | -12.8% | 0.87 |
| VIX-only | 10.9% | 13.3% | 0.404 | -22.9% | 3.1 | 0.31% | -12.4% | 0.86 |
| VIX-raw | 10.4% | 12.5% | 0.390 | -20.1% | 4.2 | 0.42% | -10.4% | 0.81 |
| HAR-RV | 10.3% | 13.7% | 0.356 | -24.9% | 4.9 | 0.49% | -14.5% | 0.89 |
| HAR-VIX | 10.2% | 13.5% | 0.358 | -23.5% | 4.6 | 0.46% | -12.9% | 0.88 |
| COMB | 10.2% | 13.3% | 0.356 | -22.2% | 3.4 | 0.34% | -12.0% | 0.86 |

Verified: every targeted strategy cuts max drawdown (20-25% against 38%) and the worst month (about -10 to -14.5% against -23%, all in March 2020); realised volatility is 81-89% of target and 112% for buy-and-hold. Costs are 0.2-0.5% of return per year, so they do not decide any ranking. All targeted strategies sit at the exposure cap on 49-70% of days, which is why realised vol is below target: with L_max = 1 the strategies can only de-lever.
Buy-and-hold has the highest Sharpe (0.454) and return in this window. Paired block-bootstrap (block 22, 5,000 draws, seed 0): **no strategy's Sharpe difference from buy-and-hold has a 95% interval excluding zero** (intervals roughly -0.34 to +0.21, p 0.26 to 0.62), nor from EWMA (all intervals contain zero; widest HAR-VIX -0.14 to 0.10, narrowest GARCH -0.044 to 0.033). Sensitivity blocks (5, 44) are in `10_sharpe_bootstrap.csv`. Because the intervals are about 0.3-0.5 wide, differences of 0.05 to 0.1 in Sharpe are within noise.

Statistical vs economic significance: the economic story (lower drawdown and volatility, 2-3 pp less return) is clear in the point estimates; the Sharpe ranking is not statistically distinguishable from zero in this sample. HAR-based and COMB strategies have the lowest Sharpe and highest turnover; whether that reflects forecast quality or noise cannot be told from these tests.

## Investigation F: 1-day versus 22-day targeting (`10_investigation_F.csv`, figs 6-7)

EWMA and HV20 have identical 1- and 22-day exposures by construction and are excluded; VIX-raw has no horizon.

| Model | Sharpe h1 | Sharpe h22 | diff (22-1) | 95% CI | Turnover h1 / h22 | Costs/yr h1 / h22 | exposure std h1 / h22 | corr of exposures |
|---|---|---|---|---|---|---|---|---|
| GARCH | 0.379 | 0.388 | +0.009 | -0.005, +0.022 | 2.94 / 2.75 | 0.29% / 0.27% | 0.146 / 0.140 | 0.999 |
| GJR-t | 0.381 | 0.397 | +0.017 | -0.005, +0.038 | 3.54 / 3.24 | 0.35% / 0.32% | 0.151 / 0.141 | 0.999 |
| VIX-only | 0.404 | 0.403 | -0.001 | -0.003, +0.002 | 3.11 / 3.11 | 0.31% / 0.31% | 0.135 / 0.136 | 1.000 |
| HAR-RV | 0.356 | 0.367 | +0.011 | -0.038, +0.061 | 4.85 / 5.38 | 0.49% / 0.54% | 0.140 / 0.121 | 0.956 |
| HAR-VIX | 0.358 | 0.378 | +0.021 | -0.083, +0.116 | 4.61 / 3.84 | 0.46% / 0.38% | 0.150 / 0.125 | 0.812 |
| COMB | 0.356 | 0.385 | +0.029 | -0.015, +0.078 | 3.38 / 3.69 | 0.34% / 0.37% | 0.146 / 0.128 | 0.971 |

Verified:
* Exposure paths differ little for GARCH, GJR-t and VIX-only (correlation 0.999+: with persistent GARCH dynamics and the cap, a 22-day average is almost the 1-day forecast). They differ for HAR (0.81 to 0.97), where the 22-day regression is a separately fitted model.
* The 22-day signal has a lower exposure standard deviation for every HAR-family and COMB strategy, but a **lower turnover only for GARCH, GJR-t and HAR-VIX**; HAR-RV and COMB trade more at 22 days. So "22-day = smoother = cheaper" holds for some models and fails for others.
* Cost differences are at most 0.08 pp a year (HAR-RV: +0.05, HAR-VIX: -0.08), too small to change a Sharpe ranking; gross Sharpe differences (22 minus 1) have the same sign as net ones for every model.
* Net Sharpe is higher at 22 days for GARCH, GJR-t, HAR-RV, HAR-VIX and COMB (by 0.01 to 0.03), but no interval excludes zero (smallest p-value 0.13 for GJR-t). No Sharpe difference between horizons is statistically distinguishable from zero. Neither horizon outperforms buy-and-hold after costs.

Interpretation (not tested): the 22-day signal's small, insignificant advantage seems to come from the volatility signal, not from lower costs. Costs are small in this design because daily exposure changes are small and the cap binds.

## Open points requiring your approval

See section 8 of `week6_implementation.md` (risk-free placeholder, cash start, daily rebalancing, mu = 0, FHS seed, block length).
