# Walk-forward engine: specification

This document describes **how** the engine produces forecasts and how those forecasts are meant to be evaluated. It contains no results.

Code: `src/engine.py` (engine), `src/models/engine_models.py` (models), `src/run_engine.py` (runner), `config.yaml` (frozen settings), `tests/test_engine.py` (tests). The written analysis plan is in `LOG.md`, entry `[PLAN-01]`.

---

## 1. What the engine is for

It produces **every out-of-sample variance forecast in one table, with no look-ahead**. Every later analysis (scores, tests, strategy) reads only that table. Nothing else produces forecasts.

Idea in one sentence: *pretend to live through the out-of-sample period day by day; each month refit the models on what was known before that month, and forecast each day using only what was known at that day's close.*

---

## 2. Timeline and information rules

| Rule | How it is enforced |
|---|---|
| The information set at day *t* is the **close of day t** (Nifty close and India VIX close of the same day). Nothing dated *t+1* or later. | Models receive a data frame cut at the allowed date. The VIX and Nifty closes are checked to be aligned on the same date. |
| Parameters come only from data **before the re-estimation date**. | At each refit the model's `fit` receives rows up to the previous close only. |
| No full-sample preprocessing. | The Parkinson rescaling constant and all VIX scaling constants use training data only. |
| Targets are built **after** the forecasts, in a separate function. | `build_targets` is independent of every model; the two are joined on (origin, horizon). |
| One out-of-sample period, fixed in advance. | `oos.start` and `oos.end` in `config.yaml`. |
| Subperiods are fixed by date from events, before looking at losses. | `subperiods` in `config.yaml`. |

---

## 3. Design

**Origin.** A forecast *origin* is a trading day *t*. The forecast is made at the close of *t* for the days *t+1 … t+h*.

**Horizons.** h = 1, 5, 22 trading days.

**What is forecast.** The **mean daily variance** over *t+1 … t+h* (the cumulative variance divided by h). Dividing by h puts all horizons on the same scale, so losses are comparable across them.

**Re-estimation (monthly).** The out-of-sample origins are split into calendar months. At the first trading day of each month:

1. every model is re-estimated on data up to the **previous trading day's close**;
2. those parameters are held **fixed** for the whole month;
3. forecasts still update daily, because the inputs (returns, VIX) are new each day.

**Window.** Main design: **expanding window**, starting 2010-07-19 (first India VIX close). A rolling window (1,000 or 1,500 days) is available as a robustness run (`--window N`, planned for Week 7).

**Minimum training length.** Every refit must have at least 1,000 training days; otherwise the engine stops with an error. The first out-of-sample origin (2019-01-01) has about 2,100 training days.

**Out-of-sample period.** Origins from 2019-01-01 to 2026-12-04. At the end of the data the last h origins have no complete target; they are kept in the table with an empty target and are not scored.

```
 train (expanding) ──────────────┐ refit      Jan origins      │ refit     Feb origins
 2010-07-19 ... Dec 31 close     └─ params fixed ─► daily forecasts ┘ ... params fixed ─► ...
```

---

## 4. Inputs

Daily data frame, one row per trading day, all values known at that day's close:

| Column | Meaning |
|---|---|
| `r` | log return of the Nifty close |
| `r2` | squared return |
| `parkinson` | high-low (Parkinson) variance, rescaled with a constant fitted on training data only so it is on the same level as `r2` |
| `vix_close` | India VIX close of the **same** day. A missing close (Saturday special sessions) carries the previous close forward for at most one day. |

Implied variance from the VIX: `IV_t = (VIX_t / 100)² / 252` (252 is the day-count convention, set in `config.yaml`).

---

## 5. Models

Every model has the same interface:

```
model.name
model.fit(data, horizons)      # estimate parameters from the data it is given
model.forecast(data, h)        # Series indexed like data; the value on day t uses rows up to t only
```

| Model | Forecast | Estimated? |
|---|---|---|
| **GARCH(1,1)** | Normal errors, zero mean, manual maximum likelihood (5 starting points, best kept). Multi-step: `E[s²(t+k)] = LR + (α+β)^(k-1) · (s²(t+1) − LR)`, averaged over k = 1..h, where `LR = ω/(1−α−β)` and `s²(t+1) = ω + α·r_t² + β·s²_t` is built from day *t* only. | ω, α, β monthly |
| **GJR-GARCH-t** | Student-t errors, leverage term, fitted with the `arch` package; analytic multi-step forecast averaged over 1..h. | monthly |
| **EWMA** | Exponentially weighted average of `r2`, λ = 0.94 (RiskMetrics). Flat in h. | nothing (λ fixed) |
| **HV20** | Mean of `r2` over the last 20 days. Flat in h. | nothing |
| **VIX-only** | `c_h × IV_t`, with `c_h = mean(target) / mean(IV)` over the training origins. One constant per horizon, no regression. | c_h monthly |
| **HAR-RV** | OLS of the mean `r2` over the next h days on daily, weekly (5-day mean) and monthly (22-day mean) `r2`. One regression per horizon, HAC standard errors. | monthly |
| **HAR-VIX** | HAR-RV plus `IV_t` as a regressor. | monthly |
| **COMB** | Equal-weighted average of the **GJR-t, HAR-RV and HAR-VIX** forecasts. Members fixed in advance. Computed from the table, not a separate fit. | no |

**HAR floor.** A level regression can forecast a negative variance. HAR forecasts are floored at the **lowest 22-day mean of `r2` in the training window** (training data only). The number of origins where the floor is used is written to the fit log (`floored_h*`), so a model that relies on it is visible.

**HAC standard errors.** Newey-West lag = (h − 1) + floor(4·(T/100)^(2/9)). The (h − 1) part covers the overlap of h-day targets; the second part covers remaining autocorrelation. These affect coefficient inference only, not the forecasts.

---

## 6. Targets (the "actual" variance)

There is no intraday data, so realised variance is proxied:

| Column | Definition |
|---|---|
| `target_r2` (primary) | mean of `r2` over *t+1 … t+h* |
| `target_pk` (robustness) | mean Parkinson variance over *t+1 … t+h* |

The proxy is noisy but unbiased for the variance; this is why the loss function matters (see section 9). Targets are empty (not zero) where the h-day window is incomplete.

---

## 7. Output: the forecast table

One row per **(origin, h)**. Columns: the model forecasts first, then the targets.

| origin | h | GARCH | GJR-t | EWMA | HV20 | VIX-only | HAR-RV | HAR-VIX | COMB | target_r2 | target_pk |
|---|---|---|---|---|---|---|---|---|---|---|---|

Saved as `results/tables/08_forecast_table.csv`, together with:

- `08_fit_log.csv`: one row per refit and model (training window, parameters, floor counts);
- `08_scores*.csv` and `08_shift_diagnostic.csv`: convenience outputs of the runner.

All models share **exactly the same origins**, so every comparison is on the same days against the same target. A missing forecast on any origin stops the run.

---

## 8. Safeguards against look-ahead

1. **Causal guard (built into every run).** For the first origin of each month the forecast is recomputed from data cut at that origin. If the number differs, the model used later data and the engine raises `LeakageError`.
2. **Future-change test.** Multiply all data after a date by 50: every forecast up to that date must be identical.
3. **Peeking-model test.** A model that reads the future is caught by the guard.
4. **Shift-the-target test.** Score each model against the true target and against the target shifted one day. A model with leaked information collapses when shifted; an honest volatility forecast loses very little, because volatility is persistent. (Tested with a deliberate oracle.)
5. **Parameter-recovery tests.** Fit on simulated GARCH data and recover the true parameters; HAR recovers a known simulated process.
6. **Timing test.** The same-day correlation between the Nifty return and the change in log VIX is the strongest across lags −2…+2, and the VIX jumps on the same day as a known sell-off.
7. **Config tests.** The out-of-sample dates exist, start equals the project test start, the model list in config matches the code, the first origin has enough training data.

---

## 9. How the forecasts are evaluated (frozen plan)

The engine only produces the table. Evaluation reads the table. The plan below is fixed in `config.yaml` / `LOG.md [PLAN-01]`. The evaluation code is `src/forecast_eval.py`, `src/mcs.py` and `src/run_week5.py` (Week 5); results are in `results/week5_report.md`. Differences from the plan above: QLIKE is used in the normalised form x/f - ln(x/f) - 1 (same ranking), and Diebold-Mariano uses the Harvey-Leybourne-Newbold correction with Student-t p-values.

**Loss functions** (forecast *h*, actual proxy *x*):

| Loss | Formula | Use |
|---|---|---|
| **QLIKE** (primary) | `ln h + x / h` | Ranks models correctly even when the proxy is noisy. Can be negative, so compare by **differences**. |
| MSE | `(x − h)²` | Secondary. Compare by **ratios**. |
| MAE | `|x − h|` | Secondary. |

**Tests:**

| Test | What it asks | Details |
|---|---|---|
| **Diebold-Mariano** | Is model A's average loss different from the benchmark's (GARCH)? | Bartlett-kernel Newey-West variance of the loss difference, lag ≥ h − 1 (here (h−1) + floor(4(T/100)^(2/9))). Negative statistic favours the challenger. Normal p-values. |
| **Model Confidence Set** (90%) | Which models cannot be separated from the best? | Hansen-Lunde-Nason T_max statistic, circular block bootstrap, 2,000 draws, block = max(10, 2h), p-values are the running maximum across elimination steps. |
| **Non-overlapping check** | Do conclusions survive when targets don't overlap? | Use every h-th origin only. |
| **Encompassing regression** | Does one forecast carry information the others lack? | `RV = a + b1·GARCH + b2·HAR-RV + b3·IV`, HAC errors, in-sample and out-of-sample. |

**Overlap.** Daily origins with h-day targets overlap, so loss differences are autocorrelated up to lag h − 1. Every test above either uses a HAC variance, a block bootstrap, or non-overlapping origins for this reason.

**Subperiods** (chosen by date from events, before looking at losses):

| Subperiod | Definition |
|---|---|
| Crash | 2020-02-20 to 2020-06-30 |
| Aftermath | 2020-07-01 to 2020-12-31 |
| Calm | everything else, excluding origins whose target window overlaps the crash |
| VIX regimes | terciles of the VIX in the **training** sample |

---

## 10. Configuration (`config.yaml`)

| Key | Meaning |
|---|---|
| `oos.start`, `oos.end` | First and last forecast origin |
| `horizons` | 1, 5, 22 |
| `engine.reestimate` / `window` | monthly / expanding |
| `engine.rolling_windows` | 1000, 1500 (Week 7 only) |
| `engine.min_train_obs` | 1000 |
| `engine.causal_check` | true |
| `models`, `combination` | model list and COMB members |
| `ewma_lambda`, `vix_day_count` | 0.94, 252 |
| `targets`, `primary_target` | proxies |
| `losses`, `tests`, `subperiods` | the evaluation plan |
| `strategy`, `risk`, `bootstrap` | frozen 2026-12-10 (Week 6); see `week6_implementation.md` |

---

## 11. How to run and extend

```
python -m src.run_engine                 # main run, about 2.5 minutes
python -m src.run_engine --window 1000   # rolling-window variant
python -m pytest tests/test_engine.py    # engine tests
```

To add a model: write a class with `name`, `fit(data, horizons)` and `forecast(data, h)` in `src/models/engine_models.py`, add it to `default_models()` and to `models` in `config.yaml` (a test checks the two lists agree). Adding a model after the freeze must be labelled **exploratory**.

---

## 12. Known limitations of the design

- **Proxy noise.** `r2` is a one-day squared return; it is unbiased but very noisy. Parkinson is a robustness check, not a better proxy of the same thing (it ignores overnight moves).
- **Overlapping targets.** Effective sample sizes at h = 22 are about 1/22 of the number of origins.
- **Single days.** A handful of extreme days can dominate average losses.
- **Level HAR with a floor.** HAR in levels fitted on a noisy daily target can forecast negative variances; the floor prevents explosive losses but, if used often, is a sign of a poor model (the fit log reports how often).
- **Not a strict pre-registration.** The out-of-sample period was seen in earlier notebooks, so the freeze is "before the engine's results", not "before any look at the sample".
