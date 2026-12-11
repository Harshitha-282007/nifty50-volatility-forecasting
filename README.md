# Volatility Prediction (NIFTY)

```
data/raw/          untouched NSE CSVs + README with download dates
data/processed/    generated; git-ignored
src/               data.py, estimators.py, models/, engine.py, evaluation.py, risk.py, strategy.py
tests/             leakage, parameter recovery, estimator unit tests
notebooks/         01_data_audit ... 07_robustness (exploration only)
config.yaml        sample dates, horizons, strategy parameters (frozen in Week 4)
results/           tables and figures written by scripts
paper/             write-up
LOG.md             research log
```

## Range-based estimators, HAR and HAR-VIX

Everything is reproduced with:

```
pip install -r requirements.txt
python -m pytest -q                 # 40 tests
python -m src.run_range_har         # all tables (results/tables/06_*) and figures (results/figures/06_*)
```

Read the results in `notebooks/06_range_har.ipynb`; decisions and predictions are in `LOG.md` (EXP-05).

**Estimators** (`src/estimators.py`; variance, decimals; a missing or inconsistent bar gives NaN, never 0)

| | |
|---|---|
| r² | ln(C_t / C_{t-1})² |
| Parkinson | ln(H/L)² / (4 ln 2) |
| Garman-Klass | ½ ln(H/L)² − (2 ln 2 − 1) ln(C/O)² |
| Rogers-Satchell | ln(H/O) ln(H/C) + ln(L/O) ln(L/C) |

A bar is invalid if any price is missing or not positive, H < L, H < max(O, C) or L > min(O, C).

**Simulation** (`src/simulation.py`): driftless Brownian motion, fixed seed, sampled at N steps a day. Sampling misses part of the true extremes, so the estimators are also reported after the Broadie-Glasserman-Kou shift (0.5826 σ√Δt on the high and low).

**HAR** (`src/models/har.py`): for each measure v, `y = b0 + bd v_t + bw mean(v_t..v_{t-4}) + bm mean(v_t..v_{t-21}) [+ g IV_t]`, with target `y = mean(v_{t+1..t+h})`, h in {1, 5, 22} from `config.yaml`, and `IV_t = (VIX_t / 100)² / 252`. 4 measures x 2 (with/without VIX) x 3 horizons = 24 models. Each model uses one measure throughout. Features use data up to the close of t only.

**Sample and evaluation** (`src/run_har.py`): one fit on 2010-07-19 to 2018-12-31, parameters then frozen, scored on origins from 2018-12-31 whose targets start in 2019. Training origins are those whose whole target window is inside training. All 24 models use the same origins within a horizon. Metrics: RMSE, MAE, QLIKE; Diebold-Mariano for baseline against VIX. Newey-West standard errors with lag (h − 1) + floor(4 (T/100)^(2/9)): 7, 11, 28.

**Assumptions and choices that are not in the brief** (each has a decision record in `LOG.md`):
- Each model forecasts its own measure. Models of different measures are ranked on a common target after rescaling by a constant fitted on training data.
- Negative or very low variance forecasts are floored at the model's lowest training fitted value.
- The three range estimates for 5 Oct 2012 (erroneous orders) are blanked in the HAR work; results with that day kept are saved as `06_*_with_5oct2012.csv`.
- Overnight: the "open" in the data before 18 Oct 2010 appears not to contain overnight news (overnight share about 1%, 21% after, 40% in 2019-2026), which affects Garman-Klass and Rogers-Satchell in the early sample.

**Tests** (`tests/test_range_estimators.py`, `tests/test_har.py`): non-negative estimates for valid bars; zero for flat bars; hand-checked values; invalid bars flagged and missing prices give NaN; Brownian-motion simulation (fixed seed, tolerance of 4 standard errors plus 1% for the remaining discretisation, not a loose threshold); HAR components, targets, look-ahead and missing-value handling, sample splits, coefficient recovery, forecast floor, and a full-pipeline check that all models share the same samples and no training target reaches the test period.

## Research questions A-D: HAR and VIX against GARCH, EWMA and HV-20

```
python -m src.run_questions      # tables results/tables/07_*.csv, figures results/figures/07_*.png
```

* Target: mean r² over the next h = 1, 5, 22 trading days (no intraday data). Twelve models on identical test origins: GARCH(1,1) (manual MLE, exact multi-step mean-reverting forecast), EWMA 0.94, HV20, VIX-only (one training-fitted constant times the implied variance) and the 8 HAR / HAR-VIX models. Forecast constants and parameters use the training sample only.
* Tests: Diebold-Mariano with Newey-West lags; Model Confidence Set (`src/mcs.py`, Hansen-Lunde-Nason T_max, moving-block bootstrap); encompassing regression RV = a + b1 GARCH + b2 HAR + b3 VIX² with HAC errors; calm / crash (Feb-Jun 2020) / aftermath groups; rolling one-year relative loss.
* Notebook: `notebooks/07_research_questions.ipynb` (your predictions, tables, "What this shows" under each, conclusions against the predictions). Decisions and results: LOG.md, EXP-06.
* Tests: `tests/test_mcs.py`, `tests/test_questions.py` (multi-step GARCH formula, no look-ahead in the baselines, regime grouping, identical origins for all models, training-only VIX constant). The full suite is `python -m pytest`.

## Walk-forward engine (Week 4)

```
python -m src.run_engine                 # results/tables/08_forecast_table.csv (+ fit log, scores, shift diagnostic)
python -m src.run_engine --window 1000   # rolling-window variant (Week 7 robustness), suffix _roll1000
```

* `src/engine.py`: re-estimates every model on the first trading day of each month using data up to the previous close (expanding window from 2010-07-19), forecasts daily with those parameters, then builds the targets in a separate function and joins on (origin, h). Any model with `fit(data, horizons)` and `forecast(data, h)` plugs in (`src/models/engine_models.py`: GARCH, GJR-t, EWMA, HV20, VIX-only, HAR-RV, HAR-VIX; COMB is the equal-weighted average of GJR-t, HAR-RV and HAR-VIX).
* The forecast is the mean daily variance over t+1 ... t+h. The table has one row per (origin, h): model forecasts, then `target_r2` and `target_pk`. Every later analysis reads only this table.
* Look-ahead guard: for the first origin of each month the forecast is recomputed from data cut at that origin; a difference raises `LeakageError`.
* Out-of-sample dates, models, horizons, losses, tests and subperiods are fixed in `config.yaml` (frozen 2026-12-09; the written plan is LOG.md `[PLAN-01]`). The Week 6 strategy parameters are not yet specified.
* Tests: `tests/test_engine.py` (monthly blocks, parameters from before the month only, future data cannot change earlier forecasts, a peeking model is caught, the shift-the-target-one-day test, parameter recovery, VIX/Nifty timing, config and model list agree).
* Known weakness: the level HAR-VIX is floored on 28% (h = 1) and 14% (h = 5) of origins; see LOG.md EXP-07.

## Week 5: forecast evaluation by horizon

```
python -m src.run_week5        # about 15 seconds; reads 08_forecast_table.csv, writes 09_* tables, one figure and the report
```

* `src/forecast_eval.py`: QLIKE (x/f - ln(x/f) - 1) and MSE, the common evaluation dataset with documented exclusions, loss tables and ratios to GARCH, Diebold-Mariano with the Harvey-Leybourne-Newbold correction, Mincer-Zarnowitz with a Wald test, Clark-West (nested pairs only, verified from the fit log), encompassing regression. All standard errors are Newey-West. The Model Confidence Set is `src/mcs.py`.
* `src/run_week5.py`: runs everything per horizon, draws the loss-ratio-by-horizon figure and writes `results/week5_report.md`. The conclusions section of the report is hand-written in `results/week5_conclusions.md`.
* Tests: `tests/test_forecast_eval.py` (hand-checked loss values, invalid-input errors, exclusions and alignment, DM size and power under MA(h-1) dependence, HLN factor, MZ and encompassing recovery, Clark-West hand value and power, nesting check, reproducibility of the pipeline with a fixed seed). Decisions and results: LOG.md, EXP-08.

## Week 6: VaR / ES and the volatility-targeted portfolio

```
python -m src.run_week6        # about 1 minute; tables results/tables/10_*.csv, figures results/figures/10_*.png
```

Reads the Week 4 forecast table; nothing from Weeks 3-5 is modified. Method, formulas, assumptions, tests and limitations: `week6_implementation.md`; Investigations E and F: `results/week6_findings.md`. Strategy parameters (target vol, L_max, cost, risk-free) are frozen in `config.yaml` (the risk-free rate is a placeholder). Tests: `tests/test_risk.py`, `tests/test_strategy.py`.
