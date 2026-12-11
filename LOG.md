# Research Log

Add a new entry for every decision, experiment or change to config.yaml.

---

## Templates

Write each entry when the thing happens, not afterwards. The log becomes the paper's methods and limitations sections.

### Change entry (config changes, data work)
```
### YYYY-MM-DD: <short title>
- **Question / goal:**
- **What I did:**
- **Result:**
- **Decision / next step:**
- **Files touched:**
```

### Paper note
```
## [PAPER] Author (Year) — Short title — YYYY-MM-DD
Priority: Core / Skim / Ref   Link:
Question they ask:
Data + sample + horizons:
Method (models, proxy, loss, tests):
Main finding (my words, 2 sentences):
One thing I'd do differently / a weakness:
What it implies for MY project (a hypothesis, a design choice, a check):
Open questions it raised:
```

### Concept note
Concept notes live in `docs/concepts.md`, in the same format:
```
## [CONCEPT] e.g. QLIKE robustness — YYYY-MM-DD
One-line definition:
Derivation / why it is true (or link to my handwritten page):
When it fails / assumptions:
Where it shows up in this project:
Self-check question + my answer without notes:
```

### Hypothesis and experiment card (top half written before running)
```
## [EXP-07] Does VIX help HAR at h=22? — YYYY-MM-DD
Hypothesis + reasoning (written BEFORE running):
Prediction (number or direction):
Design: models, sample, proxy, loss, test, config hash/commit:
--- after running ---
Result (numbers, table/figure path):
Prediction right/wrong? Why do I think so:
Confirmatory or exploratory? (was it in the frozen plan?)
Next step:
```

### Decision record
```
## [DECISION] Sample start for range RV = YYYY-MM-DD — YYYY-MM-DD
Context:
Options considered:
Chosen + why:
What would make me revisit it:
```

### [PLAN-01] Analysis plan, frozen 2026-12-09 (Week 4)
Machine-readable copy: `config.yaml`. Anything added after this date is labelled **exploratory** in the paper.
**Honest status of "frozen":** the out-of-sample period (2019-01-01 onwards) was already looked at in EXP-05 and EXP-06 (fixed parameters, one fit on 2010-2018). So the plan is frozen before the *engine's* results were examined, but not before this sample was seen at all, and the choice of models (VIX-only, HAR-VIX) was informed by EXP-05/06. Notebooks 05-07 are exploratory. One more thing that was seen before the freeze: HAR-VIX at h = 1 and 5 is degenerate in the engine (see EXP-07).
- **Information set:** the close of day t, including the India VIX close of day t. Parameters use data up to the previous close of the re-estimation date; no full-sample preprocessing (the Parkinson rescaling constant and all VIX constants use training data only).
- **Out-of-sample period:** origins 2019-01-01 to 2026-12-04 (`oos` in config.yaml). First training window: 2010-07-19 (first VIX) to 2018-12-31, 2,098 days, more than the 1,000-day minimum. Origins whose h-day target is incomplete at the end of the data are not scored.
- **Design:** re-estimate on the first trading day of each month, expanding window from 2010-07-19. Rolling windows of 1,000 and 1,500 days are Week 7 robustness only.
- **Models (8):** GARCH(1,1) normal (manual MLE), GJR-GARCH-t, EWMA (lambda 0.94, fixed), HV20, VIX-only (c * IV, c from training), HAR-RV, HAR-VIX (both fitted by OLS on mean r2 with HAC errors), and COMB = equal-weighted average of GJR-t, HAR-RV, HAR-VIX. Members fixed now. Range-based HAR models (EXP-04/05) are not in the Week 6 set; they stay in the research-questions notebook.
- **Gradient boosting (optional ML check):** not included. Decide after the Week 7 paper; if added it is exploratory.
- **Horizons:** 1, 5, 22 trading days. The forecast is the MEAN daily variance over t+1 ... t+h (the cumulative variance divided by h), so losses are comparable across horizons.
- **Targets (proxies):** mean r2 over t+1 ... t+h (primary), mean Parkinson variance (robustness). No intraday data, so r2 is the only proxy GARCH forecasts natively.
- **Losses:** QLIKE (primary, robust to a noisy proxy), MSE and MAE (secondary). Ratios for squared losses, differences for QLIKE (it can be negative).
- **Tests:** Diebold-Mariano against GARCH with Newey-West lag (h-1) + floor(4 (T/100)^(2/9)) = 7, 11, 28 at T about 2,000 (always at least h-1); Model Confidence Set 90% (circular block bootstrap, 2000 draws, block max(10, 2h)); every-h-th-origin (non-overlapping) check; encompassing regression RV = a + b1 GARCH + b2 HAR-RV + b3 IV with HAC errors.
- **Subperiods (chosen by date, from events):** crash 2020-02-20 to 2020-06-30 (the window in the Week 4 plan; EXP-06 used 1 Feb to 30 Jun, which was a different, earlier choice); aftermath 2020-07-01 to 2020-12-31; calm = the rest, excluding origins whose target window overlaps the crash; VIX regimes by terciles of the training sample.
- **Strategy parameters for Week 6:** NOT FROZEN at this date. Frozen later on 2026-12-10 (before any strategy result): see EXP-09 and `config.yaml: strategy`.

## [EXP-07] Walk-forward engine (Week 4) — 2026-12-09
**Context:** one engine for every out-of-sample forecast. `src/engine.py` (engine, targets, diagnostics), `src/models/engine_models.py` (GARCH, GJR-t, EWMA, HV20, VIX-only, HAR-RV, HAR-VIX), `src/run_engine.py`, `tests/test_engine.py` (21 tests). Table: `results/tables/08_forecast_table.csv`, 1,966 origins x 3 horizons; also 08_fit_log, 08_scores, 08_scores_nonoverlap, 08_shift_diagnostic.
**Checks:** (1) causal guard: the first origin of each month is re-forecast from data cut there; the full run (96 refits) raised no LeakageError, and a model that reads the future is caught in a test. (2) Altering all data after a date leaves every earlier forecast unchanged. (3) Shift test: a deliberately leaky oracle's MSE rises more than 10 times when the target is shifted one day; the honest models' MSE rises 0% to 7%. (4) Parameter recovery: the engine's GARCH recovers (alpha, beta) on simulated data; the HAR recovers total persistence of a simulated HAR process. (5) Timing: the same-day correlation of the Nifty return and the change in log VIX is the largest in absolute value among lags -2..2, and the VIX jumps on 4 Jun 2024, the day of the fall. (6) EWMA and HV20 reproduce the h = 1 QLIKE of notebook 04 (-8.390, -8.377).
**Decision (after seeing a degenerate result):** the first run gave HAR-VIX a mean QLIKE of +878 at h = 1. Cause: once the 2020 crash is in the training window, the level regression gets a negative constant and forecasts a negative variance at low VIX; `fit_har`'s floor then fell back to the 1st percentile of daily r2, which is about zero. I changed the floor, for both HAR models, to the lowest 22-day mean of r2 in the TRAINING window (a quieter month than any seen in training is not credible). The change was made because the result was degenerate, not because of any ranking; it was not tuned on the scores. The old floor and the new floor are both training-only.
**Result that remains:** the floor is still used on 555 of 1,966 origins (28%) for HAR-VIX at h = 1 and 281 (14%) at h = 5, and 0 at h = 22. HAR-RV is floored once. So HAR-VIX in levels, fitted on a noisy daily r2 target with the crash in the window, is a poor model at short horizons; its QLIKE is -7.78 (h = 1) and -7.90 (h = 5), the worst of the eight. Not changed, because switching to a log-HAR would be a change of model family; it is left for a decision. COMB still contains it.
**First scores (QLIKE vs r2, h = 1 / 5 / 22):** COMB -8.450 / -8.418 / -8.222; VIX-only -8.444 / -8.421 / -8.192; GJR-t -8.433 / -8.393 / -8.248; GARCH -8.410 / -8.359 / -8.195; EWMA -8.390 / -8.329 / -8.139; HV20 -8.377 / -8.315 / -8.137; HAR-RV -8.370 / -8.284 / -8.167; HAR-VIX -7.779 / -7.901 / -8.205. No significance tests yet (Week 5). Monthly re-estimation moves GARCH h = 1 from -8.399 (fixed fit, EXP-05) to -8.410.
**Not done:** rolling-window run (`python -m src.run_engine --window 1000`, Week 7); gradient boosting; Week 6 strategy parameters; the Week 4 "Learn" self-check questions are left for the owner to answer.

## [EXP-08] Week 5: forecast evaluation by horizon on the engine table — 2026-12-09
**Context:** evaluation of the Week 4 table (8 models, h = 1, 5, 22, origins 2019-01-01 to 2026-12-04) under PLAN-01. Code: `src/forecast_eval.py` (formulas and tests), `src/run_week5.py` (pipeline, figure, report); tests `tests/test_forecast_eval.py` (27 tests). Outputs `results/tables/09_*.csv`, `results/figures/09_loss_ratio_by_horizon.png`, `results/week5_report.md` (conclusions are hand-written in `results/week5_conclusions.md`). Week 4 outputs and forecasting code were not changed (checksums identical before and after).
**Decisions:**
- *QLIKE form.* The brief's QLIKE, x/f - ln(x/f) - 1, replaces the ln f + x/f used in EXP-05 to EXP-07. They differ by a term that depends only on the proxy (checked: the difference is the same constant, 9.8945, for every model), so rankings, DM and MCS are unchanged; ratios become meaningful because the loss is non-negative. Levels are not comparable with earlier tables.
- *Excluded origin.* The form contains ln(x), so the one h = 1 origin with r2 = 0 exactly (target day 2024-05-08: Nifty closed unchanged at 22,302.5) is excluded for all models. Also excluded: the last 1, 5 and 22 origins (target window past the end of the data). Nothing else: no missing or non-positive forecasts.
- *DM.* Bartlett Newey-West lag (h-1) + floor(4(T/100)^(2/9)) per PLAN-01, HLN factor, Student-t p-values. HLN was derived for a rectangular kernel at lag h-1, so the correction is approximate. A non-overlapping (every h-th origin) QLIKE check is saved in `09_dm_nonoverlap.csv`.
- *Clark-West* only for HAR-RV against HAR-VIX (nesting read from the fit log; squared error only, one-sided). Every other pair is listed as ineligible with a reason.
- *Encompassing* uses VIX-only as h_VIX, HAR-RV as h_HAR, GARCH as h_GARCH.
- *MCS* 90%, 2000 draws, block max(10, 2h), seed 0, QLIKE headline and MSE secondary.
**Result (QLIKE):** h = 1 COMB best, significantly better than GARCH (HLN-DM -3.94), MCS = {COMB, VIX-only, GJR-t}. h = 5 VIX-only best (DM -1.97, p = 0.049), MCS = {VIX-only, COMB, GJR-t}. h = 22 GJR-t best but no significant difference from GARCH (p = 0.159) and all 8 models in the MCS. MSE separates nothing (smallest DM p = 0.088).
**A:** range-HAR is not in the table, so it was not assessed. VIX-only beats all three baselines at h = 1 and 5 (borderline against GARCH, p = 0.053 and 0.049) and not at h = 22. GJR-t does as well as the VIX models. HAR-VIX (levels) is the worst on QLIKE at h = 1 and 5 because of the floor.
**B:** VIX's benefit varies with horizon, but does not simply grow: QLIKE advantage and the gain in HAR (Clark-West, MSE ratio) peak at h = 5; the encompassing t on VIX (2.20, 2.94, 3.65) and long-horizon calibration (only VIX-based forecasts pass Mincer-Zarnowitz at h = 22) rise with horizon.
**C:** VIX survives alongside GARCH and HAR at every horizon (b3 p = 0.028, 0.003, < 0.001); Clark-West agrees (p = 0.034, 0.021, 0.042). GARCH and HAR forecasts are 0.87 to 0.97 correlated (VIF up to 26), so their own coefficients are unreliable. The h = 1 p-value would not survive a Bonferroni correction over three horizons.
**Caveats:** noisy proxy so "not rejected" mostly reflects low power; overlap (89 non-overlapping origins at h = 22); borderline p-values (0.049 to 0.055); this period was already seen in EXP-05 to EXP-07, so results are exploratory in the sense of PLAN-01; HAR-VIX floor unresolved.

## [EXP-09] Week 6: VaR / ES backtests and the volatility-targeted portfolio - 2026-12-10
**Context:** `src/risk.py`, `src/strategy.py`, `src/run_week6.py`, `src/plots_week6.py`, `tests/test_risk.py`, `tests/test_strategy.py`; outputs `results/tables/10_*`, `results/figures/10_*`, `results/week6_findings.md`; full description in `week6_implementation.md`. Weeks 3-5 code and outputs unchanged; 145 tests pass.
**Decisions (strategy parameters, frozen by the owner on 2026-12-10 before any strategy was run):** sigma_target = 15.405% (training-window std x sqrt 252, 2,098 days to 2018-12-31); L_max = 1.0; c = 10 bps per unit traded; constant 6% p.a. risk-free (PLACEHOLDER, no T-bill series); daily rebalancing; start from cash.
**Decisions (mine, to approve):** mu = 0 for all models; FHS also for non-GARCH models; FHS pool seeded with in-sample residuals of the first fit; block length 22; ES test B = 10,000, min 5 exceptions; raw VIX reported as a separate signal.
**Status of results:** exploratory (the OOS period was already seen). See `results/week6_findings.md`.

## Surprise log
One line each; surprises are where research questions come from. See the section at the end of this file.

---

### 2026-12-07: Raw data download
- **Question / goal:** Get Nifty 50 OHLC, Nifty 50 TRI and India VIX as raw files.
- **What I did:** Wrote `src/download.py` and ran `python -m src.download`. OHLC and TRI come from niftyindices.com; VIX comes from the NSE API.
- **Result:** OHLC 1995-11-03 to 2026-12-04 (7733 rows); TRI 1999-06-30 to 2026-12-04 (6824 rows); VIX 2010-07-19 to 2026-12-04 (4063 rows). The SHA-256 hashes are in `data/raw/manifest.json`.
- **Decision / next step:** The VIX API has no data before July 2010, so decide whether to find the 2008–2010 VIX elsewhere or start any sample that uses VIX in 2010. Handle the missing OHLC row on 1996-10-30 in the data audit.
- **Files touched:** src/download.py, data/raw/*, requirements.txt

### 2026-12-07: Data cleaning
- **Question / goal:** Audit and clean the three raw series.
- **What I did:** Ran `notebooks/01_data_audit.ipynb`.
- **Result:** Clean files in `data/processed/` (main one: `merged_daily.csv`); reports in `results/tables/01_*.csv` and `results/figures/01_series_overview.png`.
- **Decision / next step:** Missing values left blank and flagged (VIX zeros set to blank); 5 Oct 2012 kept and flagged; weekend sessions kept and flagged; full history kept. VIX 2013-08-22 (close below low) kept and flagged. Next: volatility estimators.
- **Files touched:** notebooks/01_data_audit.ipynb, data/processed/*, results/*

### 2026-12-08: Experiment 1, stylised facts

**Predictions (fill in BEFORE reading the takeaways below or opening the notebook)**
- Kurtosis of daily Nifty returns:
- Lag at which the ACF of r² drops below 0.1:

<br><br><br><br><br><br><br><br><br><br>

- **What I did:** Ran `notebooks/02_stylised_facts.ipynb`.
- **Result (one line per figure):**
  - Fig 1, distribution: Returns have far fatter tails than a normal (kurtosis about 12.4 against 3; 45 days beyond 4 standard deviations where a normal expects about 0.5), and kurtosis differs a lot between periods.
  - Fig 2, ACF: Returns are nearly uncorrelated but their size is persistent: |r| stays above 0.1 for weeks, while r² first dips below 0.1 at lag 8, goes back above it at several later lags, and is sensitive to outliers (lag 25 without the 10 largest days).
  - Fig 3, leverage: There is a leverage effect: falls are followed by more volatility than rises of similar size, the gap is widest after big moves, and the correlation fades towards zero over about a month.
  - Fig 4, VIX premium: The VIX premium is positive on average and on about 81% of days (Newey-West t about 2.6), but it varies over time, was negative on average in 2020 and slightly in 2026, and turns sharply negative when volatility jumps unexpectedly.
- **Decision / next step:** Sample-start decision record (to be filled in the notebook).
- **Files touched:** notebooks/02_stylised_facts.ipynb, results/figures/02_*, results/tables/02_*

### 2026-12-08: Decision record, India VIX sample start
- **Decision:** India VIX sample starts 19 Jul 2010.
- **Why:** It is the earliest date the NSE source returned, although VIX launched in 2008. I considered starting in 2012 but found no specific data error in 2010–2011 to justify dropping it, and that period includes the 2011 high-volatility episode.
- **What I lose:** No VIX data for 2008 to mid-2010, including the 2008 crisis, so results involving VIX may not carry over to a crisis of that kind.
- **Rule for comparisons:** Models with and without VIX are compared on the same dates, from 19 Jul 2010.
- **Still open:** Sample starts for Nifty OHLC and Nifty TRI. Optional robustness check from Jan 2012.

### 2026-12-08: Baseline models (20-day variance, EWMA)
- **Question / goal:** How well do the two baselines forecast next-day variance, and does fitting λ help?
- **Setup:** Actual = next day's r² and rescaled Parkinson. Train 19 Jul 2010 to 31 Dec 2018, test from 1 Jan 2019. λ fitted by minimising QLIKE. λ grid: 0.85, 0.90, 0.92, 0.94, 0.96, 0.98.
- **Result:**
  - Baselines: Both baselines follow the overall level well but react late: they rise after volatility jumps and stay high after it has fallen. Over the whole sample EWMA 0.94 scores better than the 20-day average on QLIKE against both actual measures.
  - λ range: A small λ reacts and fades quickly but is jumpier; a large λ is smooth and slow. Over the whole sample QLIKE is best near 0.92 and clearly worse at 0.98.
  - Fitted λ: The λ fitted on 2010-2018 is 0.958, but on 2019 onwards it did worse than the fixed 0.94 (Diebold-Mariano about 2.4 to 2.7 in favour of 0.94) and was not distinguishable from the 20-day average. The test curve bottoms near 0.91, which is only known with hindsight: the best λ is not stable over time. Dropping 5 Oct 2012 does not change the comparison between fitted and 0.94.
- **Decision / next step:** Keep 20-day and EWMA 0.94 as benchmarks. Do not retune λ using the test result. Next: GARCH(1,1).
- **Files touched:** notebooks/03_baseline_models.ipynb, results/figures/03_*, results/tables/03_*, data/processed/baseline_forecasts.csv, config.yaml

## [EXP-03] Does GARCH(1,1) beat the baselines at one-day-ahead variance? — 2026-12-09
(Numbering assumes Experiment 1 = stylised facts and EXP-02 = the baselines entry above.)

**Hypothesis + reasoning:** GARCH(1,1) lets the variance respond to shocks and decay back to a long-run level, so it should track volatility clustering better than a fixed-window average or EWMA with a fixed λ.
**Prediction:** None was written down before running. Treat the result as exploratory.
**Design:** Zero mean, normal errors, maximum likelihood (SLSQP, five starting points, constraints ω>0, α,β≥0, α+β<1). Fitted once on 19 Jul 2010 to 31 Dec 2018, then parameters frozen; test 1 Jan 2019 onwards (1,966 days). Actual = next day's r² and rescaled Parkinson, same as EXP-02. Loss = QLIKE, plus RMSE of the variance. Significance by Diebold-Mariano (Newey-West, 10 lags). No git repository, so no commit hash: `config.yaml` gained `train_start: 2010-07-19` (the same date as before).

**--- after running ---**
**Result:** ω = 9.2e-07, α = 0.050, β = 0.941; persistence 0.991, half-life about 78 trading days, long-run volatility about 16% a year. All five starting points converge to the same estimates.

| Test period, QLIKE vs Parkinson | 20-day | EWMA 0.94 | GARCH |
|---|---|---|---|
| QLIKE | -8.507 | -8.527 | -8.529 |
| RMSE (×10⁻⁴) | 4.10 | 3.84 | 3.77 |

GARCH has the lowest QLIKE and RMSE on both measures but is **not significantly better than EWMA** (DM -1.23 vs r², -0.34 vs Parkinson) and only borderline against the 20-day average (-1.55, -1.98). By regime it has the lowest RMSE everywhere and the lowest QLIKE in 8 of 12 cases. The 20-day average wins on QLIKE in the Covid period.
Residuals: no ARCH effect left in training (Ljung-Box on ẑ² p = 0.44, ARCH-LM p = 0.47); clustering remains in test (p < 0.001). Normality rejected (kurtosis 4.4 train, 5.7 test).
Paths: `results/tables/04_*.csv`, `results/figures/04_*.png`, `notebooks/04_garch.ipynb`.
**Prediction right/wrong?** No prediction recorded.
**Confirmatory or exploratory?** Exploratory: not in a frozen plan (`config.yaml` horizons and strategy are still empty).
**Next step:** Check the implementation against `arch`; try asymmetry and t errors (EXP-04).

## [EXP-04] Do asymmetry and t errors help? GJR and EGARCH, normal and t — 2026-12-09

**Hypothesis + reasoning:** EXP-01 found a leverage effect (falls raise volatility more than rises) and fat tails, so GJR/EGARCH should forecast better than symmetric GARCH, and t errors should fit the tails better than normal.
**Prediction:** None recorded before running.
**Design:** Six models with `arch` (GARCH, GJR, EGARCH × normal, t), zero mean, fitted once on the training period, parameters frozen. Same dates, actual measures, losses and DM test as EXP-03. Added: Ljung-Box on ẑ and ẑ², QQ plots against each model's assumed distribution, news impact curves, regime split (previous day's VIX terciles from training; hand-chosen calendar periods). Also compared the manual MLE from EXP-03 with `arch`.

**--- after running ---**
**Result:**
- **Manual MLE = arch.** With the same parameters the variances differ by about 1e-15 and the log-likelihoods by about 1e-12. With the same starting variance the estimates are identical (ω 9.69e-07, α 0.0500, β 0.9407). The default fits differ only through the first day's variance (manual: sample variance; arch: backcast): 49% in volatility on day one, at most 0.8% after a year.
- **In sample:** γ is clearly non-zero (GJR +0.108, t = 3.2; EGARCH -0.086, t = -4.5). In GJR, α is close to 0 (0.008, t = 1.0): almost all of the reaction is to falls. t errors give ν about 10 and lower AIC by about 35 to 43. Lowest AIC: EGARCH-t (5506), then GJR-t (5522).
- **Test (QLIKE vs r² / vs Parkinson):** GARCH -8.399 / -8.529; GJR -8.436 / -8.546; EGARCH -8.429 / -8.547. All asymmetric models beat all symmetric ones on both QLIKE and RMSE. t errors change the forecasts very little.
- **Significance:** GJR-normal beats EWMA 0.94 against r² (DM -2.64) but not against Parkinson (-1.20). EGARCH is borderline (about -2.0 and -1.0). No model is significantly better than GARCH-normal (|DM| ≤ 1.93). Twelve comparisons, so values near 2 are weak evidence.
- **Where the gain is:** the Covid period (r² QLIKE: GJR -7.38 against GARCH -7.21) and high-VIX days. From 2021 onwards all models are within about 0.02 of each other.
- **Residuals:** Nothing left in ẑ² in training. In test, clustering remains in every model (lag-10 p: GARCH 3e-9, GJR 2e-5, EGARCH 1e-6); removing the 10 largest ẑ² days lifts GARCH to 0.68 and GJR to 0.43 but EGARCH only to 0.04. QQ plots: t fits the tails much better than normal, but the left tail still falls below the line (negative skew a symmetric t cannot capture).
Paths: `results/tables/05_*.csv`, `results/figures/05_*.png`, `notebooks/05_garch_family.ipynb`, `data/processed/garch_family_forecasts.csv`.
**Prediction right/wrong?** No prediction recorded. The direction (asymmetric better) is consistent with EXP-01, but the size of the gain is small and mostly not significant.
**Confirmatory or exploratory?** Exploratory.
**Next step:** Candidates: skewed-t errors; rolling re-estimation (the parameters were never updated, which may explain the leftover clustering in test); longer horizons (config `horizons` is still empty).

## [DECISION] GARCH baseline specification: zero mean, normal errors, fitted once — 2026-12-09
**Context:** Need a first GARCH model to compare with the baselines on the same footing as EWMA, whose λ was also fitted once on training data.
**Options considered:** (a) estimate a mean; (b) zero mean; (c) rolling re-estimation; (d) fit once and freeze.
**Chosen + why:** Zero mean, normal errors, fit once. Daily mean return (0.033% train, 0.044% test) is tiny compared with the standard deviation (about 1%), and a zero mean matches the formula being implemented and the baselines. Fitting once keeps the test period out of estimation and makes the comparison simple.
**What would make me revisit it:** Leftover clustering in test residuals suggests stale parameters, so re-estimate on a rolling or expanding window. A non-zero mean matters if ẑ shows autocorrelation (training p = 0.03 to 0.06 at lag 10, weak).

## [DECISION] Starting variance convention — 2026-12-09
**Context:** The manual recursion needs σ²₁. The `arch` package uses a "backcast" instead, which made the two codes appear to disagree.
**Options considered:** Training sample variance (manual default); arch's backcast (weighted average of the first 75 squared returns).
**Chosen + why:** Keep the sample variance as the manual default, but support the backcast so the two implementations can be compared exactly. Both are tested. The effect is gone after about a year, so the choice does not matter for the test period.
**What would make me revisit it:** Fitting on a much shorter window, where the first days matter more.

## [DECISION] Regime definitions for evaluation — 2026-12-09
**Context:** Overall scores hide whether a model helps in calm or turbulent markets.
**Options considered:** Split by realised volatility on the day (uses outcomes, so it biases the comparison); split by the previous day's India VIX; hand-chosen calendar periods.
**Chosen + why:** Previous day's VIX terciles with cut-offs from training data (low ≤ 15.2, high > 18.7), so the label uses nothing from that day or later; plus three calendar periods (2019 pre-Covid, Covid crash and aftermath 1 Feb to 31 Dec 2020, 2021 onwards) for description only. The Covid group has only 229 days.
**What would make me revisit it:** If the paper needs regimes defined independently of VIX (VIX has no data before Jul 2010, and one day, 2 Mar 2024, is missing).

## [DECISION] Primary loss and significance test — 2026-12-09
**Context:** Need a loss that ranks models sensibly when "actual" variance is only a noisy proxy.
**Chosen + why:** QLIKE as primary (as in EXP-02), RMSE of variance as secondary, both against r² and against rescaled Parkinson. Diebold-Mariano with Newey-West (10 lags) on daily QLIKE differences. A model that ranks first on both proxies is more convincing than one that wins on one.
**What would make me revisit it:** DM was run on many comparisons without adjustment; a multiple-testing correction or a model confidence set may be needed for the paper.

## [EXP-05] Range-based variance estimators, HAR and HAR-VIX — 2026-12-09

**Hypotheses + reasoning (written BEFORE running; these are Claude's predictions, made from the literature and from the baselines notebook, NOT the researcher's. Write your own before reading the results):**
1. **Bias against r².** Parkinson, Garman-Klass and Rogers-Satchell use only the trading session, so they miss the overnight gap that r² contains. I expect all three to average *below* r². Notebook 03 already needed a rescaling factor of about 1.36 for Parkinson in training, which suggests about 0.7 to 0.8 of r² for the range estimators. I expect GK and RS to be a little closer to r² than Parkinson, because they use the open and close as well.
2. **Overnight share.** I expect squared close-to-open returns to be about 20% to 35% of total close-to-close variance on average, larger in the early years if the open was less informative then.
3. **VIX coefficient.** I expect γ (the VIX coefficient) to be positive and significant (HAC p < 0.05) at h = 5 and h = 22, and weaker, possibly not significant, at h = 1 for the noisy r² target. I expect the t-statistic to be largest at h = 22.
4. **Out of sample.** I expect HAR-VIX to improve on the matching HAR in QLIKE at h = 5 and 22, by a small amount, and not significantly at h = 1. I expect range-based HAR models to beat HAR-CC at h = 1 when scored on a range-based target.
5. **Simulation.** In theory (zero drift, continuous path) the three range estimators are unbiased with relative efficiency of roughly 5 (Parkinson), 7.4 (Garman-Klass) and 6 to 8 (Rogers-Satchell) against r². With discretely sampled intraday paths all three will be biased *down*, by about 1.5/√N in relative terms for Parkinson (N = steps per day). These literature figures are from memory and not checked against the papers.
**Prediction summary:** range estimators about 0.7 to 0.8 of r²; overnight share 20% to 35%; γ significant at h = 5 and 22 but not clearly at h = 1.

**Design:**
- Estimators: `src/estimators.py`. Invalid or missing bars give NaN, never zero.
- Simulation: `src/simulation.py`, driftless Brownian motion with a fixed seed.
- HAR: `src/models/har.py`. Four variance measures, each with its own daily, weekly (5-day) and monthly (22-day) average, target = mean of the next h days of the same measure, h in {1, 5, 22}; each with and without the VIX variance IV = (VIX/100)²/252. 24 models in total.
- Sample: fitted once on 19 Jul 2010 to 31 Dec 2018, tested from 1 Jan 2019 (same as EXP-02 to EXP-04). The VIX history starts 19 Jul 2010, so baselines and HAR-VIX are fitted on the same dates (decision record of 2026-12-08). Training origins are limited to those whose whole target window is inside the training period, so no training target uses test data.
- Inference: Newey-West (Bartlett) standard errors.
- Loss: RMSE, MAE and QLIKE; Diebold-Mariano for baseline against VIX.
- Config: `horizons: [1, 5, 22]` added to `config.yaml` (it was empty). No git repository, so no commit hash.

**--- after running ---**
**Result** (tables `results/tables/06_*.csv`, figures `results/figures/06_*.png`, notebook `notebooks/06_range_har.ipynb`):
- **Bias against r².** All three range estimators are below r²: mean ratio 0.77 (Parkinson), 0.73 (Garman-Klass), 0.75 (Rogers-Satchell) over 1995 to 2026; 0.73 / 0.72 / 0.77 in 2011 to 2018 and 0.60 / 0.59 / 0.58 in 2019 to 2026. Against the session variance (open to close squared) they are close to 1 in recent years (0.91 to 1.03) and 0.79 to 0.87 before 2010.
- **Overnight share (squared close-to-open return over r²).** 13% over the whole sample, but about 1% in 2001 to 17 Oct 2010, 21% from 18 Oct 2010, 31% in 2011 to 2018, 40% in 2019 to 2026 (49% in 2025, 54% in 2026). The break coincides with what I remember as NSE's pre-open session start (not verified); the earlier "open" probably does not contain overnight news.
- **Simulation (driftless Brownian motion, 100,000 days, 1,000 steps, seed 2024).** Uncorrected bias: P -4.2%, GK -5.8%, RS -5.7%. With the Broadie-Glasserman-Kou shift: within 0.1%. Efficiency against r²: 4.9, 7.4, 6.0.
- **VIX coefficient (HAC t, training).** Significant at every horizon for every measure (t from 3.0 to 7.5). For the range estimators t is larger at h = 22 (6.8 to 7.5) than at h = 1 (3.0 to 3.4); for r² it is largest at h = 1 and 5 (4.5, 4.6) and lowest at h = 22 (3.2). With VIX in, the monthly HAR coefficient nearly vanishes (GK at h = 22: 0.32 to 0.03). Result holds under three Newey-West lag rules.
- **Out of sample (own target, same dates).** VIX improves QLIKE in 11 of 12 comparisons (exception: HAR-CC at h = 1, +0.009). QLIKE gain 0.02 to 0.06, RMSE gain 1.6% to 5.4%, MAE gain 5.9% to 10.8%. QLIKE Diebold-Mariano significant at h = 1 for the three range estimators (-2.2 to -2.9) and at h = 5 for all four (-2.6 to -2.8), **not significant at h = 22** (-0.7 to -1.7). Squared-error DM -1.3 to -1.8 everywhere (never significant).
- **Ranking (common targets, training-only rescaling).** Range-based baselines beat HAR-CC on QLIKE at h = 1 and 5 even on an r² target; at h = 22 HAR-CC has the best QLIKE and HAR-P the best RMSE.
- **Sensitivity.** Keeping 5 Oct 2012 in the range-based series makes the range-based baselines fit badly (R² about 0 to 0.02) and inflates the apparent VIX gain (RMSE -6% to -14% at h = 1 and 5).
**Prediction right/wrong?** See notebook section 7. Right: ratio to r² about 0.7 to 0.8; discretisation down-bias; efficiencies; range-based HAR beats HAR-CC at h = 1; VIX direction at h = 5 and 22. Wrong: GK and RS closer to r² than Parkinson (Parkinson is closest); overnight share 20% to 35% (13% overall, because of the 2010 break); VIX weaker at h = 1 (it is significant everywhere); VIX gain not significant at h = 1 (it is, for range-based) and significant at h = 22 (it is not). I made the predictions before running; they came from the literature and the baselines notebook, not from the researcher.
**Confirmatory or exploratory?** Exploratory. The 24 models and the horizons are in the task brief but not in a frozen plan; I added `horizons: [1, 5, 22]` to `config.yaml` as part of this work.
**Next step:** (a) check with NSE documentation when the pre-open session started and how the index open was defined before then; (b) re-fit on a rolling window to see whether the VIX gain at h = 22 and the stale rescaling constant matter; (c) multiple-testing adjustment before any claim goes in the paper; (d) read Patton (2011) and Parkinson / Garman-Klass / Rogers-Satchell for the efficiency figures.

## [DECISION] Each HAR model forecasts its own measure; cross-measure ranking uses a rescaled common target — 2026-12-09
**Context:** The brief defines each HAR target with the same variance measure as its predictors, but also asks to compare models "on the same target". r² includes the overnight move and the range estimators do not, so their levels differ.
**Options considered:** (a) own target only; (b) a single common target for all 24 models, with different predictors; (c) own target for the baseline-versus-VIX comparison plus a common target for ranking, with forecasts rescaled by a constant fitted on training data.
**Chosen + why:** (c). It follows the supplied equations and keeps the baseline-versus-VIX test clean (same measure, same target). The cost is that ranking across measures relies on a constant that went stale (the range-to-r² ratio was 0.73 in training and 0.60 in test).
**What would make me revisit it:** If the paper needs one headline ranking, re-estimate with a common target and the other measures only as predictors (option b), and compare.

## [DECISION] Floor for negative or very low variance forecasts — 2026-12-09
**Context:** Ordinary least squares can return a negative variance. QLIKE needs a positive forecast. A first floor of 1e-8 made HAR-CC-VIX at h = 1 score a QLIKE of +88.6 because of two negative forecasts.
**Options considered:** Tiny fixed floor; training percentile; the smallest in-sample fitted value of the model (training only).
**Chosen + why:** The smallest in-sample fitted value of that model if positive, otherwise the 1st percentile of training targets. Scale-aware, uses no test data. 330 of 46,960 forecasts (0.7%) fall below it, mostly the VIX models extrapolating below the training VIX range (test VIX minimum 9.2, training minimum 10.4). Only HAR-CC-VIX at h = 1 is materially affected; all other models differ by less than 0.0005 in QLIKE between the two rules.
**What would make me revisit it:** A rolling window (would change the training range), or modelling log variance, which cannot go negative.

## [DECISION] 5 Oct 2012 is blanked for the range estimators in the HAR regressions — 2026-12-09
**Context:** The data decision of 2026-12-07 was to keep and flag the day. With it in, the range estimators are 100 to 500 times their normal size and one observation dominates the HAR fits (in-sample R² 0.004 for HAR-P at h = 1, against 0.17 without it).
**Options considered:** Keep the day; blank the range estimates (not r², whose close is fine) for that day; winsorise.
**Chosen + why:** Blank the three range estimates for that day in the HAR work only. The raw and processed data are unchanged and the flag stays. Results with the day kept are saved as `06_*_with_5oct2012.csv`. This is consistent with the earlier "keep and flag so results can be tested with and without it".
**What would make me revisit it:** If another erroneous day is found in the test period, apply the same rule and record it.

## [DECISION] Newey-West lag for overlapping targets — 2026-12-09
**Context:** The h-day targets overlap, so HAR residuals are autocorrelated up to lag h - 1 by construction.
**Options considered:** h - 1; the Newey-West (1994) rule alone; their sum; twice that.
**Chosen + why:** (h - 1) + floor(4 (T/100)^(2/9)) = 7, 11, 28 lags for h = 1, 5, 22. It covers the overlap plus the remaining autocorrelation. The VIX coefficient's significance is unchanged under h - 1 and under twice the chosen lag (t from 3.0 to 8.5).
**What would make me revisit it:** A different sample size, or if the paper needs a data-driven bandwidth.

## [EXP-06] Research questions A to D: HAR / HAR-VIX against GARCH, EWMA and HV-20 — 2026-12-09
**Questions (from the project plan table):** A Do range-HAR and VIX-based models beat GARCH(1,1), EWMA and HV-20 out of sample? B Is VIX's value horizon-dependent? C Does VIX carry information beyond RV and GARCH? D Do rankings survive regime changes?
**Predictions (written by the user before the results; copied verbatim from the pasted table):**
- A: "i think in long term the vix will have significant effect , in short term garch might have the upper hand"
- B: "i think vix is horizon dependent , and vix is significantly better than long term idk why" (read as: better at long horizons)
- C: "What b3 = 0 would mean, compared with b1 = 0 idk" (no prediction)
- D: "i think garch will not survive regime changes since it only looks at the yesterdays values , and the previous values seem to fade away easily , next har will be better, and then har with vix"
**Design:** Target = mean r² over the next h = 1, 5, 22 days (no intraday data). 12 models on identical test origins: GARCH (manual MLE, exact multi-step formula), EWMA 0.94, HV20, VIX-only (one training-fitted constant), 8 HAR / HAR-VIX. Scored by QLIKE and squared error; Diebold-Mariano (Newey-West) and Model Confidence Set (moving-block bootstrap, 90%). Encompassing regression RV = a + b1 GARCH + b2 HAR(CC) + b3 VIX² with HAC errors, in and out of sample. Regimes: calm / crash (Feb-Jun 2020) / aftermath (Jul-Dec 2020). Code `src/run_questions.py`, `src/mcs.py`; notebook `notebooks/07_research_questions.ipynb`; tables `results/tables/07_*.csv`.
**Result (A):** VIX-based models are the top four on QLIKE at every horizon. Against GARCH on QLIKE: significant at h = 1 (VIX-only, HAR-P-VIX, HAR-GK-VIX, HAR-RS-VIX), at h = 5 (7 models), none at h = 22 (EWMA is significantly worse). MCS at h = 5 keeps only VIX-only and the four HAR-VIX models; at h = 22 all 12 stay. Squared error is almost never significant. The Parkinson target gives the same ranking.
**Result (B):** The out-of-sample gain from adding VIX peaks at h = 5 (mean QLIKE change -0.030, -0.055, -0.029). In-sample t(VIX) rises with horizon (3.5, 4.0, 6.2). VIX-only beats GARCH at h = 1 (p = 0.008) and beats HAR-CC at h = 1 and 5 but not 22.
**Result (C):** b3 is significant everywhere (t 4.2, 4.1, 2.9 in sample; 3.1, 3.6, 4.7 out of sample). GARCH adds nothing in sample (p >= 0.34) and has a negative coefficient out of sample; GARCH and HAR forecasts are 0.94-0.97 correlated. Dropping VIX² costs 0.07-0.27 R² out of sample, dropping GARCH or HAR at most 0.03.
**Result (D):** On squared error HV20 (12th) and EWMA (10th-11th) suffer most in the crash, GARCH is 9th-10th. On the QLIKE MCS, GARCH is the only model removed in the crash at h = 1 (p = 0.058) and 5 (p = 0.014), but it is also removed in calm periods at h = 5. Range-HAR is 8-31% better than GARCH on squared error in the crash. After the crash the HAR models without VIX win. Realised variance was 1.95 times VIX-implied in the crash and 0.75 times in the aftermath.
**Prediction check:** A long-term VIX significant: partly (in-sample only). A short-term GARCH upper hand: not supported. B horizon-dependent: supported (peak at h = 5); better at long horizons: only in-sample. D GARCH does not survive: partly (see MCS); reason "forgets quickly": not supported (fitted half-life about 78 days); HAR then HAR-VIX: partly.
**Caveats:** r² is a noisy proxy; overlapping targets; single days (3-4 Jun 2024, 20 Sep 2019) dominate QLIKE averages; the crash has 100 origins (about 4.5 independent windows at h = 22), so crash tests at h = 22 are unreliable; reasons given are hypotheses.

## Surprise log
- 2026-12-09: GJR and EGARCH scored *worse* than GARCH in training against Parkinson. Cause: the single day 5 Oct 2012 (erroneous orders, Parkinson about 193% annualised). Without it GARCH changes by 0.08 QLIKE and the asymmetric models by 0.15 to 0.17, which reverses the ranking.
- 2026-12-09: t errors improve the likelihood a lot (AIC lower by about 35 to 43, ν about 10) but the variance forecasts barely change.
- 2026-12-09: In GJR the symmetric α is about zero (0.005 to 0.008, not significant): nearly all of the reaction to news comes from falls.
- 2026-12-09: The leftover ARCH effect in the test residuals is driven by a handful of days (the largest is 4 Jun 2024): drop the 10 largest and GARCH goes from p = 3e-9 to 0.68.
- 2026-12-09: My manual GARCH disagreed with `arch` by 49% on day one, yet the two were mathematically identical. Only the starting variance differed.
- 2026-12-09: After a shock all models adjust the day after, not before, and decay slowly: in June 2024 actual volatility fell back within days while every model stayed high for weeks.
- 2026-12-09: The gain from the asymmetric models is concentrated in 2019 to 2020; from 2021 onwards the models are almost indistinguishable.
- 2026-12-09: The overnight share of variance is about 1% from 2001 to 17 Oct 2010 and 21% from 18 Oct 2010, so the "open" in the old data probably does not contain overnight news. This changes what Garman-Klass and Rogers-Satchell mean before 2010.
- 2026-12-09: The overnight share keeps rising (31% in 2011 to 2018, 40% in 2019 to 2026, 54% in 2026), so the range estimators fall further below r² over time (0.73 to 0.60 for Parkinson).
- 2026-12-09: One day (5 Oct 2012) reduced the range-based HAR in-sample R² from about 0.17 to 0.004, and it is the largest day for Garman-Klass and Rogers-Satchell, which r² barely notices (r² was 0.00005 that day).
- 2026-12-09: Adding VIX makes the monthly HAR coefficient almost vanish (HAR-GK at h = 22: 0.32 to 0.03, t = 0.3): VIX takes over the role of the monthly average.
- 2026-12-09: The VIX coefficient is significant in sample at h = 1 as well (t from 3.0 to 4.5), but out of sample the QLIKE gain is not significant at h = 22, the horizon where I expected the most.
- 2026-12-09: Parkinson, not Garman-Klass or Rogers-Satchell, is the range estimator closest to r², and Rogers-Satchell correlates least with r² (0.29).
- 2026-12-09: In the test period India VIX fell to 9.2, below its training minimum of 10.4, so the VIX regressions extrapolate; this is where almost all floored forecasts come from.
- 2026-12-09: VIX-only (one constant times the implied variance, no regression) beats GARCH on QLIKE at h = 1 and 5 and is in the Model Confidence Set at h = 5 where GARCH is not.
- 2026-12-09: The in-sample VIX coefficient is most significant at h = 22 (mean t 6.2) but the out-of-sample gain is largest at h = 5 and not significant at h = 22.
- 2026-12-09: Realised variance relative to VIX-implied was 1.10 in calm periods, 1.95 in the Feb-Jun 2020 crash and 0.75 in Jul-Dec 2020, at every horizon; the VIX-to-realised relation is not stable across regimes.
- 2026-12-09: In the Feb-Jun 2020 crash GARCH is the only model the QLIKE Model Confidence Set removes at h = 1 and 5, but HV20 is worst on squared error; the two losses name different "worst" models.
- 2026-12-09: One-year rolling relative QLIKE is dominated by single days: a step of 0.2 to 0.3 appears for exactly 252 origins after 3-4 June 2024.
- 2026-12-09: Under monthly expanding-window re-estimation, HAR-VIX in levels breaks at short horizons once the 2020 crash is in the training window: negative constant, negative forecast variance at low VIX, floor used on 28% of h = 1 origins. The fixed 2010-2018 fit in EXP-05 never saw this.
- 2026-12-09: Under the engine's monthly re-estimation, the QLIKE ranking is not the EXP-06 ranking: the level HAR-VIX models fall to last at h = 1 and 5, while GJR-t (not in EXP-06) is in every Model Confidence Set and first at h = 22.
- 2026-12-09: At h = 22 only VIX-based forecasts pass the Mincer-Zarnowitz calibration test (slopes 0.91 and 0.94); GARCH, GJR-t, EWMA and HV20 have slopes of 0.3 to 0.5. Yet the QLIKE ranking at h = 22 cannot separate any model.
