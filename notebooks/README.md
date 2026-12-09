# Notebooks (exploration only)

Notebooks are for exploration. Any result that goes in the paper must be produced by a script in `src/` and written to `results/`.

Planned:
- 01_data_audit (done: cleans data/raw into data/processed)
- 02_stylised_facts (done: experiment 1)
- 03_baseline_models (done: 20-day variance, EWMA)
- 04_garch (done: GARCH(1,1); code in src/, run with `python -m src.run_garch`)
- 05_garch_family (done: GARCH, GJR, EGARCH with arch; `python -m src.run_garch_family`)
- 06_range_har (done: range estimators, HAR and HAR-VIX; `python -m src.run_range_har`)
- 07_research_questions (done: questions A-D, models against GARCH/EWMA/HV-20, MCS, encompassing regression, regimes; `python -m src.run_questions`)
- 06_forecast_evaluation
- 07_risk
- 08_strategy
- 09_robustness
