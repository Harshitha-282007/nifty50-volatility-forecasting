"""Run the walk-forward engine with the frozen settings in config.yaml and save the forecast table.

    python -m src.run_engine [--window N]

Writes results/tables/08_forecast_table.csv (the one table every later analysis reads),
08_fit_log.csv (parameters at every monthly refit), 08_shift_diagnostic.csv and 08_scores.csv.
With --window N the rolling-window variant is written with the suffix _roll{N} (Week 7 robustness).
"""
import argparse
import time

import pandas as pd

from .data import ROOT, load_config, load_engine_data, load_horizons, load_oos
from .engine import forecast_columns, forecast_table, non_overlapping, shift_diagnostic
from .evaluation import loss_summary
from .models.engine_models import default_models

TABLES = ROOT / "results" / "tables"


def scores(table: pd.DataFrame, target: str = "target_r2") -> pd.DataFrame:
    rows = []
    for h, g in table.dropna(subset=[target]).groupby(level="h"):
        g = g.droplevel("h")
        for m in forecast_columns(g):
            rows.append({"h": h, "model": m, **loss_summary(g[m], g[target])})
    out = pd.DataFrame(rows)
    out["rank_QLIKE"] = out.groupby("h").QLIKE.rank().astype(int)
    return out


def main(window: int | None = None):
    cfg = load_config()
    start, end = load_oos()
    suffix = f"_roll{window}" if window else ""
    t0 = time.time()
    table, log = forecast_table(default_models(cfg["vix_day_count"], cfg["ewma_lambda"]), load_engine_data(),
                                load_horizons(), start, end, combination=cfg["combination"], window=window,
                                min_train=cfg["engine"]["min_train_obs"], causal_check=cfg["engine"]["causal_check"])
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / f"08_forecast_table{suffix}.csv")
    log.to_csv(TABLES / f"08_fit_log{suffix}.csv", index=False)
    shift_diagnostic(table).to_csv(TABLES / f"08_shift_diagnostic{suffix}.csv", index=False)
    sc = scores(table)
    sc.to_csv(TABLES / f"08_scores{suffix}.csv", index=False)
    no = scores(non_overlapping(table))
    no.to_csv(TABLES / f"08_scores_nonoverlap{suffix}.csv", index=False)
    print(f"{len(table)} rows, {log.refit_date.nunique()} refits, {time.time() - t0:.0f}s")
    return table, log, sc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=None)
    main(ap.parse_args().window)
