"""Range-based variance estimators, HAR and HAR-VIX: all tables and figures.

Writes results/tables/06_*.csv and results/figures/06_*.png.

Usage:
    python -m src.run_range_har
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import plots_har, range_study as rs
from .data import ROOT, load_horizons, load_periods
from .models.har import har_target
from .run_har import run as run_har, save as save_har

FLASH_DAY = pd.Timestamp("2012-10-05")


def estimator_study() -> dict:
    df = pd.read_csv(ROOT / "data" / "processed" / "merged_daily.csv", index_col="date", parse_dates=True)
    v = rs.valid_days(df)
    v_ex = v.drop(FLASH_DAY)
    decomposition = rs.overnight_decomposition(df, v)
    sim = rs.simulation_study()
    sweep = rs.discretisation_sweep()
    tables = {
        "est_descriptive": rs.descriptive_stats(v),
        "est_descriptive_ex_5oct2012": rs.descriptive_stats(v_ex),
        "est_correlations": rs.correlations(v),
        "est_ratio_by_year": rs.ratio_by_year(v),
        "est_overnight_by_year": decomposition,
        "est_session_benchmark": rs.session_benchmark(df, v),
        "est_period_summary": rs.period_summary(df, v, {
            "1995-2000": ("1995", "2000"), "2001-2009": ("2001", "2009"), "2010 (to 17 Oct)": ("2010-01-01", "2010-10-17"),
            "2010 (from 18 Oct)": ("2010-10-18", "2010-12-31"), "2011-2018 (train)": ("2011", "2018"),
            "2019-2026 (test)": ("2019", "2026"), "all": ("1995", "2026")}),
        "est_by_regime": rs.by_regime(v_ex),
        "est_extremes": rs.extremes(v),
        "est_tiny_days": rs.tiny_days(v).to_frame(),
        "sim_raw": sim["raw"],
        "sim_corrected": sim["corrected"],
        "sim_sweep": sweep,
    }
    figures = {
        "fig1_ratio_and_overnight": plots_har.ratio_and_overnight(v_ex, decomposition),
        "fig2_distributions": plots_har.distributions(v_ex),
        "fig3_simulation": plots_har.simulation(sweep, sim["corrected"]),
    }
    return {"tables": tables, "figures": figures, "variances": v, "df": df}


def run() -> dict:
    est = estimator_study()
    har = run_har(exclude_flash=True)
    har_with = run_har(exclude_flash=False)
    train_start, _, test_start = load_periods()

    tables = {**est["tables"], **har["tables"]}
    sens = {f"{k}_with_5oct2012": har_with["tables"][k]
            for k in ["har_models", "har_vix_vs_baseline", "har_scores_own_target"]}
    sens["har_coefficients_with_5oct2012"] = har_with["tables"]["har_coefficients"]
    tables.update(sens)

    gk_target = har_target(har["variances"]["GK"], 22)
    figures = {
        **est["figures"],
        "fig4_vix_coefficient": plots_har.vix_coefficient(har["tables"]["har_coefficients"], load_horizons()),
        "fig5_vix_improvement": plots_har.vix_improvement(har["tables"]["har_vix_vs_baseline"], load_horizons()),
        "fig6_h22_forecasts": plots_har.forecast_path(har["forecasts"], gk_target, "GK", 22, test_start,
                                                      ("2020-01", "2020-12")),
    }
    return {"tables": tables, "figures": figures, "har": har, "har_with_5oct2012": har_with, "est": est}


def save(results: dict) -> None:
    for name, table in results["tables"].items():
        keep_index = name.startswith(("est_correlations", "est_ratio", "est_overnight", "est_session", "est_by",
                                      "est_descriptive", "est_period", "sim_"))
        table.to_csv(ROOT / "results" / "tables" / f"06_{name}.csv", index=keep_index)
    for name, fig in results["figures"].items():
        fig.savefig(ROOT / "results" / "figures" / f"06_{name}.png", dpi=150)
    for h, f in results["har"]["forecasts"].items():
        f.to_csv(ROOT / "data" / "processed" / f"har_forecasts_h{h}.csv")


def main() -> None:
    results = run()
    save(results)
    print("saved", len(results["tables"]), "tables and", len(results["figures"]), "figures")
    plt.close("all")


if __name__ == "__main__":
    main()
