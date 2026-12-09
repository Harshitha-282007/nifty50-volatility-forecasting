"""Fit GARCH(1,1) on the training period, analyse it and compare it with the baselines.

Writes results/tables/04_*.csv and results/figures/04_*.png.

Usage:
    python -m src.run_garch
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import plots
from .data import ROOT, load_periods, load_series
from .diagnostics import diagnostics_table
from .evaluation import ACTUALS, dm_stat, regime_table, score_table, vix_regimes
from .models.baselines import ewma, hist_var
from .models.garch import fit_garch

BASELINES = ["hist20", "ewma_0.94"]


def run() -> dict:
    """Run the whole analysis and return its tables, figures and series."""
    train_start, train_end, test_start = load_periods()
    data = load_series()
    train = data.loc[train_start:train_end].index
    test = data.loc[test_start:].index

    # Fit on training data only, then hold the parameters fixed
    fit = fit_garch(data.r.loc[train])
    sigma2 = fit.filter(data.r.loc[train_start:])
    z = data.r.loc[train_start:] / np.sqrt(sigma2)

    forecasts = pd.DataFrame({"hist20": hist_var(data.r2), "ewma_0.94": ewma(data.r2, 0.94),
                              "garch": sigma2}).loc[train_start:]

    params = pd.Series({"omega": fit.omega, "alpha": fit.alpha, "beta": fit.beta,
                        "alpha+beta": fit.persistence, "half_life_days": fit.half_life,
                        "long_run_vol_pct": plots.ann(fit.long_run_variance),
                        "log_likelihood": fit.loglik, "converged": fit.converged,
                        "iterations": fit.iterations}, name="value")

    dm = pd.DataFrame({name: {f"garch vs {m}": dm_stat(forecasts.garch.loc[test], forecasts[m].loc[test],
                                                       data[col].loc[test])
                              for m in BASELINES}
                       for name, col in ACTUALS.items()})

    tables = {
        "params": params.to_frame(),
        "starting_values": fit.starts,
        "diagnostics": diagnostics_table(data.r, z, train, test),
        "train_scores": score_table(forecasts, data, train),
        "test_scores": score_table(forecasts, data, test),
        "dm_test": dm,
        "regime_scores": regime_table(forecasts, data, vix_regimes(data, train_start, train_end), test_start),
    }
    figures = {
        "fig1_conditional_vol": plots.conditional_volatility(sigma2, test_start),
        "fig2_residuals_train": plots.residual_panel(z.loc[train], "Training period"),
        "fig3_residuals_test": plots.residual_panel(z.loc[test], "Test period"),
        "fig4_forecasts": plots.forecast_comparison(forecasts, data.parkinson, test_start),
    }
    return {"fit": fit, "data": data, "forecasts": forecasts, "sigma2": sigma2, "z": z,
            "tables": tables, "figures": figures}


def save(results: dict) -> None:
    for name, table in results["tables"].items():
        table.to_csv(ROOT / "results" / "tables" / f"04_{name}.csv", index=name != "starting_values")
    for name, fig in results["figures"].items():
        fig.savefig(ROOT / "results" / "figures" / f"04_{name}.png", dpi=150)
    results["forecasts"].to_csv(ROOT / "data" / "processed" / "garch_forecasts.csv")


def main() -> None:
    results = run()
    save(results)
    for name, table in results["tables"].items():
        print(f"\n=== {name} ===")
        print(table.to_string(float_format=lambda v: f"{v:.6g}"))
    plt.close("all")


if __name__ == "__main__":
    main()
