"""GARCH, GJR-GARCH and EGARCH (normal and t errors) with arch, and a check of the manual MLE.

Writes results/tables/05_*.csv and results/figures/05_*.png.

Usage:
    python -m src.run_garch_family
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox

from . import plots
from .data import ROOT, load_periods, load_series
from .evaluation import ACTUALS, dm_stat, qlike_loss, regime_table, score_table, vix_regimes
from .models.arch_models import backcast, fit_all
from .models.baselines import ewma, hist_var
from .models.garch import fit_garch, initial_variance, log_likelihood, variance_recursion

LAGS = [10, 20]


def compare_manual_with_arch(train_r: pd.Series, full_r: pd.Series, arch_fit) -> tuple:
    """Is the manual MLE the same as arch's GARCH-normal?

    The two differ in the first day's variance: manual uses the sample variance,
    arch a backcast. So the comparison is made both ways.
    """
    bc = backcast(train_r)
    manual = fit_garch(train_r)
    manual_bc = fit_garch(train_r, backcast=bc)
    p = arch_fit.params
    arch_params = (p["omega"] / 1e4, p["alpha[1]"], p["beta[1]"])

    estimates = pd.DataFrame({
        "manual (sample-variance start)": [*manual.params, manual.persistence, manual.loglik],
        "manual (arch's backcast start)": [*manual_bc.params, manual_bc.persistence, manual_bc.loglik],
        "arch": [*arch_params, arch_fit.persistence, arch_fit.loglik],
    }, index=["omega", "alpha", "beta", "alpha+beta", "log_likelihood"]).T

    # Same parameters in both codes: the recursion and likelihood should agree exactly
    sigma2_0 = initial_variance(arch_params, None, bc)
    ours = variance_recursion(arch_params, train_r.to_numpy(), sigma2_0)
    theirs = arch_fit.filter(train_r).to_numpy()

    gap = np.abs(np.sqrt(manual.filter(full_r) / arch_fit.filter(full_r)) - 1) * 100
    checks = pd.Series({
        "same params: largest relative difference in variance": np.max(np.abs(ours / theirs - 1)),
        "same params: difference in log-likelihood": log_likelihood(train_r, ours) - arch_fit.loglik,
        "default fits: volatility gap on first day (%)": gap.iloc[0],
        "default fits: largest volatility gap after one year (%)": gap.iloc[252:].max(),
    }, name="value").to_frame()
    return estimates, checks, manual


def parameter_table(fits: dict) -> pd.DataFrame:
    """Estimates with robust t-statistics. omega is in percent-return units."""
    rows = {}
    for name, f in fits.items():
        row = {}
        for key, value in f.params.items():
            row[key] = value
            row[f"t({key})"] = f.result.tvalues[key]
        row.update(persistence=f.persistence, loglik=f.loglik, AIC=f.result.aic, BIC=f.result.bic,
                   converged=f.converged)
        rows[name] = row
    columns = [c for k in ["omega", "alpha[1]", "gamma[1]", "beta[1]", "nu"] for c in (k, f"t({k})")]
    return pd.DataFrame(rows).T[columns + ["persistence", "loglik", "AIC", "BIC", "converged"]]


def ljung_box_table(z: dict, periods: dict) -> pd.DataFrame:
    """p-values of Ljung-Box on z and z squared. Small means structure remains."""
    rows = {}
    for period, days in periods.items():
        for name, series in z.items():
            x = series.loc[days]
            row = {}
            for label, y in [("z", x), ("z2", x**2)]:
                lb = acorr_ljungbox(y, lags=LAGS)
                row.update({f"p_{label}({k})": lb.lb_pvalue.loc[k] for k in LAGS})
            row.update(skew=x.skew(), kurtosis=x.kurtosis() + 3)
            rows[(period, name)] = row
    return pd.DataFrame(rows).T.rename_axis(["period", "model"])


def flash_crash_table(forecasts: pd.DataFrame, data: pd.DataFrame, train) -> pd.DataFrame:
    """Training QLIKE against Parkinson with and without the erroneous-order day."""
    loss = {m: qlike_loss(forecasts[m].loc[train], data.parkinson.loc[train]) for m in forecasts}
    return pd.DataFrame({"with 5 Oct 2012": {m: x.mean() for m, x in loss.items()},
                         "without": {m: x.drop(pd.Timestamp("2012-10-05")).mean() for m, x in loss.items()}})


def extreme_days_table(z: dict, test, n: int = 10) -> pd.DataFrame:
    """Does the leftover clustering in test come from a few days? A diagnostic only."""
    rows = {}
    for name, series in z.items():
        x2 = series.loc[test] ** 2
        rows[name] = {"all test days": acorr_ljungbox(x2, lags=[10]).lb_pvalue.iloc[0],
                      f"without {n} largest": acorr_ljungbox(x2.drop(x2.nlargest(n).index),
                                                             lags=[10]).lb_pvalue.iloc[0]}
    return pd.DataFrame(rows).T


def run() -> dict:
    train_start, train_end, test_start = load_periods()
    data = load_series()
    train = data.loc[train_start:train_end].index
    test = data.loc[test_start:].index
    train_r, full_r = data.r.loc[train], data.r.loc[train_start:]

    fits = fit_all(train_r)
    estimates, checks, manual = compare_manual_with_arch(train_r, full_r, fits["GARCH-normal"])

    sigma2 = {name: f.filter(full_r) for name, f in fits.items()}
    z = {name: full_r / np.sqrt(s2) for name, s2 in sigma2.items()}
    forecasts = pd.DataFrame({"hist20": hist_var(data.r2), "ewma_0.94": ewma(data.r2, 0.94),
                              "manual_GARCH": manual.filter(full_r), **sigma2}).loc[train_start:]

    dm = pd.DataFrame({
        (f"vs {bench}", actual): {name: dm_stat(forecasts[name].loc[test], forecasts[bench].loc[test],
                                                data[col].loc[test])
                                  for name in fits if name != bench}
        for bench in ["ewma_0.94", "GARCH-normal"] for actual, col in ACTUALS.items()})

    prev_var = train_r.var()
    tables = {
        "manual_vs_arch_params": estimates,
        "manual_vs_arch_checks": checks,
        "parameters": parameter_table(fits),
        "ljung_box": ljung_box_table(z, {"train": train, "test": test}),
        "train_scores": score_table(forecasts, data, train),
        "test_scores": score_table(forecasts, data, test),
        "dm_test": dm,
        "sensitivity_5oct2012": flash_crash_table(forecasts, data, train),
        "extreme_days": extreme_days_table(z, test),
        "regime_scores": regime_table(forecasts, data, vix_regimes(data, train_start, train_end), test_start),
    }
    figures = {
        "fig1_qq_train": plots.qq_grid(fits, {n: s.loc[train] for n, s in z.items()}, "Training period"),
        "fig2_qq_test": plots.qq_grid(fits, {n: s.loc[test] for n, s in z.items()}, "Test period"),
        "fig3_news_impact": plots.news_impact(fits, prev_var),
        "fig4_test_forecasts": plots.family_forecasts(forecasts, data.parkinson, test_start),
    }
    return {"fits": fits, "forecasts": forecasts, "z": z, "tables": tables, "figures": figures}


def save(results: dict) -> None:
    for name, table in results["tables"].items():
        table.to_csv(ROOT / "results" / "tables" / f"05_{name}.csv")
    for name, fig in results["figures"].items():
        fig.savefig(ROOT / "results" / "figures" / f"05_{name}.png", dpi=150)
    results["forecasts"].to_csv(ROOT / "data" / "processed" / "garch_family_forecasts.csv")


def main() -> None:
    results = run()
    save(results)
    for name, table in results["tables"].items():
        print(f"\n=== {name} ===")
        print(table.to_string(float_format=lambda v: f"{v:.6g}"))
    plt.close("all")


if __name__ == "__main__":
    main()
