"""Scoring of variance forecasts: QLIKE, RMSE, Diebold-Mariano and market regimes."""
import numpy as np
import pandas as pd

ACTUALS = {"vs r2": "r2", "vs Parkinson": "parkinson"}

# Calendar periods of the test sample, chosen by hand for description only
PERIODS = [("2019 pre-Covid", "2019-01-01", "2020-01-31"),
           ("Covid crash and aftermath", "2020-02-01", "2020-12-31"),
           ("2021 onwards", "2021-01-01", None)]


def qlike_loss(h, actual):
    """Daily QLIKE loss, log(h) + actual / h. Lower is better; it can be negative."""
    return np.log(h) + actual / h


def score(h: pd.Series, actual: pd.Series) -> dict:
    d = pd.concat([h, actual], axis=1, keys=["h", "x"]).dropna()
    return {"QLIKE": qlike_loss(d.h, d.x).mean(),
            "RMSE_var_x1e4": 1e4 * np.sqrt(((d.x - d.h) ** 2).mean()),
            "days": len(d)}


def score_table(forecasts: pd.DataFrame, data: pd.DataFrame, days) -> pd.DataFrame:
    """Scores of every model on the given days, against each measure of actual variance."""
    f = forecasts.loc[days]
    return pd.concat({name: pd.DataFrame({m: score(f[m], data.loc[f.index, col]) for m in f}).T
                      for name, col in ACTUALS.items()}, names=["actual", "model"])


def dm_stat(a: pd.Series, b: pd.Series, actual: pd.Series, lags: int = 10) -> float:
    """Diebold-Mariano statistic on QLIKE (Newey-West). Negative favours forecast a."""
    d = (qlike_loss(a, actual) - qlike_loss(b, actual)).dropna().to_numpy()
    n, e = len(d), d - d.mean()
    s = e @ e / n + sum(2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    return d.mean() / np.sqrt(s / n)


def vix_regimes(data: pd.DataFrame, train_start: str, train_end: str) -> pd.Series:
    """Low / medium / high regime from the PREVIOUS day's VIX.

    Cut-offs are the terciles of training-period VIX, so a day's label uses
    nothing from that day or later.
    """
    low, high = data.vix_prev[train_start:train_end].quantile([1 / 3, 2 / 3])
    regime = pd.Series(np.select([data.vix_prev <= low, data.vix_prev <= high],
                                 [f"low VIX (<= {low:.1f})", "medium VIX"], f"high VIX (> {high:.1f})"),
                       index=data.index)
    return regime.where(data.vix_prev.notna())


def regime_table(forecasts: pd.DataFrame, data: pd.DataFrame, regime: pd.Series, test_start: str) -> pd.DataFrame:
    """Test-period scores within each VIX regime and each calendar period."""
    test = forecasts.loc[test_start:]
    groups = {f"VIX: {name}": days.index for name, days in regime.loc[test.index].dropna().groupby(
        regime.loc[test.index].dropna())}
    groups.update({f"period: {name}": test.loc[start:end].index for name, start, end in PERIODS})
    return pd.concat({g: score_table(forecasts, data, days) for g, days in groups.items()},
                     names=["regime", "actual", "model"])


# --- losses for horizon-h forecasts (forecast and target are both variances) -----------------

def losses(h: pd.Series, x: pd.Series) -> pd.DataFrame:
    """Daily squared error, absolute error and QLIKE of forecast h against target x."""
    d = pd.concat([h, x], axis=1, keys=["h", "x"]).dropna()
    return pd.DataFrame({"sq": (d.x - d.h) ** 2, "abs": (d.x - d.h).abs(), "qlike": qlike_loss(d.h, d.x)})


def loss_summary(h: pd.Series, x: pd.Series) -> dict:
    """RMSE and MAE (x1e4, i.e. in units of 0.0001 of variance) and QLIKE."""
    loss = losses(h, x)
    return {"RMSE_x1e4": 1e4 * np.sqrt(loss.sq.mean()), "MAE_x1e4": 1e4 * loss["abs"].mean(),
            "QLIKE": loss.qlike.mean(), "n": len(loss)}


def dm_from_losses(loss_a: pd.Series, loss_b: pd.Series, lags: int) -> float:
    """Diebold-Mariano statistic from two loss series. Negative favours a.

    `lags` is the Newey-West lag: for h-day-ahead forecasts the forecast errors overlap,
    so it must be at least h - 1.
    """
    d = (loss_a - loss_b).dropna().to_numpy()
    n, e = len(d), d - d.mean()
    s = e @ e / n + sum(2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    return d.mean() / np.sqrt(s / n)
