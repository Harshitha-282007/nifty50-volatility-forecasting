"""Walk-forward engine: every out-of-sample forecast, with no look-ahead, in one table.

How it works
------------
* The out-of-sample origins (config.yaml, oos.start ... oos.end) are split into calendar months.
* At the first trading day of a month every model is re-estimated on data up to the PREVIOUS close
  (expanding window from the training start, or the last `window` days).
* Within the month the parameters stay fixed; forecasts update daily as new data arrives.
* Forecasts and targets are built in separate functions and joined on (origin, h) afterwards.

Forecast table: one row per (origin, h); columns are the model forecasts (mean daily variance over
t+1 ... t+h, made at the close of origin t), then the proxy targets (mean r2 and mean Parkinson
variance over the same days). Every later analysis reads only this table.

Model interface (see src/models/engine_models.py)
    fit(data, horizons)   data = everything up to the re-estimation date
    forecast(data, h)     Series indexed like data; the value on day t uses rows up to t only

The engine hands a model only the data it is allowed to see: fit gets rows up to the previous close,
forecast gets rows up to the end of the month being forecast. As a guard, for the first origin of each
month the forecast is recomputed from data cut at that origin; a model that peeks at later rows gives
a different number and raises LeakageError.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import qlike_loss
from .models.har import har_target


class LeakageError(RuntimeError):
    """A model's forecast changed when data after the forecast origin was removed."""


def month_blocks(index: pd.DatetimeIndex, start, end) -> list[pd.DatetimeIndex]:
    """Trading days in [start, end] grouped by calendar month, in order."""
    idx = index[(index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))]
    return [g.index for _, g in idx.to_series().groupby([idx.year, idx.month])]


def build_targets(data: pd.DataFrame, horizons) -> pd.DataFrame:
    """Proxy targets by (origin, h): mean r2 and mean Parkinson variance over the NEXT h days.

    Built from `data` only, separately from any forecast. NaN where the h-day window is incomplete.
    """
    parts = []
    for h in horizons:
        t = pd.DataFrame({"target_r2": har_target(data.r2, h), "target_pk": har_target(data.parkinson, h)})
        t["h"] = h
        parts.append(t.set_index("h", append=True))
    out = pd.concat(parts)
    out.index.names = ["origin", "h"]
    return out


def walk_forward(models, data: pd.DataFrame, horizons, oos_start, oos_end, window: int | None = None,
                 min_train: int = 1000, causal_check: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-estimate monthly, forecast daily. Returns (forecasts, fit_log).

    forecasts   index (origin, h), one column per model; no targets
    fit_log     one row per (re-estimation date, model): training window, parameters, and for models with a
                floor the number of that month's origins where the floor was used (floored_h*)
    window      None for an expanding window, or the number of trading days of the rolling window
    """
    horizons = tuple(horizons)
    pieces = {m.name: [] for m in models}
    log = []

    for block in month_blocks(data.index, oos_start, oos_end):
        first, last = block[0], block[-1]
        i_first, i_last = data.index.get_loc(first), data.index.get_loc(last)
        if i_first == 0:
            raise ValueError("no data before the first origin")
        fit_end = i_first - 1                                   # previous close
        fit_start = 0 if window is None else max(0, fit_end - window + 1)
        if fit_end - fit_start + 1 < min_train:
            raise ValueError(f"only {fit_end - fit_start + 1} training days before {first.date()}, need {min_train}")
        train = data.iloc[fit_start: fit_end + 1]
        visible = data.iloc[fit_start: i_last + 1]              # nothing after the last origin of the month
        probe = data.iloc[fit_start: i_first + 1]               # nothing after the first origin

        for m in models:
            m.fit(train, horizons)
            log.append({"refit_date": first, "model": m.name, "train_start": train.index[0],
                        "train_end": train.index[-1], "train_obs": len(train),
                        **(m.describe() if hasattr(m, "describe") else {})})
            for h in horizons:
                f = m.forecast(visible, h)
                got = f.loc[block]
                if got.isna().any():
                    raise ValueError(f"{m.name} h={h}: missing forecast on {got.index[got.isna()][0].date()}")
                if hasattr(m, "floored"):                      # how often the model's own forecast was floored
                    log[-1][f"floored_h{h}"] = int(m.floored(visible, h).loc[block].sum())
                if causal_check:
                    f0 = m.forecast(probe, h).loc[first]
                    if not np.isclose(f0, f.loc[first], rtol=1e-7, atol=0.0):
                        raise LeakageError(f"{m.name} h={h}: forecast for {first.date()} changes when later data is "
                                           f"removed ({f.loc[first]:.6g} vs {f0:.6g})")
                index = pd.MultiIndex.from_arrays([block, [h] * len(block)], names=["origin", "h"])
                pieces[m.name].append(pd.Series(got.to_numpy(), index=index))
    forecasts = pd.DataFrame({name: pd.concat(p) for name, p in pieces.items()}).sort_index()
    return forecasts, pd.DataFrame(log)


def add_combination(table: pd.DataFrame, members, name: str = "COMB") -> pd.DataFrame:
    """Equal-weighted average of the members' variance forecasts (members fixed in config.yaml)."""
    out = table.copy()
    out[name] = table[list(members)].mean(axis=1)
    return out


def forecast_table(models, data, horizons, oos_start, oos_end, combination=None, **kw):
    """Forecasts, then targets, joined on (origin, h). Returns (table, fit_log)."""
    forecasts, log = walk_forward(models, data, horizons, oos_start, oos_end, **kw)
    if combination:
        forecasts = add_combination(forecasts, combination["members"], combination.get("name", "COMB"))
    targets = build_targets(data, horizons)
    return forecasts.join(targets, how="left"), log


# ----------------------------------------------------------------------------- diagnostics

TARGET_COLS = ["target_r2", "target_pk"]


def forecast_columns(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if c not in TARGET_COLS]


def shift_diagnostic(table: pd.DataFrame, target: str = "target_r2", by: int = 1) -> pd.DataFrame:
    """Score every model against the true target and against the target shifted `by` days.

    The shifted target for origin t is the one belonging to origin t + by (so it is a day later).
    A model that leaked future information is sharply aligned with the true target and collapses
    when the target is shifted; an honest volatility forecast loses very little because volatility
    is persistent. Returns by (h, model): MSE and QLIKE both ways and the ratios.
    """
    rows = []
    for h, g in table.groupby(level="h"):
        g = g.droplevel("h")
        y, y_shift = g[target], g[target].shift(-by)
        ok = y.notna() & y_shift.notna()
        for m in forecast_columns(g):
            f = g.loc[ok, m]
            mse, mse_s = ((y[ok] - f) ** 2).mean(), ((y_shift[ok] - f) ** 2).mean()
            ql, ql_s = qlike_loss(f, y[ok]).mean(), qlike_loss(f, y_shift[ok]).mean()
            rows.append({"h": h, "model": m, "MSE": mse, "MSE_shifted": mse_s, "MSE_ratio": mse_s / mse,
                         "QLIKE": ql, "QLIKE_shifted": ql_s, "QLIKE_change": ql_s - ql})
    return pd.DataFrame(rows)


def non_overlapping(table: pd.DataFrame) -> pd.DataFrame:
    """Every h-th origin of each horizon, so the h-day targets do not overlap."""
    parts = []
    for h, g in table.groupby(level="h"):
        parts.append(g.iloc[::h])
    return pd.concat(parts)
