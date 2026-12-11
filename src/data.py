"""Load the cleaned daily data and build the series used by the models."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def load_oos() -> tuple[str, str]:
    """(first, last) out-of-sample forecast origin, fixed in config.yaml."""
    oos = load_config()["oos"]
    return str(oos["start"]), str(oos["end"])


def load_periods() -> tuple[str, str, str]:
    """(train_start, train_end, test_start) from config.yaml."""
    s = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["sample"]
    return str(s["train_start"]), str(s["train_end"]), str(s["test_start"])


def load_horizons() -> tuple[int, ...]:
    """Forecast horizons (trading days) from config.yaml."""
    horizons = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["horizons"]
    return tuple(int(h) for h in horizons)


def load_series() -> pd.DataFrame:
    """Daily series, indexed by date.

    r          log return of the close
    r2         squared return
    parkinson  high-low variance, rescaled to the level of r2 on TRAINING data only
    vix_prev   India VIX close on the previous trading day (known before the day starts)
    """
    train_start, train_end, _ = load_periods()
    df = pd.read_csv(ROOT / "data" / "processed" / "merged_daily.csv", index_col="date", parse_dates=True)

    r = np.log(df.close).diff().dropna()
    r2 = r**2
    pk_raw = (np.log(df.high / df.low) ** 2 / (4 * np.log(2))).reindex(r.index)
    scale = r2[train_start:train_end].mean() / pk_raw[train_start:train_end].mean()

    return pd.DataFrame({"r": r, "r2": r2, "parkinson": scale * pk_raw,
                         "vix_prev": df.vix_close.shift(1).reindex(r.index)})


def load_engine_data(start: str | None = None) -> pd.DataFrame:
    """Daily inputs for the walk-forward engine, all dated at the day they are known (the close).

    r, r2       log return and its square
    parkinson   high-low variance, rescaled with TRAINING data only (see load_series)
    vix_close   India VIX close of the SAME day (information set at t is the close of day t);
                a missing close (Saturday special sessions) carries the previous close forward
                for one day, which uses nothing from the future.
    """
    train_start, _, _ = load_periods()
    s = load_series()
    df = pd.read_csv(ROOT / "data" / "processed" / "merged_daily.csv", index_col="date", parse_dates=True)
    out = s[["r", "r2", "parkinson"]].copy()
    out["vix_close"] = df.vix_close.ffill(limit=1).reindex(out.index)
    return out.loc[start or train_start:]


def load_engine_range_data(start: str | None = None) -> pd.DataFrame:
    """Exploratory walk-forward inputs adding P, GK, RS (5 Oct 2012 blanked as in range_har)."""
    from .estimators import garman_klass, parkinson, rogers_satchell

    train_start, _, _ = load_periods()
    base = load_engine_data(start)
    df = pd.read_csv(ROOT / "data" / "processed" / "merged_daily.csv", index_col="date", parse_dates=True)
    for col, fn in [("P", parkinson), ("GK", garman_klass), ("RS", rogers_satchell)]:
        s = fn(df).reindex(base.index)
        s.loc["2012-10-05"] = np.nan
        base[col] = s
    return base.loc[start or train_start:]
