"""Daily variance estimators from OHLC prices.

All four return variance (not volatility), as decimals, indexed like the input.
A bar that is missing or inconsistent gives NaN, never zero.

    r2   squared close-to-close log return           (r_t)^2          (needs the previous close)
    P    Parkinson (1980)                            ln(H/L)^2 / (4 ln 2)
    GK   Garman-Klass (1980)                         0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2
    RS   Rogers-Satchell (1991)                      ln(H/O) ln(H/C) + ln(L/O) ln(L/C)

The three range estimators use only the trading session (open to close), so they
exclude the overnight move that r2 contains.
"""
import numpy as np
import pandas as pd

LN2 = np.log(2.0)
COLUMNS = ["open", "high", "low", "close"]


def valid_ohlc(df: pd.DataFrame) -> pd.Series:
    """True where a bar is complete and consistent.

    Invalid: any missing price, any price <= 0, H < L, H < max(O, C) or L > min(O, C).
    """
    o, h, l, c = (df[k].astype(float) for k in COLUMNS)
    complete = o.notna() & h.notna() & l.notna() & c.notna()
    positive = (o > 0) & (h > 0) & (l > 0) & (c > 0)  # False for NaN
    consistent = (h >= l) & (h >= np.maximum(o, c)) & (l <= np.minimum(o, c))
    return complete & positive & consistent


def _masked(df, formula):
    ok = valid_ohlc(df)
    o, h, l, c = (df[k].astype(float).where(ok) for k in COLUMNS)
    return formula(o, h, l, c).rename(None)


def log_returns(close: pd.Series) -> pd.Series:
    """Close-to-close log return; NaN for the first day and for non-positive prices."""
    close = close.astype(float).where(lambda s: s > 0)
    return np.log(close).diff()


def squared_return(df: pd.DataFrame) -> pd.Series:
    return log_returns(df["close"]) ** 2


def parkinson(df: pd.DataFrame) -> pd.Series:
    return _masked(df, lambda o, h, l, c: np.log(h / l) ** 2 / (4 * LN2))


def garman_klass(df: pd.DataFrame) -> pd.Series:
    return _masked(df, lambda o, h, l, c: 0.5 * np.log(h / l) ** 2 - (2 * LN2 - 1) * np.log(c / o) ** 2)


def rogers_satchell(df: pd.DataFrame) -> pd.Series:
    return _masked(df, lambda o, h, l, c: np.log(h / o) * np.log(h / c) + np.log(l / o) * np.log(l / c))


ESTIMATORS = {"CC": squared_return, "P": parkinson, "GK": garman_klass, "RS": rogers_satchell}


def variance_table(df: pd.DataFrame) -> pd.DataFrame:
    """The four daily variance series side by side (columns CC, P, GK, RS)."""
    return pd.DataFrame({name: f(df) for name, f in ESTIMATORS.items()}, index=df.index)


def overnight_squared(df: pd.DataFrame) -> pd.Series:
    """Squared close-to-open log return: the part of r2 that happens while the market is closed."""
    open_, prev_close = df["open"].astype(float).where(lambda s: s > 0), df["close"].astype(float).shift(1)
    return np.log(open_ / prev_close.where(prev_close > 0)) ** 2
