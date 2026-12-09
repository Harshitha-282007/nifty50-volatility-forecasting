"""Comparison of the four daily variance estimators, on Nifty data and on simulated data."""
import numpy as np
import pandas as pd

from .estimators import overnight_squared, valid_ohlc, variance_table
from .simulation import estimator_comparison, shifted_ohlc, simulate_ohlc

NAMES = ["CC", "P", "GK", "RS"]
RANGE = ["P", "GK", "RS"]

# Efficiency against close-to-close for a driftless continuous path, as I remember the
# literature (Parkinson 1980; Garman and Klass 1980; Rogers and Satchell 1991).
# Not checked against the papers; sources round differently.
LITERATURE_EFFICIENCY = {"P": "about 5 (4.9 to 5.2)", "GK": "about 7.4", "RS": "about 6 to 8 depending on source"}


def ann(var):
    """Daily variance to annualised volatility in %."""
    return 100 * np.sqrt(252 * var)


def valid_days(df: pd.DataFrame) -> pd.DataFrame:
    """The four variances on days where all four exist (so every comparison uses the same days)."""
    return variance_table(df).dropna()


def descriptive_stats(v: pd.DataFrame) -> pd.DataFrame:
    """Level and shape of each estimator. Mean_vol is annualised volatility of the average variance."""
    out = pd.DataFrame({
        "mean": v.mean(), "median": v.median(), "std": v.std(), "skew": v.skew(), "kurtosis": v.kurt() + 3,
        "min": v.min(), "p01": v.quantile(0.01), "p99": v.quantile(0.99), "max": v.max(),
        "zero_days": (v == 0).sum(), "days": v.count()})
    out["mean_vol_pct"] = ann(out["mean"])
    out["mean_over_CC"] = out["mean"] / out.loc["CC", "mean"]
    out["median_over_CC"] = out["median"] / out.loc["CC", "median"]
    return out


def correlations(v: pd.DataFrame) -> pd.DataFrame:
    """Pearson (upper) and Spearman rank (lower) correlations in one matrix."""
    pearson, spearman = v.corr(), v.corr(method="spearman")
    out = pearson.where(np.triu(np.ones(pearson.shape, bool)), spearman)
    return out


def ratio_by_year(v: pd.DataFrame) -> pd.DataFrame:
    """Mean of each range estimator divided by the mean of r2, year by year (a long-window bias measure)."""
    g = v.groupby(v.index.year).mean()
    return g[RANGE].div(g["CC"], axis=0).rename_axis("year")


def overnight_decomposition(df: pd.DataFrame, v: pd.DataFrame) -> pd.DataFrame:
    """r2 split into overnight (close to open), session (open to close) and a cross term, by year.

    ln(C_t / C_{t-1}) = ln(O_t / C_{t-1}) + ln(C_t / O_t), so r2 = overnight^2 + session^2 + 2 * overnight * session.
    """
    days = v.index
    ov = overnight_squared(df).loc[days]
    session = np.log(df.close / df.open).loc[days] ** 2
    parts = pd.DataFrame({"CC": v["CC"], "overnight": ov, "session": session}).dropna()
    parts["cross"] = parts.CC - parts.overnight - parts.session
    g = parts.groupby(parts.index.year).mean()
    total = parts.mean().to_frame("all years").T
    table = pd.concat([g, total])
    table["overnight_share"] = table.overnight / table.CC
    table["session_share"] = table.session / table.CC
    table["cross_share"] = table.cross / table.CC
    return table.rename_axis("year")


def session_benchmark(df: pd.DataFrame, v: pd.DataFrame) -> pd.DataFrame:
    """Range estimators measure the trading session, so compare them with session^2 as well as with r2."""
    session = np.log(df.close / df.open).loc[v.index] ** 2
    return pd.DataFrame({"mean_over_CC": v[RANGE].mean() / v.CC.mean(),
                         "mean_over_session_sq": v[RANGE].mean() / session.mean()}).T


def period_summary(df: pd.DataFrame, v: pd.DataFrame, periods: dict) -> pd.DataFrame:
    """Overnight share and the range estimators' ratio to r2 and to session^2, for named periods."""
    session = np.log(df.close / df.open).loc[v.index] ** 2
    overnight = overnight_squared(df).loc[v.index]
    rows = {}
    for name, (start, end) in periods.items():
        x, s, o = v.loc[start:end], session.loc[start:end], overnight.loc[start:end]
        rows[name] = {"days": len(x), "overnight_share": o.mean() / x.CC.mean(),
                      **{f"{k}/CC": x[k].mean() / x.CC.mean() for k in RANGE},
                      **{f"{k}/session": x[k].mean() / s.mean() for k in RANGE},
                      "share_days_open_equals_prev_close": float((o == 0).mean())}
    return pd.DataFrame(rows).T.rename_axis("period")


def by_regime(v: pd.DataFrame) -> pd.DataFrame:
    """Behaviour in low, medium and high volatility, defined by the previous 22 days of r2.

    The regime of day t uses returns up to t-1 only. Terciles are over the whole sample (descriptive).
    """
    trailing = v.CC.rolling(22).mean().shift(1)
    low, high = trailing.quantile([1 / 3, 2 / 3])
    regime = pd.Series(np.select([trailing <= low, trailing <= high], ["low", "medium"], "high"), index=v.index)
    regime = regime.where(trailing.notna())
    rows = {}
    for name in ["low", "medium", "high"]:
        x = v[regime == name]
        rows[name] = {**{f"mean_{k}": x[k].mean() for k in NAMES},
                      **{f"{k}/CC": x[k].mean() / x.CC.mean() for k in RANGE},
                      **{f"corr_{k}_CC": x[k].corr(x.CC) for k in RANGE}, "days": len(x)}
    return pd.DataFrame(rows).T.rename_axis("regime")


def extremes(v: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    """Largest days for each estimator, as a multiple of that estimator's median, and tiny days."""
    rows = []
    for k in NAMES:
        s = v[k]
        for rank, (date, value) in enumerate(s.nlargest(top).items(), 1):
            rows.append({"estimator": k, "rank": rank, "date": date.date(), "variance": value,
                         "ann_vol_pct": ann(value), "x_median": value / s.median()})
    return pd.DataFrame(rows)


def tiny_days(v: pd.DataFrame) -> pd.Series:
    """Share of days below 1% of the estimator's median: the 'too small' estimates."""
    return (v < 0.01 * v.median()).mean().rename("share_below_1pct_of_median")


# --- simulation --------------------------------------------------------------------------------

def simulation_study(n_days: int = 100_000, n_steps: int = 1000, sigma2: float = 1e-4, seed: int = 2024) -> dict:
    """Bias, variance, MSE and efficiency, with and without the discretisation correction."""
    bars = simulate_ohlc(n_days, n_steps, sigma2, seed)
    return {"raw": estimator_comparison(bars, sigma2),
            "corrected": estimator_comparison(shifted_ohlc(bars, sigma2, n_steps), sigma2)}


def discretisation_sweep(steps=(25, 50, 100, 250, 500, 1000, 2500), n_days: int = 20_000,
                         sigma2: float = 1e-4, seed: int = 7) -> pd.DataFrame:
    """Relative bias (%) of each range estimator as the intraday sampling gets finer."""
    rows = {}
    for n in steps:
        bars = simulate_ohlc(n_days, n, sigma2, seed)
        raw = estimator_comparison(bars, sigma2)["relative_bias_%"]
        fixed = estimator_comparison(shifted_ohlc(bars, sigma2, n), sigma2)["relative_bias_%"]
        rows[n] = {**{f"{k} raw": raw[k] for k in RANGE}, **{f"{k} corrected": fixed[k] for k in RANGE}}
    return pd.DataFrame(rows).T.rename_axis("steps_per_day")
