"""Brownian-motion simulation used to check the range estimators.

Each simulated "day" is a driftless Brownian motion for log price, sampled at
n_steps equal intraday steps, with true variance sigma2 per day:

    step ~ N(0, sigma2 / n_steps),   open = 1 (price at the start of the day).

H, L, C come from the sampled path, which includes the starting point.

Discretisation: sampling only n_steps points misses part of the true extremes,
so H is too low and L too high. For a Brownian motion this shifts each extreme
by about BETA * sigma * sqrt(dt), with BETA = 0.5826 (Broadie, Glasserman and
Kou, 1997). `shifted_ohlc` applies that correction so the estimators can be
compared with the continuous-path theory, and the uncorrected results are
reported next to it.
"""
import numpy as np
import pandas as pd

from .estimators import ESTIMATORS

BETA = 0.5826  # = -zeta(1/2) / sqrt(2 pi)


def simulate_ohlc(n_days: int, n_steps: int, sigma2: float = 1e-4, seed: int = 0, chunk: int = 2000) -> pd.DataFrame:
    """Simulated daily OHLC bars (price level starts each day at 1)."""
    rng = np.random.default_rng(seed)
    sd = np.sqrt(sigma2 / n_steps)
    rows = []
    for start in range(0, n_days, chunk):
        n = min(chunk, n_days - start)
        path = np.cumsum(rng.standard_normal((n, n_steps)) * sd, axis=1)
        path = np.concatenate([np.zeros((n, 1)), path], axis=1)       # include the open
        rows.append(np.column_stack([path.max(axis=1), path.min(axis=1), path[:, -1]]))
    hlc = np.vstack(rows)
    return pd.DataFrame({"open": 1.0, "high": np.exp(hlc[:, 0]), "low": np.exp(hlc[:, 1]), "close": np.exp(hlc[:, 2])})


def shifted_ohlc(bars: pd.DataFrame, sigma2: float, n_steps: int) -> pd.DataFrame:
    """Apply the discrete-monitoring correction to the high and low."""
    shift = BETA * np.sqrt(sigma2 / n_steps)
    return bars.assign(high=bars.high * np.exp(shift), low=bars.low * np.exp(-shift))


def close_to_close(bars: pd.DataFrame) -> pd.Series:
    """Variance of one day from the open to the close (a single-day squared return)."""
    return np.log(bars.close / bars.open) ** 2


def estimator_comparison(bars: pd.DataFrame, sigma2: float) -> pd.DataFrame:
    """Bias, sampling variance, MSE and relative efficiency of each estimator against sigma2.

    Efficiency = variance of the close-to-close estimator / variance of this one.
    """
    estimates = {"CC": close_to_close(bars)}
    for name, f in ESTIMATORS.items():
        if name != "CC":
            estimates[name] = f(bars)
    est = pd.DataFrame(estimates)
    n = len(est)
    out = pd.DataFrame({
        "mean": est.mean(),
        "bias": est.mean() - sigma2,
        "relative_bias_%": 100 * (est.mean() / sigma2 - 1),
        "std_error_of_mean": est.std() / np.sqrt(n),
        "variance": est.var(),
        "MSE": ((est - sigma2) ** 2).mean(),
    })
    out["efficiency_vs_CC"] = out.loc["CC", "variance"] / out["variance"]
    out["MSE_ratio_vs_CC"] = out.loc["CC", "MSE"] / out["MSE"]
    return out
