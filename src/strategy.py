"""Volatility-targeted Nifty TRI strategy (Week 6): exposure, portfolio returns, performance, block bootstrap.

Timing. The forecast made at the close of origin t (mean daily variance h_(t+1)) sets the exposure w_t, which
is held over day t+1. The portfolio return is dated t+1:
    R_p(t+1) = w_t R_TRI(t+1) + (1 - w_t) rf_daily - c |w_t - w_(t-1)|
Everything is in DAILY units until it is annualised: sigma_annual = sqrt(252 h), return x 252, vol x sqrt(252).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAY_COUNT = 252


def target_volatility(returns: pd.Series, start, end, day_count: int = DAY_COUNT) -> float:
    """Annualised std (ddof = 1) of daily returns dated start..end inclusive: the frozen sigma_target."""
    r = returns.loc[start:end].dropna()
    return float(r.std(ddof=1) * np.sqrt(day_count))


def daily_risk_free(annual: float, day_count: int = DAY_COUNT) -> float:
    """Compounded conversion, (1 + rf)^(1/252) - 1, consistent with the 252-day annualisation used everywhere."""
    return float((1.0 + annual) ** (1.0 / day_count) - 1.0)


def exposure(daily_variance: pd.Series, sigma_target: float, l_max: float, day_count: int = DAY_COUNT) -> pd.Series:
    """w = min(sigma_target / sqrt(252 h), L_max). `daily_variance` is the forecast MEAN DAILY variance."""
    h = pd.Series(daily_variance, dtype=float)
    if (~np.isfinite(h)).any() or (h <= 0).any():
        raise ValueError("variance forecasts must be finite and positive")
    return np.minimum(sigma_target / np.sqrt(day_count * h), l_max)


def portfolio_returns(w: pd.Series, tri_ret_next: pd.Series, rf_daily: float, cost: float,
                      w_init: float = 0.0) -> pd.DataFrame:
    """Daily portfolio returns. `w` and `tri_ret_next` share the ORIGIN index (row t: exposure chosen at the
    close of t, TRI return of day t+1). The previous exposure of the first row is `w_init`.

    Columns: w, w_prev, turnover (|w - w_prev|), cost (c * turnover), gross, net.
    gross = w R + (1 - w) rf (no cost); net = gross - cost.
    """
    if not w.index.equals(tri_ret_next.index):
        raise ValueError("exposure and returns must share the same origin index")
    w_prev = w.shift(1)
    w_prev.iloc[0] = w_init
    turn = (w - w_prev).abs()
    gross = w * tri_ret_next + (1.0 - w) * rf_daily
    c = cost * turn
    return pd.DataFrame({"w": w, "w_prev": w_prev, "turnover": turn, "cost": c, "gross": gross, "net": gross - c})


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough fall of the wealth curve starting from 1 (negative number)."""
    wealth = np.concatenate([[1.0], (1.0 + returns.to_numpy()).cumprod()])
    return float((wealth / np.maximum.accumulate(wealth) - 1.0).min())


def worst_month(returns: pd.Series) -> tuple[float, str]:
    """Worst compounded return over calendar months (by the date the return is earned) and the month."""
    m = (1.0 + returns).groupby([returns.index.year, returns.index.month]).prod() - 1.0
    k = m.idxmin()
    return float(m.min()), f"{k[0]}-{k[1]:02d}"


def sharpe(excess: pd.Series | np.ndarray, day_count: int = DAY_COUNT) -> float:
    """Annualised Sharpe ratio of daily excess returns: mean / std (ddof = 1) x sqrt(252)."""
    x = np.asarray(excess, dtype=float)
    return float(x.mean() / x.std(ddof=1) * np.sqrt(day_count))


def performance(frame: pd.DataFrame, rf_daily: float, sigma_target: float, day_count: int = DAY_COUNT) -> dict:
    """Gross and net performance of one strategy from `portfolio_returns` output."""
    net, gross = frame["net"], frame["gross"]
    n = len(net)
    years = n / day_count
    wm, wm_month = worst_month(net)
    vol = float(net.std(ddof=1) * np.sqrt(day_count))
    return {"n_days": n,
            "ann_return_net": float((1 + net).prod() ** (1 / years) - 1),
            "ann_return_gross": float((1 + gross).prod() ** (1 / years) - 1),
            "ann_mean_net": float(net.mean() * day_count),
            "ann_vol_net": vol, "ann_vol_gross": float(gross.std(ddof=1) * np.sqrt(day_count)),
            "sharpe_net": sharpe(net - rf_daily, day_count), "sharpe_gross": sharpe(gross - rf_daily, day_count),
            "max_drawdown_net": max_drawdown(net), "max_drawdown_gross": max_drawdown(gross),
            "turnover_total": float(frame.turnover.sum()), "turnover_ann": float(frame.turnover.sum() / years),
            "costs_total": float(frame.cost.sum()), "costs_ann": float(frame.cost.sum() / years),
            "worst_month_net": wm, "worst_month": wm_month,
            "realised_vol_over_target": vol / sigma_target,
            "mean_exposure": float(frame.w.mean()), "std_exposure": float(frame.w.std(ddof=1)),
            "share_at_cap": float((frame.w >= frame.w.max() - 1e-12).mean())}


# ---------------------------------------------------------------------------------------- block bootstrap


def block_indices(n: int, block_length: int, n_boot: int, seed: int) -> np.ndarray:
    """Circular moving-block bootstrap: (n_boot, n) integer index matrix.

    Each replication concatenates ceil(n / L) blocks of L CONSECUTIVE observations (wrapping around the
    end) starting at uniformly random positions, truncated to n. Dependence inside a block is preserved.
    """
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_length))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_length)) % n
    return idx.reshape(n_boot, -1)[:, :n]


def _sharpe_rows(x: np.ndarray, day_count: int) -> np.ndarray:
    return x.mean(axis=1) / x.std(axis=1, ddof=1) * np.sqrt(day_count)


def paired_sharpe_difference(excess_a: pd.Series, excess_b: pd.Series, block_length: int = 22, n_boot: int = 5000,
                             seed: int = 0, ci: float = 0.95, day_count: int = DAY_COUNT,
                             idx: np.ndarray | None = None) -> dict:
    """Sharpe(a) - Sharpe(b) with a paired circular block-bootstrap confidence interval.

    The SAME resampled dates are used for both series (rows of `idx`), so the covariance between the two
    strategies is kept. CI = percentile interval; p = 2 min(P*(d* <= 0), P*(d* >= 0)) (percentile p-value:
    it asks how often the resampled difference falls on the other side of zero, it does not impose the null).
    """
    d = pd.concat([excess_a, excess_b], axis=1).dropna()
    a, b = d.iloc[:, 0].to_numpy(), d.iloc[:, 1].to_numpy()
    n = len(d)
    if idx is None:
        idx = block_indices(n, block_length, n_boot, seed)
    boot = _sharpe_rows(a[idx], day_count) - _sharpe_rows(b[idx], day_count)
    lo, hi = np.quantile(boot, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    obs = sharpe(a, day_count) - sharpe(b, day_count)
    return {"sharpe_a": sharpe(a, day_count), "sharpe_b": sharpe(b, day_count), "diff": obs,
            "ci_low": float(lo), "ci_high": float(hi), "boot_se": float(boot.std(ddof=1)),
            "p_value": float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))),
            "excludes_zero": bool(lo > 0 or hi < 0), "n": n, "block_length": block_length,
            "n_boot": int(idx.shape[0]), "seed": seed}
