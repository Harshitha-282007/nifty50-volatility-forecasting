"""Baseline forecasts, moved from notebooks/03_baseline_models.ipynb.

The value on date t is the variance forecast FOR date t, made at the close of t-1.
"""
import numpy as np
import pandas as pd


def hist_var(r2: pd.Series, window: int = 20) -> pd.Series:
    return r2.rolling(window).mean().shift(1)


def ewma(r2: pd.Series, lam: float) -> pd.Series:
    x = r2.to_numpy()
    h = np.empty(len(x))
    h[0] = x[:20].mean()
    for t in range(len(x) - 1):
        h[t + 1] = lam * h[t] + (1 - lam) * x[t]
    out = pd.Series(h, index=r2.index)
    out.iloc[:20] = np.nan  # warm-up, not scored
    return out
