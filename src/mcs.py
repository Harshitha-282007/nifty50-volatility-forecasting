"""Model Confidence Set (Hansen, Lunde and Nason 2011), range statistic version with the T_max form.

Given a loss series for each model on the same dates, the procedure repeatedly tests
"all remaining models are equally good" and removes the worst model when that is rejected.
The models that are never removed form the set of models that cannot be told apart from the best.

    d_i  = mean loss of model i minus the average of the mean losses of the models still in the set
    t_i  = d_i / bootstrap standard error of d_i
    T    = max_i t_i; its null distribution comes from a moving-block bootstrap of the dates
    p    = share of bootstrap T* (computed from re-centred d*) that are at least T

Block length matters because multi-day forecast losses overlap in time: use at least h - 1.
MCS p-values are the running maximum of the stage p-values, so they are comparable across models:
a model is in the 90% set when its MCS p-value is at least 0.10.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _block_means(losses: np.ndarray, block: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Mean loss of every model in each of n_boot circular moving-block bootstrap samples."""
    t, m = losses.shape
    n_blocks = int(np.ceil(t / block))
    offsets = np.arange(block)
    out = np.empty((n_boot, m))
    for b in range(n_boot):
        starts = rng.integers(0, t, size=n_blocks)
        idx = ((starts[:, None] + offsets) % t).ravel()[:t]
        out[b] = losses[idx].mean(axis=0)
    return out


def model_confidence_set(losses: pd.DataFrame, alpha: float = 0.10, block: int = 10, n_boot: int = 2000,
                         seed: int = 0) -> pd.DataFrame:
    """MCS p-value for every column of `losses` (rows are dates, no missing values allowed).

    Returns a table with the MCS p-value, the elimination order (0 = never eliminated) and
    whether the model is in the (1 - alpha) set.
    """
    if losses.isna().any().any():
        raise ValueError("losses contain missing values; align the models on common dates first")
    if losses.shape[1] < 2:
        raise ValueError("need at least two models")
    values = losses.to_numpy(dtype=float)
    names = list(losses.columns)
    rng = np.random.default_rng(seed)
    mean = values.mean(axis=0)
    boot = _block_means(values, block, n_boot, rng)

    active = list(range(len(names)))
    stage_p, eliminated = [], []
    while len(active) > 1:
        a = np.array(active)
        d = mean[a] - mean[a].mean()
        d_star = boot[:, a] - boot[:, a].mean(axis=1, keepdims=True)
        se = d_star.std(axis=0, ddof=1)
        se = np.where(se > 0, se, np.inf)
        t_stat = d / se
        t_max = t_stat.max()
        t_boot = ((d_star - d) / se).max(axis=1)
        p = float((t_boot >= t_max).mean())
        stage_p.append(p)
        worst = int(a[np.argmax(t_stat)])
        if p >= alpha:
            break
        eliminated.append(worst)
        active.remove(worst)

    running = np.maximum.accumulate(stage_p) if stage_p else np.array([1.0])
    p_mcs = {}
    for k, i in enumerate(eliminated):
        p_mcs[i] = float(running[k])
    survivor_p = 1.0 if len(active) == 1 else float(running[-1])
    for i in active:
        p_mcs[i] = survivor_p
    order = {i: k + 1 for k, i in enumerate(eliminated)}
    table = pd.DataFrame({"mcs_p": [p_mcs[i] for i in range(len(names))],
                          "elimination_order": [order.get(i, 0) for i in range(len(names))],
                          "mean_loss": mean}, index=names)
    table["in_set"] = table.mcs_p >= alpha
    return table.sort_values(["mcs_p", "mean_loss"], ascending=[False, True])
