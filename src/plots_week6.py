"""Week 6 figures. Palette: the dataviz skill's validated default (fixed colour per entity), thin lines, light surface."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#191919", "#666666", "#efefef"
COLOUR = {"GARCH": "#257de0", "GJR-t": "#f47230", "HAR-RV": "#00b894", "VIX-raw": "#f2a600", "EWMA": "#ee7fac",
          "HAR-VIX": "#008a17", "COMB": "#6a4ce2", "VIX-only": "#ec4647", "HV20": "#9c9c9c", "Buy&Hold TRI": INK}
MAIN = ["GARCH", "GJR-t", "HAR-RV", "VIX-raw", "EWMA", "Buy&Hold TRI"]


def _style(ax, title=None, ylabel=None):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, labelsize=8)
    if title:
        ax.set_title(title, loc="left", fontsize=10, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=MUTED)


def _save(fig, path):
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_var_returns(long, path):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, p in zip(axes, sorted(long.p.unique())):
        d = long[(long.p == p)]
        sel = {"GJR-t": d[(d.model == "GJR-t") & (d.method == "parametric")],
               "HAR-RV": d[(d.model == "HAR-RV") & (d.method == "FHS")]}
        base = sel["GJR-t"].set_index("ret_date")
        ax.plot(base.index, base.ret * 100, color="#bbbbbb", lw=0.5, label="daily return")
        for m, g in sel.items():
            g = g.set_index("ret_date")
            ax.plot(g.index, -g["var"] * 100, color=COLOUR[m], lw=0.9, label=f"-VaR {m} ({'t' if m == 'GJR-t' else 'FHS'})")
            h = g[g.hit == 1]
            ax.scatter(h.index, h.ret * 100, s=14, color=COLOUR[m], edgecolor="white", linewidth=0.8, zorder=3)
        _style(ax, f"Returns against {int(p * 100)}% one-day VaR (dots = exceptions)", "% return")
        ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower right")
    _save(fig, path)


def fig_exceptions(long, bt, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    heads = bt[bt.headline].model.unique().tolist()
    for ax, p in zip(axes, sorted(long.p.unique())):
        for i, m in enumerate(heads):
            g = long[(long.p == p) & (long.model == m) & (long.method == bt[(bt.model == m) & bt.headline].method.iloc[0])]
            h = g[g.hit == 1]
            ax.scatter(h.ret_date, np.full(len(h), i), s=12, color=COLOUR[m], marker="|", linewidths=1.4)
        ax.set_yticks(range(len(heads)), heads)
        _style(ax, f"VaR exceptions, {int(p * 100)}% (one tick per exception)")
        ax.grid(axis="y", visible=False)
    _save(fig, path)


def fig_exposure(frames, path):
    keys = [("GARCH", 1), ("GJR-t", 1), ("HAR-RV", 1), ("VIX-raw", 0), ("EWMA", 1)]
    fig, axes = plt.subplots(len(keys), 1, figsize=(11, 8), sharex=True, sharey=True)
    for ax, k in zip(axes, keys):
        ax.plot(frames[k].index, frames[k].w, color=COLOUR[k[0]], lw=0.7)
        _style(ax, k[0] + (" (1-day forecast)" if k[1] else ""), "exposure")
    _save(fig, path)


def _wealth(frames, key):
    return (1 + frames[key].net).cumprod()


def fig_cumulative(frames, path):
    fig, ax = plt.subplots(figsize=(11, 5))
    for m in MAIN:
        k = (m, 0 if m in ("VIX-raw", "Buy&Hold TRI") else 1)
        w = _wealth(frames, k)
        ax.plot(w.index, w, color=COLOUR[m], lw=1.4 if m == "Buy&Hold TRI" else 1.0, label=m)
    _style(ax, "Cumulative net wealth (start = 1), after transaction costs", "wealth")
    ax.legend(frameon=False, fontsize=8, ncol=3)
    _save(fig, path)


def fig_drawdown(frames, path):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for m in MAIN:
        k = (m, 0 if m in ("VIX-raw", "Buy&Hold TRI") else 1)
        w = pd.concat([pd.Series([1.0]), _wealth(frames, k).reset_index(drop=True)], ignore_index=True)
        dd = (w / w.cummax() - 1).iloc[1:].set_axis(frames[k].index)
        ax.plot(dd.index, dd * 100, color=COLOUR[m], lw=1.0, label=m)
    _style(ax, "Drawdown of net wealth", "% from peak")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower left")
    _save(fig, path)


def fig_horizon(frames, perf, path_a, path_b):
    models = ["GARCH", "GJR-t", "HAR-RV", "HAR-VIX", "VIX-only", "COMB"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, sharey=True)
    for ax, m in zip(axes, ["GJR-t", "HAR-RV", "VIX-only"]):
        for h, ls, lw in [(1, "-", 0.6), (22, "-", 1.4)]:
            ax.plot(frames[(m, h)].index, frames[(m, h)].w, color=COLOUR[m], lw=lw, alpha=0.45 if h == 1 else 1.0,
                    label=f"{h}-day forecast")
        _style(ax, f"{m}: exposure from 1-day (thin, pale) and 22-day (bold) forecasts", "exposure")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    _save(fig, path_a)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    p = perf[perf.model.isin(models) & perf.horizon_days.isin([1, 22])]
    for ax, col, title in zip(axes, ["turnover_ann", "costs_ann", "sharpe_net"],
                              ["Turnover (units of exposure per year)", "Transaction costs (return per year)", "Net Sharpe ratio"]):
        x = np.arange(len(models))
        for j, h in enumerate([1, 22]):
            v = [p[(p.model == m) & (p.horizon_days == h)][col].iloc[0] for m in models]
            ax.bar(x + (j - 0.5) * 0.38, v, 0.36, color=["#257de0", "#f47230"][j], label=f"{h}-day", linewidth=0)
        ax.set_xticks(x, models, rotation=45, ha="right")
        _style(ax, title)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, path_b)


def make_figures(long, bt, frames, perf, f, out):
    fig_var_returns(long, out / "10_fig1_returns_vs_var.png")
    fig_exceptions(long, bt, out / "10_fig2_var_exceptions.png")
    fig_exposure(frames, out / "10_fig3_exposure_paths.png")
    fig_cumulative(frames, out / "10_fig4_cumulative_net.png")
    fig_drawdown(frames, out / "10_fig5_drawdowns.png")
    fig_horizon(frames, perf, out / "10_fig6_exposure_1d_vs_22d.png", out / "10_fig7_turnover_costs_1d_vs_22d.png")
