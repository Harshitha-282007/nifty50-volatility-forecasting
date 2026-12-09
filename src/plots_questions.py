"""Figures for research questions A-D. Same colours and style as plots.py."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from .plots import ACTUAL, AQUA, BLUE, GRID, INK, ORANGE, STYLE
from .plots_har import PURPLE
from .run_questions import CRASH, GROUPS

ORDER = ["GARCH", "EWMA", "HV20", "VIX-only", "HAR-CC", "HAR-P", "HAR-GK", "HAR-RS",
         "HAR-CC-VIX", "HAR-P-VIX", "HAR-GK-VIX", "HAR-RS-VIX"]
FAMILY_COLOUR = {"benchmark": ACTUAL, "VIX only": PURPLE, "HAR": BLUE, "HAR-VIX": ORANGE}
LINE_COLOUR = {"EWMA": ACTUAL, "HV20": INK, "VIX-only": PURPLE, "HAR-CC": BLUE, "HAR-CC-VIX": ORANGE, "HAR-P-VIX": AQUA}


def _family(m):
    if m in ("GARCH", "EWMA", "HV20"):
        return "benchmark"
    return "VIX only" if m == "VIX-only" else ("HAR-VIX" if m.endswith("VIX") else "HAR")


def loss_ratio(scores):
    """Question B: loss of each model relative to GARCH(1,1), by horizon (r2 target)."""
    s = scores[scores.target == "CC"]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(2, 3, figsize=(13, 8), sharey=True)
        for j, h in enumerate(sorted(s.h.unique())):
            g = s[s.h == h].set_index("model").reindex(ORDER)
            y = np.arange(len(ORDER))[::-1]
            colours = [FAMILY_COLOUR[_family(m)] for m in ORDER]
            ax[0, j].barh(y, g.MSE_ratio_vs_GARCH - 1, left=1, color=colours, height=0.65)
            ax[0, j].axvline(1, color=INK, lw=1)
            ax[0, j].set(title=f"h = {h}", xlabel="squared-error ratio to GARCH (below 1 = better)")
            ax[1, j].barh(y, g.QLIKE_minus_GARCH, color=colours, height=0.65)
            ax[1, j].axvline(0, color=INK, lw=1)
            ax[1, j].set(xlabel="QLIKE minus GARCH (below 0 = better)")
            ax[0, j].set_yticks(y, ORDER)
            ax[1, j].set_yticks(y, ORDER)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOUR.values()]
        fig.legend(handles, FAMILY_COLOUR.keys(), ncol=4, loc="lower center")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def rolling_relative(roll):
    """Question D: one-year rolling loss relative to GARCH on the full test sample."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True)
        for j, h in enumerate(sorted(roll.h.unique())):
            for i, (measure, ref, label) in enumerate([("mse_ratio", 1, "squared-error ratio to GARCH"),
                                                     ("qlike_diff", 0, "QLIKE minus GARCH")]):
                a = ax[i, j]
                for m, c in LINE_COLOUR.items():
                    d = roll[(roll.h == h) & (roll.model == m) & (roll.measure == measure)]
                    a.plot(pd.to_datetime(d.date), d.value, color=c, lw=1.5, label=m)
                a.axhline(ref, color=INK, lw=1, ls="--")
                a.axvspan(pd.Timestamp(CRASH[0]), pd.Timestamp(CRASH[1]), color=GRID, alpha=0.7, lw=0)
                a.set(title=f"h = {h}: {label}")
        ax[0, 0].legend(ncol=2, fontsize=8)
        fig.text(0.5, 0.005, "Each point is the average loss over the previous 252 origins (so a crash stays in the window for a year). "
                 "Shaded: Feb-Jun 2020.", ha="center", fontsize=9, color=INK)
        fig.tight_layout(rect=(0, 0.02, 1, 1))
    return fig


def mcs_heatmap(mcs):
    """Question A: which models are in the 90% Model Confidence Set."""
    cols = [(loss, h) for loss in ["QLIKE", "SqErr"] for h in sorted(mcs.h.unique())]
    p = mcs.pivot_table(index="model", columns=["loss", "h"], values="mcs_p").reindex(ORDER)[cols]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8.5, 6.5))
        ax.imshow((p.to_numpy() >= 0.10).astype(float), cmap=ListedColormap([GRID, "#bcd6f3"]), aspect="auto", vmin=0, vmax=1)
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                ax.text(j, i, f"{p.iloc[i, j]:.2f}", ha="center", va="center", color=INK,
                        fontweight="bold" if p.iloc[i, j] >= 0.10 else "normal")
        ax.set_xticks(range(len(cols)), [f"{l}\nh={h}" for l, h in cols])
        ax.set_yticks(range(len(ORDER)), ORDER)
        ax.grid(False)
        ax.set_title("Model Confidence Set p-values (blue and bold = inside the 90% set)")
        fig.tight_layout()
    return fig


def rank_heatmap(scores):
    """Question D: rank of every model (1 = best QLIKE) in calm periods, the crash and the aftermath."""
    hs = sorted(scores.h.unique())
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, len(hs), figsize=(13, 5.5), sharey=True)
        for a, h in zip(ax, hs):
            r = scores[scores.h == h].pivot_table(index="model", columns="group", values="rank_QLIKE").reindex(ORDER)[GROUPS]
            a.imshow(r.to_numpy(), cmap="Blues_r", vmin=1, vmax=12, aspect="auto")
            for i in range(r.shape[0]):
                for j in range(r.shape[1]):
                    v = int(r.iloc[i, j])
                    a.text(j, i, v, ha="center", va="center", color="white" if v <= 4 else INK, fontweight="bold")
            a.set_xticks(range(3), ["calm", "crash\nFeb-Jun 2020", "aftermath\nJul-Dec 2020"])
            a.set_yticks(range(len(ORDER)), ORDER)
            a.grid(False)
            a.set_title(f"h = {h}: QLIKE rank (1 = best)")
        fig.tight_layout()
    return fig


def make_all(results) -> dict:
    t = results["tables"]
    return {"fig7_loss_ratio_by_horizon": loss_ratio(t["cmp_scores"]),
            "fig8_rolling_relative_loss": rolling_relative(t["reg_rolling"]),
            "fig9_mcs_pvalues": mcs_heatmap(t["cmp_mcs"]),
            "fig10_regime_ranks": rank_heatmap(t["reg_scores"])}
