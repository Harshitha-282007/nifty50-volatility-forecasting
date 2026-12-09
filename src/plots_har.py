"""Figures for the range-estimator and HAR study. Same colours and style as plots.py."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .plots import ACTUAL, AQUA, BLUE, INK, ORANGE, STYLE, ann

PURPLE = "#8a5cc2"
COLOURS = {"CC": INK, "P": BLUE, "GK": ORANGE, "RS": AQUA}
MARKERS = {"CC": "o", "P": "s", "GK": "^", "RS": "D"}
LABELS = {"CC": "r² (close-to-close)", "P": "Parkinson", "GK": "Garman-Klass", "RS": "Rogers-Satchell"}


def ratio_and_overnight(v, decomposition):
    """Top: rolling one-year mean of each range estimator divided by r². Bottom: overnight share by year."""
    roll = v.rolling(252).mean()
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(2, 1, figsize=(11, 8))
        for k in ["P", "GK", "RS"]:
            ax[0].plot((roll[k] / roll["CC"]).dropna(), color=COLOURS[k], lw=1.4, label=LABELS[k])
        ax[0].axhline(1, color=INK, ls="--", lw=1)
        ax[0].set(title="Range estimators relative to r² (rolling 252-day means; 1 = no bias)", ylabel="ratio")
        ax[0].legend(ncol=3)
        d = decomposition.drop(index="all years")
        ax[1].bar(d.index.astype(int), 100 * d.overnight_share, color=BLUE, width=0.7)
        ax[1].axhline(100 * decomposition.loc["all years", "overnight_share"], color=INK, ls="--", lw=1)
        ax[1].set(title="Share of r² that is overnight (close to open) variance, by year; dashed = all years",
                  ylabel="% of r²")
        fig.tight_layout()
    return fig


def distributions(v, cap=80):
    """Histogram of each estimator, shown as annualised volatility equivalent sqrt(252 x)."""
    bins = np.linspace(0, cap, 81)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for k in ["CC", "P", "GK", "RS"]:
            vol = ann(v[k].clip(lower=0))
            ax[0].hist(vol.clip(upper=cap), bins=bins, histtype="step", density=True, lw=1.5,
                       color=COLOURS[k], label=LABELS[k])
        ax[0].set(title=f"Distribution of daily estimates (vol equivalent, capped at {cap}%)",
                  xlabel="annualised volatility equivalent %", ylabel="density")
        ax[0].legend()
        decile = pd.qcut(v.CC, 10, labels=False, duplicates="drop") + 1
        means = v.groupby(decile).mean() * 1e4
        for k in ["CC", "P", "GK", "RS"]:
            ax[1].plot(means.index, means[k], color=COLOURS[k], marker=MARKERS[k], lw=1.4, label=LABELS[k])
        ax[1].set(yscale="log", title="Average estimate within each tenth of days, ranked by r²",
                  xlabel="tenth of days (1 = smallest r², 10 = largest)", ylabel="mean estimate (x 1e-4, log scale)")
        ax[1].set_xticks(range(1, 11))
        ax[1].legend()
        fig.tight_layout()
    return fig


def simulation(sweep, sim_corrected):
    steps = sweep.index.to_numpy()
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for k in ["P", "GK", "RS"]:
            ax[0].plot(steps, sweep[f"{k} raw"], color=COLOURS[k], marker=MARKERS[k], lw=1.4, label=f"{LABELS[k]} (raw)")
            ax[0].plot(steps, sweep[f"{k} corrected"], color=COLOURS[k], marker=MARKERS[k], lw=1.2, ls="--",
                       mfc="white", label=f"{LABELS[k]} (corrected)")
        ax[0].axhline(0, color=INK, lw=1)
        ax[0].set(xscale="log", title="Bias against the true variance as intraday sampling gets finer",
                  xlabel="intraday steps per day", ylabel="relative bias %")
        ax[0].legend(fontsize=8)
        eff = sim_corrected["efficiency_vs_CC"].drop("CC")
        ax[1].bar([LABELS[k] for k in eff.index], eff.to_numpy(), color=[COLOURS[k] for k in eff.index], width=0.55)
        for i, val in enumerate(eff.to_numpy()):
            ax[1].text(i, val + 0.1, f"{val:.1f}", ha="center")
        ax[1].set(title="Simulated efficiency against close-to-close (variance ratio)", ylabel="times more efficient")
        fig.tight_layout()
    return fig


def vix_coefficient(coefs, horizons):
    c = coefs[coefs.term == "iv"]
    width = 0.2
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for i, m in enumerate(["CC", "P", "GK", "RS"]):
            s = c[c.measure == m].set_index("h").reindex(horizons)
            ax.bar(np.arange(len(horizons)) + (i - 1.5) * width, s.t, width * 0.9, color=COLOURS[m], label=LABELS[m])
        ax.axhline(1.96, color=INK, ls="--", lw=1)
        ax.text(len(horizons) - 0.45, 2.1, "|t| = 1.96", ha="right", fontsize=8)
        ax.set_xticks(range(len(horizons)), [f"h = {h}" for h in horizons])
        ax.set(title="t-statistic of the VIX coefficient (Newey-West), training sample", ylabel="t")
        ax.legend(ncol=2)
        fig.tight_layout()
    return fig


def vix_improvement(pairs, horizons):
    width = 0.2
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for a, col, title in [(ax[0], "QLIKE_change", "Change in QLIKE from adding VIX (negative = better)"),
                              (ax[1], "RMSE_change_%", "Change in RMSE from adding VIX, % (negative = better)")]:
            for i, m in enumerate(["CC", "P", "GK", "RS"]):
                s = pairs[pairs.measure == m].set_index("h").reindex(horizons)
                bars = a.bar(np.arange(len(horizons)) + (i - 1.5) * width, s[col], width * 0.9, color=COLOURS[m],
                             label=LABELS[m])
                if col == "QLIKE_change":
                    for x, dm, val in zip(bars, s.DM_QLIKE, s[col]):
                        if abs(dm) > 1.96:
                            a.text(x.get_x() + x.get_width() / 2, val - 0.003, "*", ha="center", va="top")
            a.axhline(0, color=INK, lw=1)
            lo, hi = a.get_ylim()
            a.set_ylim(lo - 0.08 * (hi - lo), hi)
            a.set_xticks(range(len(horizons)), [f"h = {h}" for h in horizons])
            a.set_title(title, fontsize=10)
        ax[0].text(0.01, 0.02, "* = Diebold-Mariano |stat| > 1.96", transform=ax[0].transAxes, fontsize=8)
        ax[0].legend(ncol=2, fontsize=8)
        fig.tight_layout()
    return fig


def forecast_path(forecasts, target, measure, h, start, zoom):
    base, aug = f"HAR-{measure}", f"HAR-{measure}-VIX"
    f = forecasts[h]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(2, 1, figsize=(11, 8))
        for a, (s, e, title) in zip(ax, [(start, None, f"h = {h}, test period (each point is the forecast made that day, for the next {h} days)"), (zoom[0], zoom[1], "Zoom")]):
            a.plot(ann(target.loc[f.index][s:e]), color=ACTUAL, lw=2.2, label=f"actual ({measure}, mean of next {h} days)")
            a.plot(ann(f[base][s:e]), color=BLUE, lw=1.2, label=base)
            a.plot(ann(f[aug][s:e]), color=ORANGE, lw=1.2, label=aug)
            a.set(title=title, ylabel="annualised vol %")
        ax[0].legend()
        fig.tight_layout()
    return fig
