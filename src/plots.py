"""Figures for the GARCH analysis. Same colours as notebook 03."""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf

BLUE, ORANGE, AQUA, ACTUAL = "#2a78d6", "#eb6834", "#1baf7a", "#a3a19b"
INK, GRID = "#52514e", "#e4e3df"
STYLE = {"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
         "axes.titlelocation": "left", "text.color": INK, "axes.labelcolor": INK,
         "xtick.color": INK, "ytick.color": INK, "legend.frameon": False}

TURBULENCE = [("2011 euro debt", "2011-08-01", "2011-12-31"),
              ("2013 taper tantrum", "2013-06-01", "2013-09-30"),
              ("2015-16 China", "2015-08-01", "2016-02-29"),
              ("2020 Covid", "2020-02-20", "2020-06-30"),
              ("2022 Ukraine war", "2022-02-01", "2022-06-30")]


def ann(var):
    """Daily variance -> annualised volatility in %."""
    return 100 * np.sqrt(var * 252)


def conditional_volatility(sigma2, test_start):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.plot(ann(sigma2), color=BLUE, lw=1)
        top = ann(sigma2).max()
        for label, start, end in TURBULENCE:
            ax.axvspan(np.datetime64(start), np.datetime64(end), color=ACTUAL, alpha=0.25, lw=0)
            ax.text(np.datetime64(start), top, label, rotation=90, va="top", ha="right", fontsize=8)
        ax.axvline(np.datetime64(test_start), color=INK, ls="--", lw=1)
        ax.text(np.datetime64(test_start), top, "test period starts ", va="top", ha="right", fontsize=8)
        ax.set(title="GARCH(1,1) conditional volatility", ylabel="annualised vol %")
        fig.tight_layout()
    return fig


def residual_panel(z, title):
    z = z.dropna()
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(2, 2, figsize=(11, 7))
        ax[0, 0].plot(z, color=BLUE, lw=0.6)
        ax[0, 0].set_title("Standardised residuals z")

        (theory, ordered), (slope, intercept, _) = stats.probplot(z, dist="norm")
        ax[0, 1].scatter(theory, ordered, s=8, color=BLUE)
        ax[0, 1].plot(theory, slope * theory + intercept, color=INK, lw=1)
        ax[0, 1].set(title="QQ plot against the normal", xlabel="normal quantile", ylabel="z quantile")

        for a, x, name in [(ax[1, 0], z, "ACF of z"), (ax[1, 1], z**2, "ACF of z squared")]:
            plot_acf(x, lags=30, zero=False, ax=a, title=name, color=BLUE)
            a.set_ylim(-0.15, 0.15)
            a.set_xlabel("lag (days)")
        fig.suptitle(title, x=0.01, ha="left")
        fig.tight_layout()
    return fig


def forecast_comparison(forecasts, parkinson, test_start):
    actual = ann(parkinson.rolling(11, center=True, min_periods=6).mean())
    lines = [("20-day", "hist20", AQUA), ("EWMA 0.94", "ewma_0.94", ORANGE), ("GARCH(1,1)", "garch", BLUE)]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(2, 1, figsize=(11, 8))
        for a, (start, end, title) in zip(ax, [(test_start, None, "Test period"),
                                              ("2020-02", "2020-07", "Zoom: Feb-Jul 2020")]):
            a.plot(actual[start:end], color=ACTUAL, lw=2, label="actual (Parkinson, 11-day centred avg)")
            for label, col, colour in lines:
                a.plot(ann(forecasts[col][start:end]), color=colour, lw=1.1, label=label)
            a.set(title=title, ylabel="annualised vol %")
        ax[0].legend()
        fig.tight_layout()
    return fig


FAMILY = {"GARCH": BLUE, "GJR": ORANGE, "EGARCH": AQUA}


def qq_grid(fits, z, title):
    """QQ plot of z for each model against the error distribution that model assumes."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True)
        for col, vol in enumerate(FAMILY):
            for row, dist in enumerate(["normal", "t"]):
                name = f"{vol}-{dist}"
                x = np.sort(z[name].dropna())
                q = fits[name].quantiles((np.arange(1, len(x) + 1) - 0.5) / len(x))
                a = ax[row, col]
                a.scatter(q, x, s=8, color=FAMILY[vol])
                a.plot(q, q, color=INK, lw=1)
                label = "normal" if dist == "normal" else f"t, nu = {fits[name].nu:.1f}"
                a.set_title(f"{vol} ({label})")
        for a in ax[1]:
            a.set_xlabel("quantile of assumed distribution")
        for a in ax[:, 0]:
            a.set_ylabel("quantile of z")
        fig.suptitle(f"{title}: points on the line mean the assumed distribution fits", x=0.01, ha="left")
        fig.tight_layout()
    return fig


def news_impact(fits, prev_var):
    """Next-day volatility as a function of today's return."""
    shocks = np.linspace(-0.05, 0.05, 401)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        for a, dist in zip(ax, ["normal", "t"]):
            for vol, colour in FAMILY.items():
                a.plot(100 * shocks, ann(fits[f"{vol}-{dist}"].news_impact(shocks, prev_var)),
                       color=colour, lw=2, label=vol)
            a.set(title=f"{dist} errors", xlabel="today's return shock (%)")
        ax[0].set_ylabel("next-day annualised vol %")
        ax[0].legend()
        fig.suptitle(f"News impact curves (yesterday's volatility held at {ann(prev_var):.1f}%)",
                     x=0.01, ha="left")
        fig.tight_layout()
    return fig


def family_forecasts(forecasts, parkinson, test_start):
    actual = ann(parkinson.rolling(11, center=True, min_periods=6).mean())
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(3, 1, figsize=(11, 11))
        for a, (start, end, title) in zip(ax, [(test_start, None, "Test period"),
                                              ("2020-02", "2020-07", "Zoom: Feb-Jul 2020"),
                                              ("2024-05", "2024-08", "Zoom: May-Aug 2024")]):
            a.plot(actual[start:end], color=ACTUAL, lw=2.5, label="actual (Parkinson, 11-day centred avg)")
            for vol, colour in FAMILY.items():
                a.plot(ann(forecasts[f"{vol}-t"][start:end]), color=colour, lw=1.1, label=f"{vol}-t")
            a.set(title=title, ylabel="annualised vol %")
        ax[0].legend()
        fig.tight_layout()
    return fig
