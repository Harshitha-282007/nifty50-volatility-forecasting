"""GARCH, GJR-GARCH and EGARCH with normal and Student-t errors, using the `arch` package.

All models have zero mean, like the manual GARCH in garch.py.

    GARCH   s2[t] = w + a*e[t-1]^2 + b*s2[t-1]
    GJR     s2[t] = w + (a + g*(e[t-1] < 0))*e[t-1]^2 + b*s2[t-1]
    EGARCH  ln s2[t] = w + a*(|z[t-1]| - sqrt(2/pi)) + g*z[t-1] + b*ln s2[t-1],  z = e/s

A leverage effect (falls raise volatility more) means g > 0 in GJR and g < 0 in EGARCH.

arch is given returns in percent (SCALE = 100). Parameters are reported in those
units; variances returned by this module are converted back to decimals.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

SCALE = 100.0

VOLS = {"GARCH": dict(vol="GARCH", p=1, o=0, q=1),
        "GJR": dict(vol="GARCH", p=1, o=1, q=1),
        "EGARCH": dict(vol="EGARCH", p=1, o=1, q=1)}
DISTS = {"normal": "normal", "t": "t"}


def _build(returns: pd.Series, vol: str, dist: str):
    return arch_model(returns * SCALE, mean="Zero", dist=DISTS[dist], rescale=False, **VOLS[vol])


@dataclass
class ArchFit:
    vol: str
    dist: str
    result: object   # arch's ARCHModelResult on the training data

    @property
    def name(self):
        return f"{self.vol}-{self.dist}"

    @property
    def params(self) -> pd.Series:
        return self.result.params

    @property
    def converged(self) -> bool:
        return self.result.convergence_flag == 0

    @property
    def nu(self):
        """Degrees of freedom of the t distribution (None for normal errors)."""
        return self.params.get("nu")

    @property
    def persistence(self) -> float:
        p = self.params
        if self.vol == "EGARCH":
            return p["beta[1]"]
        return p["alpha[1]"] + p.get("gamma[1]", 0.0) / 2 + p["beta[1]"]

    @property
    def loglik(self) -> float:
        """Log-likelihood in decimal-return units, comparable with the manual fit."""
        return self.result.loglikelihood + self.result.nobs * np.log(SCALE)

    def filter(self, returns: pd.Series) -> pd.Series:
        """One-step-ahead variance (decimals) with the parameters held fixed.

        `returns` must start on the same date as the training data.
        """
        fixed = _build(returns, self.vol, self.dist).fix(self.params)
        return (fixed.conditional_volatility / SCALE) ** 2

    def mean_forecast(self, returns: pd.Series, h: int) -> pd.Series:
        """Mean daily variance (decimals) over t+1 ... t+h, made at the close of each day t.

        Parameters are held fixed. Analytic multi-step forecast (GARCH and GJR only).
        `returns` must start on the same date as the training data.
        """
        fixed = _build(returns, self.vol, self.dist).fix(self.params)
        f = fixed.forecast(horizon=h, start=0, method="analytic", reindex=False).variance
        return f.mean(axis=1) / SCALE**2

    def quantiles(self, prob):
        """Quantiles of the model's assumed error distribution (unit variance)."""
        if self.nu is None:
            return stats.norm.ppf(prob)
        return stats.t.ppf(prob, self.nu) * np.sqrt((self.nu - 2) / self.nu)

    def news_impact(self, shocks, prev_var):
        """Next-day variance after each shock, holding yesterday's variance at prev_var.

        `shocks` and `prev_var` are in decimal units.
        """
        p, e = self.params, np.asarray(shocks) * SCALE
        s2 = prev_var * SCALE**2
        if self.vol == "EGARCH":
            z = e / np.sqrt(s2)
            log_s2 = (p["omega"] + p["alpha[1]"] * (np.abs(z) - np.sqrt(2 / np.pi))
                      + p["gamma[1]"] * z + p["beta[1]"] * np.log(s2))
            return np.exp(log_s2) / SCALE**2
        arch_coef = p["alpha[1]"] + p.get("gamma[1]", 0.0) * (e < 0)
        return (p["omega"] + arch_coef * e**2 + p["beta[1]"] * s2) / SCALE**2


def fit_arch(train_returns: pd.Series, vol: str, dist: str) -> ArchFit:
    result = _build(train_returns, vol, dist).fit(disp="off", options={"ftol": 1e-12, "maxiter": 1000})
    return ArchFit(vol, dist, result)


def fit_all(train_returns: pd.Series) -> dict[str, ArchFit]:
    fits = [fit_arch(train_returns, vol, dist) for vol in VOLS for dist in DISTS]
    return {f.name: f for f in fits}


def backcast(train_returns: pd.Series) -> float:
    """arch's starting value for the GARCH recursion, in decimal-variance units."""
    model = _build(train_returns, "GARCH", "normal")
    return float(model.volatility.backcast(np.asarray(train_returns) * SCALE)) / SCALE**2
