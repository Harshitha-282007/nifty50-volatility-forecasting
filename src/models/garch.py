"""GARCH(1,1) with normal errors and zero mean, fitted by maximum likelihood.

    sigma2[t] = omega + alpha * eps[t-1]**2 + beta * sigma2[t-1],   eps[t] = r[t]

sigma2[t] is the variance forecast FOR day t, made at the close of day t-1.
Returns are decimals (0.01 = 1%).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

SCALE = 100.0  # the optimiser works on percent returns, where omega is not tiny
EPS = 1e-6     # keeps the strict inequalities omega > 0 and alpha + beta < 1

# Trial (omega share, alpha, beta). omega = share * sample variance.
START_VALUES = [(0.05, 0.05, 0.90), (0.10, 0.10, 0.80), (0.02, 0.15, 0.83),
                (0.30, 0.20, 0.50), (0.50, 0.30, 0.20)]


def garch_variance(omega, alpha, beta, eps_prev, sigma2_prev):
    """One step: variance for day t from day t-1's shock and variance."""
    return omega + alpha * eps_prev**2 + beta * sigma2_prev


def variance_recursion(params, returns, sigma2_0):
    """Variance for every day in `returns`, starting from sigma2_0 on the first day."""
    omega, alpha, beta = params
    eps = np.asarray(returns, dtype=float)
    sigma2 = np.empty(len(eps))
    sigma2[0] = sigma2_0
    for t in range(1, len(eps)):
        sigma2[t] = garch_variance(omega, alpha, beta, eps[t - 1], sigma2[t - 1])
    return sigma2


def log_likelihood(returns, sigma2):
    """Gaussian log-likelihood of zero-mean returns, given each day's variance."""
    returns, sigma2 = np.asarray(returns), np.asarray(sigma2)
    return -0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + returns**2 / sigma2)


def initial_variance(params, sample_var, backcast=None):
    """Variance for the first day.

    Default: the sample variance. With `backcast` (the arch package's convention):
    one recursion step from it, omega + (alpha + beta) * backcast.
    """
    if backcast is None:
        return sample_var
    omega, alpha, beta = params
    return omega + (alpha + beta) * backcast


def _objective(params, returns, sample_var, backcast=None):
    """Average negative log-likelihood (what the optimiser minimises)."""
    sigma2_0 = initial_variance(params, sample_var, backcast)
    return -log_likelihood(returns, variance_recursion(params, returns, sigma2_0)) / len(returns)


@dataclass
class GarchFit:
    omega: float
    alpha: float
    beta: float
    sigma2_0: float          # variance used for the first day
    loglik: float
    converged: bool
    message: str
    iterations: int
    starts: pd.DataFrame     # result from every set of trial values

    @property
    def params(self):
        return self.omega, self.alpha, self.beta

    @property
    def persistence(self):
        return self.alpha + self.beta

    @property
    def half_life(self):
        """Days for the effect of a shock on the variance forecast to halve."""
        return np.log(0.5) / np.log(self.persistence)

    @property
    def long_run_variance(self):
        return self.omega / (1 - self.persistence)

    def filter(self, returns: pd.Series) -> pd.Series:
        """One-step-ahead variance with the parameters held fixed."""
        return pd.Series(variance_recursion(self.params, returns.to_numpy(), self.sigma2_0),
                         index=returns.index, name="garch")


def fit_garch(train_returns, start_values=START_VALUES, backcast=None) -> GarchFit:
    """Maximum-likelihood estimate of (omega, alpha, beta) on the training returns.

    Constraints: omega > 0, alpha >= 0, beta >= 0, alpha + beta < 1.
    The optimiser is run from several trial values and the best result is kept.
    """
    r = np.asarray(train_returns, dtype=float) * SCALE
    if np.isnan(r).any():
        raise ValueError("returns contain missing values")
    var = r.var()
    bc = None if backcast is None else backcast * SCALE**2

    bounds = [(EPS, None), (0.0, 1.0), (0.0, 1.0)]
    constraint = {"type": "ineq", "fun": lambda p: 1 - EPS - p[1] - p[2]}

    rows, results = [], []
    for share, a0, b0 in start_values:
        res = minimize(_objective, x0=[share * var, a0, b0], args=(r, var, bc), method="SLSQP",
                       bounds=bounds, constraints=[constraint], options={"ftol": 1e-12, "maxiter": 500})
        results.append(res)
        rows.append({"start_omega": share * var / SCALE**2, "start_alpha": a0, "start_beta": b0,
                     "omega": res.x[0] / SCALE**2, "alpha": res.x[1], "beta": res.x[2],
                     "avg_neg_loglik": res.fun, "converged": bool(res.success), "iterations": res.nit})

    usable = [res for res in results if res.success] or results
    best = min(usable, key=lambda res: res.fun)
    params = (best.x[0] / SCALE**2, best.x[1], best.x[2])
    sigma2_0 = initial_variance(params, var / SCALE**2, backcast)
    raw = r / SCALE
    return GarchFit(*params, sigma2_0=sigma2_0,
                    loglik=log_likelihood(raw, variance_recursion(params, raw, sigma2_0)),
                    converged=bool(best.success), message=best.message, iterations=best.nit,
                    starts=pd.DataFrame(rows))


def mean_forecast(fit, returns: pd.Series, h: int) -> pd.Series:
    """Mean of the GARCH variance forecasts for t+1 ... t+h, made at the close of day t.

    E[s2_{t+k}] = LR + (a+b)^(k-1) (s2_{t+1} - LR), averaged over k = 1..h, where
    s2_{t+1} = omega + alpha r_t^2 + beta s2_t is built from day t's own data only,
    so the last row of `returns` gets a forecast too (no shift(-1) that would need day t+1).
    `fit` is a GarchFit; `returns` must start on the date the fit's sigma2_0 refers to.
    """
    p, lr = fit.persistence, fit.long_run_variance
    s1 = fit.omega + fit.alpha * returns**2 + fit.beta * fit.filter(returns)
    return lr + (s1 - lr) * (1 - p**h) / (h * (1 - p))


def simulate(omega, alpha, beta, n, seed=0, burn=500):
    """Simulated GARCH(1,1) returns with normal errors (used to test the fit)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n + burn)
    r = np.empty(n + burn)
    sigma2 = omega / (1 - alpha - beta)
    for t in range(n + burn):
        r[t] = np.sqrt(sigma2) * z[t]
        sigma2 = garch_variance(omega, alpha, beta, r[t], sigma2)
    return r[burn:]
