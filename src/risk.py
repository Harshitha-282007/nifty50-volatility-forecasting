"""One-day VaR and ES (Week 6): predictive distributions, Filtered Historical Simulation and backtests.

Conventions
-----------
* Returns r are log returns of the Nifty price index. Loss = -r. VaR and ES are POSITIVE numbers (loss sizes).
* A forecast made at the close of origin t is for the return of the NEXT trading day, r_(t+1).
* Tail probability p (0.01, 0.05). q_z(p) is the p-quantile of the standardised (unit-variance, zero-mean)
  innovation z, ES_z(p) = E[z | z <= q_z(p)] (negative). With a conditional mean mu and variance h:
        VaR = -(mu + q_z * sqrt(h))        ES = -(mu + ES_z * sqrt(h))
* Every model in the engine is zero-mean, so mu = 0 throughout (parametric and FHS alike).
* Hit I = 1 if r_(t+1) < -VaR_t (strict).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlog1py, xlogy

# ------------------------------------------------------------------------ predictive distributions


def normal_tail(p: float) -> tuple[float, float]:
    """(q_z, ES_z) of a standard normal: q = Phi^-1(p), ES = -phi(q) / p."""
    q = stats.norm.ppf(p)
    return float(q), float(-stats.norm.pdf(q) / p)


def student_t_tail(p: float, nu):
    """(q_z, ES_z) of a Student-t with nu degrees of freedom scaled to UNIT VARIANCE (nu > 2).

    The raw t has variance nu / (nu - 2), so z = T * sqrt((nu - 2) / nu). This is the parameterisation
    used by the `arch` package for the GJR-t fit. For the raw t:
        q_T = t_nu^-1(p),  E[T | T <= q_T] = -(nu + q_T^2) / (nu - 1) * f_nu(q_T) / p.
    `nu` may be an array (one value per origin).
    """
    nu = np.asarray(nu, dtype=float)
    if np.any(nu <= 2):
        raise ValueError("a unit-variance Student-t needs nu > 2")
    scale = np.sqrt((nu - 2.0) / nu)
    q_t = stats.t.ppf(p, nu)
    es_t = -(nu + q_t**2) / (nu - 1.0) * stats.t.pdf(q_t, nu) / p
    return q_t * scale, es_t * scale


def var_es(q_z, es_z, variance, mu=0.0):
    """VaR and ES (positive losses) from standardised tail factors and the forecast variance h."""
    sigma = np.sqrt(np.asarray(variance, dtype=float))
    return -(mu + np.asarray(q_z) * sigma), -(mu + np.asarray(es_z) * sigma)


# ------------------------------------------------------------------------- Filtered Historical Simulation


def standardised_residuals(returns, variance) -> pd.Series:
    """z = r / sqrt(h), where h is the variance forecast that was made BEFORE r was observed."""
    h = pd.Series(variance, dtype=float)
    if (h <= 0).any():
        raise ValueError("variance forecasts must be positive")
    return pd.Series(returns, dtype=float) / np.sqrt(h)


def fhs_tail(z, p: float) -> tuple[float, float]:
    """Empirical lower-tail (q_z, ES_z) of a sample of standardised residuals.

    q = linear-interpolated p-quantile; ES = mean of the residuals <= q (always at least one: the minimum).
    """
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    if z.size == 0:
        raise ValueError("no residuals")
    q = float(np.quantile(z, p))
    return q, float(z[z <= q].mean())


def expanding_fhs_tail(z_known: pd.Series, p: float, n_seed_min: int = 250, start: int = 0) -> pd.DataFrame:
    """FHS tail factors at every origin from the residuals realised BEFORE that origin.

    z_known is indexed by origin, in time order: z_known[s] = r_(s+1) / sqrt(h_s) is the standardised
    residual of the day AFTER origin s. It becomes known at the close of s + 1, so at origin t the usable
    pool is z_known[s] for s < t (strictly earlier origins). The first output row is therefore based on
    the pool z_known.iloc[:i]; the caller prepends a pre-sample seed so the pool is large from day one.
    The returned frame is indexed like z_known; row i uses z_known.iloc[:i] only. Rows with fewer than
    `n_seed_min` residuals are NaN, and rows before position `start` are skipped (NaN) to save time.
    """
    z = z_known.to_numpy(dtype=float)
    rows = []
    for i in range(len(z)):
        pool = z[:i]
        if i < start or pool.size < n_seed_min:
            rows.append((np.nan, np.nan, pool.size))
        else:
            rows.append((*fhs_tail(pool, p), pool.size))
    return pd.DataFrame(rows, index=z_known.index, columns=["q_z", "es_z", "pool_n"])


# --------------------------------------------------------------------------------------------- backtests


def hit_sequence(returns, var) -> np.ndarray:
    """I_t = 1 if r_t < -VaR_t, else 0."""
    return (np.asarray(returns, dtype=float) < -np.asarray(var, dtype=float)).astype(int)


def _bern_loglik(n, x, pi):
    """x ln(pi) + (n - x) ln(1 - pi), with 0 ln 0 = 0 (so pi = 0 or 1 are handled exactly)."""
    return xlogy(x, pi) + xlog1py(n - x, -pi)


def kupiec_uc(hits, p: float) -> dict:
    """Kupiec (1995) unconditional-coverage LR test. H0: P(hit) = p.

    LR_uc = -2 [ l(p) - l(x/n) ] ~ chi2(1), l(pi) = x ln pi + (n - x) ln(1 - pi).
    Zero (or all) exceptions: the restricted-MLE term is exactly 0, LR = -2 l(p); no special casing needed.
    """
    hits = np.asarray(hits, dtype=int)
    n, x = hits.size, int(hits.sum())
    lr = max(0.0, float(-2.0 * (_bern_loglik(n, x, p) - _bern_loglik(n, x, x / n))))
    return {"n": n, "exceptions": x, "expected": n * p, "rate": x / n, "target": p,
            "LR_uc": lr, "p_uc": float(stats.chi2.sf(lr, 1))}


def transition_counts(hits) -> tuple[int, int, int, int]:
    """(n00, n01, n10, n11): n_ij = number of days with state i followed by state j."""
    h = np.asarray(hits, dtype=int)
    a, b = h[:-1], h[1:]
    return (int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum()),
            int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum()))


def christoffersen_ind(hits) -> dict:
    """Christoffersen (1998) independence LR test (first-order Markov chain), chi2(1).

    pi01 = n01 / (n00 + n01), pi11 = n11 / (n10 + n11), pi = (n01 + n11) / (n00 + n01 + n10 + n11).
    LR_ind = -2 [ l(pi; pooled) - l(pi01, pi11) ].
    A transition probability whose conditioning state never occurs (e.g. pi11 with no hits) has zero counts
    and contributes 0. If there are no hits after the first day (n01 + n11 = 0) or no non-hit days, the
    statistic is 0 and the test is flagged as not testable.
    """
    n00, n01, n10, n11 = transition_counts(hits)
    tot = n00 + n01 + n10 + n11
    pi = (n01 + n11) / tot
    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    ll1 = (_bern_loglik(n00 + n01, n01, pi01) + _bern_loglik(n10 + n11, n11, pi11))
    ll0 = _bern_loglik(tot, n01 + n11, pi)
    lr = max(0.0, float(-2.0 * (ll0 - ll1)))
    testable = (n01 + n11) > 0 and (n00 + n10) > 0
    return {"n00": n00, "n01": n01, "n10": n10, "n11": n11, "pi01": pi01, "pi11": pi11,
            "LR_ind": lr, "p_ind": float(stats.chi2.sf(lr, 1)), "ind_testable": bool(testable)}


def conditional_coverage(hits, p: float) -> dict:
    """Christoffersen conditional coverage: LR_cc = LR_uc + LR_ind ~ chi2(2).

    (LR_uc uses all n days, LR_ind the n - 1 transitions; this is the standard textbook combination.)
    """
    uc, ind = kupiec_uc(hits, p), christoffersen_ind(hits)
    lr = uc["LR_uc"] + ind["LR_ind"]
    return {**uc, **ind, "LR_cc": lr, "p_cc": float(stats.chi2.sf(lr, 2))}


def tick_loss(returns, var, p: float) -> np.ndarray:
    """Quantile (pinball) loss of the p-quantile forecast -VaR for returns r: (p - 1[r < q]) (r - q).

    It is a consistent scoring function for the quantile, so mean differences between models are meaningful.
    """
    r = np.asarray(returns, dtype=float)
    q = -np.asarray(var, dtype=float)
    return (p - (r < q)) * (r - q)


def es_residual_bootstrap(returns, var, es, sigma, n_boot: int = 10000, seed: int = 0,
                          min_exceedances: int = 5) -> dict:
    """McNeil and Frey (2000) ES test on standardised exceedance residuals.

    On exception days (loss L = -r > VaR) the residual is e = (L - ES) / sigma, sigma = sqrt(h).
    If ES is right, E[e] = 0 (the expected loss beyond VaR equals ES). H1: E[e] > 0, the ES is too small.
    t = mean(e) / (sd(e) / sqrt(k)). The null distribution comes from an i.i.d. bootstrap of the residuals
    re-centred to mean zero (k draws with replacement, B replications). Exceedance residuals are treated as
    i.i.d. - they are standardised, and exceptions are sparse - which is an assumption, not a test.
    p_one_sided = (1 + #{t* >= t}) / (B + 1); two-sided uses |t*|. With fewer than `min_exceedances`
    exceptions (or zero spread) the test is not run and NaN is returned with a reason.
    """
    r, v, e_, s = (np.asarray(x, dtype=float) for x in (returns, var, es, sigma))
    loss = -r
    hit = loss > v
    k = int(hit.sum())
    out = {"n_exceed": k, "mean_realised_tail_loss": float(loss[hit].mean()) if k else np.nan,
           "mean_predicted_es_on_exceed": float(e_[hit].mean()) if k else np.nan, "es_t_stat": np.nan,
           "es_mean_resid": np.nan, "p_es_one_sided": np.nan, "p_es_two_sided": np.nan, "es_note": ""}
    if k < min_exceedances:
        out["es_note"] = f"fewer than {min_exceedances} exceptions: ES test not run"
        return out
    resid = (loss[hit] - e_[hit]) / s[hit]
    sd = resid.std(ddof=1)
    out["es_mean_resid"] = float(resid.mean())
    if sd == 0:
        out["es_note"] = "zero spread of residuals: test not run"
        return out
    t_obs = resid.mean() / (sd / np.sqrt(k))
    centred = resid - resid.mean()
    rng = np.random.default_rng(seed)
    draws = centred[rng.integers(0, k, size=(n_boot, k))]
    sd_b = draws.std(axis=1, ddof=1)
    t_b = np.where(sd_b > 0, draws.mean(axis=1) / (np.where(sd_b > 0, sd_b, 1) / np.sqrt(k)), 0.0)
    out.update({"es_t_stat": float(t_obs),
                "p_es_one_sided": float((1 + (t_b >= t_obs).sum()) / (n_boot + 1)),
                "p_es_two_sided": float((1 + (np.abs(t_b) >= abs(t_obs)).sum()) / (n_boot + 1))})
    return out


def backtest_row(returns, var, es, sigma, p: float, n_boot: int = 10000, seed: int = 0,
                 min_exceedances: int = 5) -> dict:
    """VaR (Kupiec, Christoffersen, CC) and ES backtest results for one model / method / p."""
    hits = hit_sequence(returns, var)
    return {**conditional_coverage(hits, p),
            **es_residual_bootstrap(returns, var, es, sigma, n_boot, seed, min_exceedances),
            "mean_var": float(np.mean(var)), "mean_es": float(np.mean(es)),
            "mean_tick_loss": float(np.mean(tick_loss(returns, var, p)))}
