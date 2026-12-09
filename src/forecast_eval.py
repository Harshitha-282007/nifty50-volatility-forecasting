"""Week 5 statistics: losses, evaluation dataset, Mincer-Zarnowitz, Diebold-Mariano (HLN), Clark-West, encompassing.

Notation. For an origin t and horizon h:
    f   the forecast (mean daily variance over t+1 ... t+h, made at the close of t)
    x   the realised-variance proxy over the same days (mean r2, or mean Parkinson variance)
All variables are variances in decimals (0.0001 = 1e-4). Regressions are run on variables multiplied by 1e4
(only to keep them well scaled); the intercept is then in units of 1e-4 and the slope has no units.

Overlap. With daily origins, the h-day targets of neighbouring origins share h - 1 days, so forecast errors and loss
differences are autocorrelated up to lag h - 1 by construction. Every standard error below is therefore
Newey-West (Bartlett kernel) with lag (h - 1) + floor(4 (T/100)^(2/9)) = src.models.har.hac_lags, never plain OLS.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .models.har import hac_lags

SCALE = 1e4
TARGET_COLS = ["target_r2", "target_pk"]


# ------------------------------------------------------------------------------------------ losses

def _checked(forecast, proxy):
    f, x = np.asarray(forecast, dtype=float), np.asarray(proxy, dtype=float)
    if f.shape != x.shape:
        raise ValueError("forecast and proxy must have the same length")
    if not np.isfinite(f).all() or (f <= 0).any():
        raise ValueError("forecasts must be finite and strictly positive (QLIKE is undefined otherwise)")
    if not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("the realised-variance proxy must be finite and strictly positive "
                         "(QLIKE contains ln(proxy / forecast); exclude such origins explicitly)")
    return f, x


def qlike(forecast, proxy):
    """QLIKE = x/f - ln(x/f) - 1 (zero when f = x, never negative). Raises rather than hiding bad inputs.

    This is the normalised form of ln f + x/f: the two differ by a term that depends only on x, so
    every comparison between models (differences, DM, MCS, ranks) is identical; only the level changes.
    """
    f, x = _checked(forecast, proxy)
    r = x / f
    out = r - np.log(r) - 1.0
    return pd.Series(out, index=forecast.index) if isinstance(forecast, pd.Series) else out


def squared_error(forecast, proxy):
    """MSE loss on variance, (x - f)^2. Raises on non-finite inputs."""
    f, x = np.asarray(forecast, dtype=float), np.asarray(proxy, dtype=float)
    if not (np.isfinite(f).all() and np.isfinite(x).all()):
        raise ValueError("non-finite forecast or proxy")
    out = (x - f) ** 2
    return pd.Series(out, index=forecast.index) if isinstance(forecast, pd.Series) else out


LOSSES = {"QLIKE": qlike, "MSE": squared_error}


# ------------------------------------------------------------------------- evaluation dataset

def forecast_columns(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if c not in TARGET_COLS]


def build_eval_dataset(table: pd.DataFrame, target: str = "target_r2", models=None):
    """Common evaluation sample from the Week 4 forecast table.

    `table` has index (origin, h); columns are the model forecasts and the proxy targets. An origin is
    kept for a horizon only if EVERY model has a valid forecast and the proxy is valid, so all models and
    all pairwise comparisons use identical dates. Returns (dataset, exclusions, checks):
        dataset     the kept rows (index (origin, h); model forecasts and a column `target`)
        exclusions  one row per (h, reason): how many origins were dropped and which dates
        checks      one row per (h, model): n, smallest forecast, mean forecast / mean target (a units check)
    """
    if not table.index.is_unique:
        dup = table.index[table.index.duplicated()][:3].tolist()
        raise ValueError(f"duplicate (origin, h) rows in the forecast table, e.g. {dup}")
    models = list(models) if models else forecast_columns(table)
    missing_cols = [m for m in models + [target] if m not in table.columns]
    if missing_cols:
        raise KeyError(f"not in the forecast table: {missing_cols}")

    kept, excl, checks = [], [], []
    for h, g in table[models + [target]].groupby(level="h"):
        g = g.droplevel("h")
        reasons = {
            "proxy not available (the h-day window extends beyond the data)": g[target].isna(),
            "forecast missing or not finite": ~np.isfinite(g[models]).all(axis=1) & g[target].notna(),
            "forecast <= 0": (g[models] <= 0).any(axis=1),
            "proxy <= 0 (QLIKE undefined)": (g[target] <= 0),
        }
        drop = pd.Series(False, index=g.index)
        for reason, mask in reasons.items():
            new = mask & ~drop                      # count each origin once, under the first reason that applies
            if new.any():
                excl.append({"h": h, "reason": reason, "n": int(new.sum()),
                             "origins": ", ".join(d.strftime("%Y-%m-%d") for d in g.index[new][:5])
                                        + (" ..." if new.sum() > 5 else "")})
            drop |= mask
        ok = g.loc[~drop]
        if ok.empty:
            raise ValueError(f"no valid origins left at h={h}")
        for m in models:
            checks.append({"h": h, "model": m, "n": len(ok), "min_forecast": ok[m].min(),
                           "mean_forecast_over_mean_proxy": ok[m].mean() / ok[target].mean(),
                           "n_nonpositive_forecasts": int((ok[m] <= 0).sum())})
        out = ok.rename(columns={target: "target"})
        out.index = pd.MultiIndex.from_arrays([out.index, [h] * len(out)], names=["origin", "h"])
        kept.append(out)
    dataset = pd.concat(kept).sort_index()
    exclusions = pd.DataFrame(excl, columns=["h", "reason", "n", "origins"])
    return dataset, exclusions, pd.DataFrame(checks)


# ------------------------------------------------------------------------------ loss tables

def loss_table(data_h: pd.DataFrame, benchmark: str = "GARCH") -> pd.DataFrame:
    """Mean QLIKE and MSE of every model at one horizon, ratios to the benchmark, and ranks.

    data_h: rows are origins of ONE horizon; columns are the model forecasts and `target`.
    Loss ratio = mean loss of the challenger / mean loss of the benchmark: below 1 the challenger is better.
    """
    models = [c for c in data_h.columns if c != "target"]
    rows = {m: {"n": len(data_h), "mean_qlike": qlike(data_h[m], data_h.target).mean(),
                "mean_mse": squared_error(data_h[m], data_h.target).mean()} for m in models}
    out = pd.DataFrame(rows).T
    out["n"] = out["n"].astype(int)
    out["qlike_ratio_vs_" + benchmark] = out.mean_qlike / out.loc[benchmark, "mean_qlike"]
    out["mse_ratio_vs_" + benchmark] = out.mean_mse / out.loc[benchmark, "mean_mse"]
    out["rank_qlike"] = out.mean_qlike.rank(method="min").astype(int)
    out["rank_mse"] = out.mean_mse.rank(method="min").astype(int)
    return out.sort_values("rank_qlike").rename_axis("model").reset_index()


# -------------------------------------------------------------------------------- HAC helpers

def long_run_variance(d, lags: int) -> float:
    """Newey-West (Bartlett kernel) long-run variance of the mean of d: s0 + 2 sum_k (1 - k/(L+1)) s_k."""
    e = np.asarray(d, dtype=float)
    e = e - e.mean()
    n = len(e)
    if lags < 0 or lags >= n:
        raise ValueError(f"lags must be between 0 and n - 1 (got {lags} for n = {n})")
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(s)


def _hln_factor(n: int, h: int) -> float:
    """Harvey-Leybourne-Newbold (1997) small-sample factor sqrt((n + 1 - 2h + h(h-1)/n) / n)."""
    inner = (n + 1 - 2 * h + h * (h - 1) / n) / n
    if inner <= 0:
        raise ValueError(f"sample too short for the HLN correction (n={n}, h={h})")
    return float(np.sqrt(inner))


# --------------------------------------------------------------------------- Diebold-Mariano

def dm_test(loss_challenger, loss_baseline, h: int, lags: int | None = None) -> dict:
    """Diebold-Mariano test with the HLN correction, H0: equal expected loss (two-sided).

    d_t = L_challenger,t - L_baseline,t. Negative mean d means the challenger is better.
    DM = mean(d) / sqrt(LRV / n), LRV = Newey-West variance with `lags` (default hac_lags(n, h) >= h - 1).
    DM* = DM x sqrt((n + 1 - 2h + h(h-1)/n) / n); p-value from Student t with n - 1 degrees of freedom.
    """
    d = pd.concat([loss_challenger, loss_baseline], axis=1).dropna()
    d = (d.iloc[:, 0] - d.iloc[:, 1]).to_numpy()
    n = len(d)
    lags = hac_lags(n, h) if lags is None else lags
    lrv = long_run_variance(d, lags)
    out = {"n": n, "h": h, "lags": lags, "mean_diff": d.mean(), "lrv": lrv}
    if lrv <= 0:
        return {**out, "se": np.nan, "dm": np.nan, "hln_factor": np.nan, "dm_hln": np.nan, "p_value": np.nan,
                "better": "undefined (zero variance of the loss difference)"}
    se = np.sqrt(lrv / n)
    dm = d.mean() / se
    factor = _hln_factor(n, h)
    dm_hln = dm * factor
    return {**out, "se": se, "dm": dm, "hln_factor": factor, "dm_hln": dm_hln,
            "p_value": float(2 * stats.t.sf(abs(dm_hln), n - 1)),
            "better": "challenger" if d.mean() < 0 else "baseline"}


# ------------------------------------------------------------------------ Mincer-Zarnowitz

def mincer_zarnowitz(forecast, proxy, h: int, lags: int | None = None, alpha: float = 0.05) -> dict:
    """x = a + b f + e with Newey-West errors. H0 (calibration): a = 0 and b = 1 (Wald, chi-square with 2 df).

    a is in units of 1e-4 (variables are scaled by 1e4); b has no units. R2 is reported but, with a one-day
    squared return as proxy, it is bounded far below 1 even for a perfect forecast: it is not a verdict on quality.
    """
    d = pd.concat([pd.Series(forecast), pd.Series(proxy)], axis=1).dropna() * SCALE
    n = len(d)
    lags = hac_lags(n, h) if lags is None else lags
    res = sm.OLS(d.iloc[:, 1], sm.add_constant(d.iloc[:, 0].rename("f"))).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags})
    a, b = res.params["const"], res.params["f"]
    ci = res.conf_int(alpha)
    diff = np.array([a - 0.0, b - 1.0])
    cov = res.cov_params().to_numpy()
    wald = float(diff @ np.linalg.solve(cov, diff))
    return {"n": n, "h": h, "lags": lags, "a_1e4": a, "a_se": res.bse["const"], "a_p": res.pvalues["const"],
            "a_ci_low": ci.loc["const", 0], "a_ci_high": ci.loc["const", 1],
            "b": b, "b_se": res.bse["f"], "b_p_zero": res.pvalues["f"],
            "b_p_one": float(2 * stats.norm.sf(abs((b - 1) / res.bse["f"]))),
            "b_ci_low": ci.loc["f", 0], "b_ci_high": ci.loc["f", 1],
            "joint_wald": wald, "joint_p": float(stats.chi2.sf(wald, 2)), "r2": res.rsquared}


def calibration_label(row, alpha: float = 0.05) -> str:
    """Plain-language reading of one Mincer-Zarnowitz row."""
    if row["joint_p"] >= alpha:
        return "calibration not rejected (a = 0, b = 1)"
    parts = []
    if row["b_ci_low"] > 1:
        parts.append("b > 1: forecasts move too little relative to outcomes")
    elif row["b_ci_high"] < 1:
        parts.append("b < 1: forecasts move more than outcomes justify")
    if row["a_ci_low"] > 0:
        parts.append("a > 0: low forecasts are too low")
    elif row["a_ci_high"] < 0:
        parts.append("a < 0: low forecasts are too high")
    return "; ".join(parts) or "joint test rejects; neither coefficient alone differs from its null"


# ------------------------------------------------------------------------------ Clark-West

def nested_terms(fit_log: pd.DataFrame, restricted: str, larger: str, h: int) -> list[str]:
    """Regressors that `larger` adds to `restricted`, read from the Week 4 fit log. Raises if not nested.

    Nested means: same estimation (linear regression on the same target) and every term of the restricted
    model is also in the larger one, plus at least one extra term. The terms are the coefficient columns
    (`const_h5`, `d_h5`, ...) that are filled in for the model in the fit log.
    """
    def terms(model):
        g = fit_log[fit_log.model == model]
        if g.empty:
            raise ValueError(f"{model} is not in the fit log")
        return {c[: -len(f"_h{h}")] for c in g.columns
                if c.endswith(f"_h{h}") and not c.startswith("floor") and g[c].notna().all()}

    small, big = terms(restricted), terms(larger)
    if not small or not small <= big or small == big:
        raise ValueError(f"{restricted} is not nested in {larger} (terms {sorted(small)} vs {sorted(big)})")
    return sorted(big - small)


def clark_west(y, f_restricted, f_larger, h: int, lags: int | None = None) -> dict:
    """Clark-West (2007) MSPE-adjusted test for nested forecasts. SQUARED ERROR only.

    H0: the extra regressors of the larger model have zero population coefficients (equal MSPE).
    H1: the larger model forecasts better (lower MSPE). One-sided, reject for a large positive statistic.
    f_t = e_restricted^2 - [ e_larger^2 - (f_restricted - f_larger)^2 ]. Under H0 the larger model adds noise by
    estimating parameters that are truly zero, which inflates its MSPE; the last term removes that noise.
    t = mean(f) / sqrt(LRV/n) with a Newey-West variance; p-value from the standard normal (upper tail).
    """
    d = pd.concat([pd.Series(y), pd.Series(f_restricted), pd.Series(f_larger)], axis=1).dropna()
    yv, f1, f2 = (d.iloc[:, i].to_numpy() for i in range(3))
    adj = (yv - f1) ** 2 - ((yv - f2) ** 2 - (f1 - f2) ** 2)
    n = len(adj)
    lags = hac_lags(n, h) if lags is None else lags
    lrv = long_run_variance(adj, lags)
    t = adj.mean() / np.sqrt(lrv / n) if lrv > 0 else np.nan
    return {"n": n, "h": h, "lags": lags, "mspe_restricted": np.mean((yv - f1) ** 2),
            "mspe_larger": np.mean((yv - f2) ** 2), "mean_adjustment": np.mean((f1 - f2) ** 2),
            "mean_adjusted_diff": adj.mean(), "cw_t": t, "p_value_one_sided": float(stats.norm.sf(t))}


# ------------------------------------------------------------------------- encompassing

def encompassing(proxy, forecasts: pd.DataFrame, h: int, lags: int | None = None, alpha: float = 0.05):
    """x = a + sum_j b_j f_j + e with Newey-West errors. Returns (coefficients, fit summary, diagnostics).

    A forecast with b_j significantly different from zero, conditional on the others, carries information
    the others do not. Forecasts that are highly correlated make individual b_j imprecise (see the VIF).
    """
    d = pd.concat([pd.Series(proxy, name="proxy"), forecasts], axis=1).dropna() * SCALE
    n = len(d)
    lags = hac_lags(n, h) if lags is None else lags
    X = sm.add_constant(d[forecasts.columns])
    res = sm.OLS(d["proxy"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    ci = res.conf_int(alpha)
    coefs = pd.DataFrame({"coef": res.params, "se": res.bse, "t": res.tvalues, "p": res.pvalues,
                          "ci_low": ci[0], "ci_high": ci[1]}).rename_axis("term").reset_index()
    fit = {"n": n, "h": h, "lags": lags, "r2": res.rsquared}
    vif = {c: variance_inflation_factor(X.to_numpy(), i) for i, c in enumerate(X.columns) if c != "const"}
    diag = pd.DataFrame({"vif": pd.Series(vif)}).join(d[forecasts.columns].corr().add_prefix("corr_"))
    return coefs, fit, diag.rename_axis("forecast").reset_index()
