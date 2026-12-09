"""HAR and HAR-VIX models for four variance measures and three horizons (24 models).

Setup
-----
* Each model forecasts the mean of ITS OWN variance measure over the next h days.
  Baseline against VIX comparisons share the target, so they are scored on it directly.
* To rank models built on different measures, every forecast is also scored against a
  common target (the future mean of r2, or of Parkinson variance) after a constant
  rescaling fitted on TRAINING data only: mean(common target) / mean(own target).
* Fitted once on the training origins (config.yaml), then held fixed; scored on the test origins.
* One set of origin dates per horizon is shared by all 24 models and all targets.
"""
import numpy as np
import pandas as pd

from .data import ROOT, load_horizons, load_periods
from .estimators import variance_table
from .evaluation import dm_from_losses, loss_summary, losses
from .models.har import (HORIZONS, FLOOR, fit_har, har_components, har_target, hac_lags, implied_variance,
                         regressors, split_origins)

MEASURES = ["CC", "P", "GK", "RS"]
COMMON_TARGETS = ["CC", "P"]


def load_inputs(exclude_flash: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Daily variances and implied variance.

    exclude_flash: blank the three range estimates (not r2, whose close is fine) on the days flagged as
    erroneous-order days (5 Oct 2012). On that day the high-low range is about 100 times normal and a
    single observation then dominates the regressions. The raw data is not changed.
    """
    df = pd.read_csv(ROOT / "data" / "processed" / "merged_daily.csv", index_col="date", parse_dates=True)
    v = variance_table(df)
    if exclude_flash:
        v.loc[df.flag_flash_crash.astype(bool), ["P", "GK", "RS"]] = np.nan
    return v, implied_variance(df.vix_close)


def run(horizons=None, exclude_flash: bool = True) -> dict:
    horizons = tuple(horizons) if horizons else load_horizons()
    train_start, train_end, test_start = load_periods()
    v, iv = load_inputs(exclude_flash)
    comps = {m: har_components(v[m]) for m in MEASURES}

    coef_rows, model_rows, score_rows, common_rows, pair_rows, forecasts = [], [], [], [], [], {}
    samples = {}

    for h in horizons:
        targets = {m: har_target(v[m], h) for m in MEASURES}
        features = pd.concat({m: comps[m] for m in MEASURES}, axis=1)
        everything = pd.concat([features, pd.concat(targets, axis=1), iv.rename("iv")], axis=1)
        complete = everything.notna().all(axis=1)
        s = split_origins(v.index, complete, h, train_start, train_end, test_start)
        samples[h] = s

        fits, preds = {}, {}
        for m in MEASURES:
            for with_vix in (False, True):
                name = f"HAR-{m}-VIX" if with_vix else f"HAR-{m}"
                x = regressors(comps[m], iv if with_vix else None)
                fit = fit_har(name, m, h, x.loc[s.train], targets[m].loc[s.train], with_vix)
                fits[name] = fit
                raw = fit.raw_predict(x.loc[s.test])
                preds[name] = fit.predict(x.loc[s.test])

                for term, row in fit.table().iterrows():
                    coef_rows.append({"model": name, "measure": m, "vix": with_vix, "h": h, "term": term, **row})
                r = fit.result
                model_rows.append({"model": name, "measure": m, "vix": with_vix, "h": h, "train_obs": int(r.nobs),
                                   "hac_lags": fit.lags, "R2_in_sample": r.rsquared, "floor": fit.floor,
                                   "test_obs": len(s.test), "floored_forecasts": int((raw < fit.floor).sum())})

                own = loss_summary(preds[name], targets[m].loc[s.test])
                # floor check: negative forecasts, and QLIKE if only a tiny fixed floor were used
                own["negative_raw_forecasts"] = int((raw <= 0).sum())
                own["QLIKE_tiny_floor"] = loss_summary(raw.clip(lower=FLOOR), targets[m].loc[s.test])["QLIKE"]
                score_rows.append({"model": name, "measure": m, "vix": with_vix, "h": h, **own})

        forecasts[h] = pd.DataFrame(preds)

        # Common targets: rescale each forecast with a training-only constant
        for name, fit in fits.items():
            for tgt in COMMON_TARGETS:
                factor = targets[tgt].loc[s.train].mean() / targets[fit.measure].loc[s.train].mean()
                sc = loss_summary(preds[name] * factor, targets[tgt].loc[s.test])
                common_rows.append({"model": name, "measure": fit.measure, "vix": fit.with_vix, "h": h,
                                    "target": tgt, "rescale": factor, **sc})

        # Does adding VIX help? Same measure, same target, same dates.
        lags = hac_lags(len(s.test), h)
        for m in MEASURES:
            base, aug = f"HAR-{m}", f"HAR-{m}-VIX"
            x = targets[m].loc[s.test]
            lb, la = losses(preds[base], x), losses(preds[aug], x)
            row = {"measure": m, "h": h, "dm_lags": lags}
            for key, label in [("qlike", "QLIKE"), ("sq", "SqErr"), ("abs", "AbsErr")]:
                row[f"DM_{label}"] = dm_from_losses(la[key], lb[key], lags)
            sb, sa = loss_summary(preds[base], x), loss_summary(preds[aug], x)
            row.update({"RMSE_base": sb["RMSE_x1e4"], "RMSE_vix": sa["RMSE_x1e4"],
                        "RMSE_change_%": 100 * (sa["RMSE_x1e4"] / sb["RMSE_x1e4"] - 1),
                        "MAE_change_%": 100 * (sa["MAE_x1e4"] / sb["MAE_x1e4"] - 1),
                        "QLIKE_base": sb["QLIKE"], "QLIKE_vix": sa["QLIKE"],
                        "QLIKE_change": sa["QLIKE"] - sb["QLIKE"],
                        "gamma_t_HAC": fits[aug].table().loc["iv", "t"], "gamma_p_HAC": fits[aug].table().loc["iv", "p"]})
            pair_rows.append(row)

    coefs = pd.DataFrame(coef_rows)
    models = pd.DataFrame(model_rows)
    own = pd.DataFrame(score_rows)
    common = pd.DataFrame(common_rows)
    pairs = pd.DataFrame(pair_rows)

    tables = {
        "har_coefficients": coefs,
        "har_models": models,
        "har_scores_own_target": own,
        "har_scores_common_target": common,
        "har_vix_vs_baseline": pairs,
        "har_best_models": best_models(common),
        "har_gamma_sensitivity": gamma_sensitivity(v=v, iv=iv, comps=comps, samples=samples),
    }
    return {"tables": tables, "forecasts": forecasts, "samples": samples, "variances": v, "iv": iv}


def best_models(common: pd.DataFrame) -> pd.DataFrame:
    """Per horizon and common target: best baseline, best VIX model, and whether VIX helped its own baseline."""
    rows = []
    for (h, tgt), g in common.groupby(["h", "target"]):
        row = {"h": h, "target": tgt}
        for label, flag in [("baseline", False), ("with_VIX", True)]:
            sub = g[g.vix == flag].sort_values("QLIKE")
            row[f"best_{label}_QLIKE"] = sub.iloc[0].model
            row[f"best_{label}_QLIKE_value"] = sub.iloc[0].QLIKE
            sub = g[g.vix == flag].sort_values("RMSE_x1e4")
            row[f"best_{label}_RMSE"] = sub.iloc[0].model
            row[f"best_{label}_RMSE_value"] = sub.iloc[0].RMSE_x1e4
        base, aug = g[~g.vix].set_index("measure"), g[g.vix].set_index("measure")
        row["VIX_improves_QLIKE_in_n_of_4"] = int((aug.QLIKE < base.QLIKE.reindex(aug.index)).sum())
        row["VIX_improves_RMSE_in_n_of_4"] = int((aug.RMSE_x1e4 < base.RMSE_x1e4.reindex(aug.index)).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def gamma_sensitivity(v, iv, comps, samples) -> pd.DataFrame:
    """How the VIX coefficient's significance depends on the Newey-West lag (a check on the lag choice)."""
    import statsmodels.api as sm
    from .models.har import SCALE
    rows = []
    for h, s in samples.items():
        for m in MEASURES:
            y = (har_target(v[m], h).loc[s.train]) * SCALE
            x = sm.add_constant(regressors(comps[m], iv).loc[s.train] * SCALE)
            ols = sm.OLS(y, x)
            chosen = hac_lags(len(y), h)
            for label, lags in [("h-1", h - 1), ("chosen", chosen), ("2x chosen", 2 * chosen)]:
                res = ols.fit(cov_type="HAC", cov_kwds={"maxlags": lags})
                rows.append({"measure": m, "h": h, "lag_rule": label, "lags": lags, "gamma": res.params["iv"],
                             "t": res.tvalues["iv"], "p": res.pvalues["iv"]})
    return pd.DataFrame(rows)


def save(results: dict, suffix: str = "") -> None:
    for name, table in results["tables"].items():
        table.to_csv(ROOT / "results" / "tables" / f"06_{name}{suffix}.csv", index=False)
    if not suffix:
        for h, f in results["forecasts"].items():
            f.to_csv(ROOT / "data" / "processed" / f"har_forecasts_h{h}.csv")
