"""Research questions A-D: HAR / HAR-VIX against GARCH(1,1), EWMA and HV-20, by horizon and by regime.

A  Do range-HAR and VIX-based models beat GARCH(1,1), EWMA and HV-20 out of sample?
B  Is VIX's value horizon-dependent?
C  Does VIX carry information beyond a realised-variance proxy, GARCH and HAR?
D  Do the rankings survive regime changes (calm periods against Feb-Jun 2020)?

Design
------
* Target (the realised-variance proxy): the mean of r2 over the NEXT h trading days, h = 1, 5, 22.
  There is no intraday data, so r2 is the only target that GARCH, EWMA and HV-20 forecast natively.
  A second target (mean Parkinson variance) is used as a robustness check.
* Every model is a forecast made at the close of origin day t for days t+1 ... t+h:
    GARCH   manual MLE on the training sample, fixed parameters, multi-step forecast
            E[s2_{t+k}] = LR + (a+b)^(k-1) (s2_{t+1} - LR), averaged over k = 1..h
    EWMA    lambda = 0.94, flat forecast (the EWMA forecast does not mean-revert)
    HV20    mean of r2 over the last 20 days, flat
    VIX-only  c * IV_t with c = training mean(target) / training mean(IV)   (no regression, one constant)
    HAR / HAR-VIX  the 8 models (4 measures x with/without VIX) from run_har, rescaled to the r2 target with the training-only constant
* All 12 models are scored on exactly the same test origins and the same target.
* Parameters and rescaling constants use training data only (config.yaml); nothing here is tuned on the test sample.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from .data import ROOT, load_horizons, load_periods, load_series
from .evaluation import dm_from_losses, loss_summary, losses
from .mcs import model_confidence_set
from .models.baselines import ewma
from .models.garch import fit_garch
from .models.har import SCALE, fit_har, har_components, har_target, hac_lags, regressors
from .run_har import MEASURES, run as run_har

BENCHMARKS = ["GARCH", "EWMA", "HV20"]
TARGETS = ["CC", "P"]
CRASH = ("2020-02-01", "2020-06-30")
AFTERMATH_END = "2020-12-31"
GROUPS = ["calm", "crash (Feb-Jun 2020)", "aftermath (Jul-Dec 2020)"]
ROLLING_WINDOW = 252
ROLLING_MODELS = ["EWMA", "HV20", "VIX-only", "HAR-CC", "HAR-CC-VIX", "HAR-P-VIX"]


def family(name: str) -> str:
    if name in BENCHMARKS:
        return "benchmark"
    if name == "VIX-only":
        return "VIX only"
    return "HAR-VIX" if name.endswith("VIX") else "HAR"


def garch_forecast(fit, sigma2: pd.Series, h: int) -> pd.Series:
    """Mean of the GARCH variance forecasts for t+1 ... t+h, made at the close of t."""
    p, lr = fit.persistence, fit.long_run_variance
    s1 = sigma2.shift(-1)                                   # sigma^2 of the next day, known at t
    return lr + (s1 - lr) * (1 - p**h) / (h * (1 - p))


def build(horizons=None) -> dict:
    """All forecasts (12 models) and targets on common origins, for each horizon."""
    horizons = tuple(horizons) if horizons else load_horizons()
    train_start, train_end, _ = load_periods()
    har = run_har(horizons)
    v, iv, samples = har["variances"], har["iv"], har["samples"]
    data = load_series()

    fit = fit_garch(data.r.loc[train_start:train_end])
    sigma2 = fit.filter(data.r.loc[train_start:])
    e = ewma(data.r2, 0.94).shift(-1).reindex(v.index)       # forecast for t+1 made at the close of t
    hv20 = v["CC"].rolling(20).mean()                        # missing days are not treated as zero

    out = {}
    for h in horizons:
        s = samples[h]
        targets = {m: har_target(v[m], h) for m in MEASURES}
        g = garch_forecast(fit, sigma2, h).reindex(v.index)
        raw = pd.DataFrame({"GARCH": g, "EWMA": e, "HV20": hv20})
        own = {"GARCH": "CC", "EWMA": "CC", "HV20": "CC"}
        c = targets["CC"].loc[s.train].mean() / iv.loc[s.train].mean()
        raw["VIX-only"], own["VIX-only"] = c * iv, "CC"
        for name in har["forecasts"][h].columns:
            raw[name] = har["forecasts"][h][name].reindex(v.index)
            own[name] = name.split("-")[1]
        raw = raw.loc[s.test]
        if raw.isna().any().any():
            raise ValueError(f"missing forecasts on test origins at h={h}: {raw.isna().sum().to_dict()}")

        def on_target(tgt):
            factors = {m: targets[tgt].loc[s.train].mean() / targets[m].loc[s.train].mean() for m in MEASURES}
            return raw * pd.Series({k: factors[own[k]] for k in raw.columns})

        out[h] = {"origins": s.test, "train": s.train, "targets": targets, "own": own,
                  "forecasts": {t: on_target(t) for t in TARGETS}, "raw": raw, "garch_fit": fit,
                  "garch_all": garch_forecast(fit, sigma2, h).reindex(v.index)}
    return {"by_h": out, "har": har, "v": v, "iv": iv, "fit": fit, "sigma2": sigma2}


# ---------------------------------------------------------------- A, B: scores, ratios, DM, MCS

def score_tables(built) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for h, d in built["by_h"].items():
        for tgt in TARGETS:
            y, f = d["targets"][tgt].loc[d["origins"]], d["forecasts"][tgt]
            sc = pd.DataFrame({m: loss_summary(f[m], y) for m in f}).T
            sc["MSE_x1e8"] = sc.RMSE_x1e4**2
            g = sc.loc["GARCH"]
            sc["MSE_ratio_vs_GARCH"] = sc.MSE_x1e8 / g.MSE_x1e8
            sc["MAE_ratio_vs_GARCH"] = sc.MAE_x1e4 / g.MAE_x1e4
            sc["QLIKE_minus_GARCH"] = sc.QLIKE - g.QLIKE
            sc["rank_QLIKE"] = sc.QLIKE.rank().astype(int)
            sc["rank_MSE"] = sc.MSE_x1e8.rank().astype(int)
            sc.insert(0, "family", [family(m) for m in sc.index])
            sc.insert(0, "target", tgt)
            sc.insert(0, "h", h)
            rows.append(sc.rename_axis("model").reset_index())
    scores = pd.concat(rows, ignore_index=True)
    best = (scores[scores.target == "CC"].sort_values(["h", "QLIKE"]).groupby("h").head(3)
            [["h", "model", "family", "QLIKE", "RMSE_x1e4", "rank_QLIKE", "rank_MSE"]])
    return scores, best


def dm_table(built) -> pd.DataFrame:
    rows = []
    for h, d in built["by_h"].items():
        y = d["targets"]["CC"].loc[d["origins"]]
        f = d["forecasts"]["CC"]
        loss = {m: losses(f[m], y) for m in f}
        lags = hac_lags(len(y), h)
        for bench in BENCHMARKS:
            for m in f:
                if m == bench:
                    continue
                row = {"h": h, "challenger": m, "family": family(m), "benchmark": bench, "dm_lags": lags}
                for key, label in [("qlike", "QLIKE"), ("sq", "SqErr")]:
                    stat = dm_from_losses(loss[m][key], loss[bench][key], lags)
                    row[f"DM_{label}"] = stat
                    row[f"p_{label}"] = 2 * (1 - stats.norm.cdf(abs(stat)))
                rows.append(row)
    return pd.DataFrame(rows)


def mcs_tables(built, alpha=0.10, n_boot=2000) -> pd.DataFrame:
    rows = []
    for h, d in built["by_h"].items():
        y = d["targets"]["CC"].loc[d["origins"]]
        f = d["forecasts"]["CC"]
        loss = {m: losses(f[m], y) for m in f}
        block = max(10, 2 * h)
        for key, label in [("qlike", "QLIKE"), ("sq", "SqErr")]:
            frame = pd.DataFrame({m: loss[m][key] for m in f})
            t = model_confidence_set(frame, alpha=alpha, block=block, n_boot=n_boot, seed=h)
            t = t.rename_axis("model").reset_index().assign(h=h, loss=label, block=block, n=len(frame))
            rows.append(t)
    out = pd.concat(rows, ignore_index=True)
    out.insert(2, "family", [family(m) for m in out.model])
    return out


# ---------------------------------------------------------------- C: encompassing regressions

def encompassing(built) -> dict:
    """RV = a + b1 GARCH + b2 HAR + b3 IV + e, Newey-West errors, with RV = mean r2 over the next h days.

    HAR is the HAR-CC forecast (same measure and target, no rescaling). IV = (VIX/100)^2 / 252 so that all three
    regressors are daily variances. Run twice: on the training origins (in-sample fits) and on the test
    origins (the out-of-sample forecasts used everywhere else). All variables are multiplied by 1e4.
    """
    train_start, train_end, _ = load_periods()
    v, iv = built["v"], built["iv"]
    comps = har_components(v["CC"])
    coef_rows, fit_rows, corr_rows, drop_rows = [], [], [], []
    for h, d in built["by_h"].items():
        y_all = d["targets"]["CC"]
        x_har = regressors(comps, None)
        har_fit = fit_har("HAR-CC", "CC", h, x_har.loc[d["train"]], y_all.loc[d["train"]], False)
        har_test = built["har"]["forecasts"][h]["HAR-CC"].loc[d["origins"]]
        assert np.allclose(har_fit.predict(x_har.loc[d["origins"]]), har_test), "HAR-CC refit differs from run_har"
        sets = {"train (in-sample)": (d["train"], har_fit.predict(x_har.loc[d["train"]])),
                "test (out-of-sample)": (d["origins"], har_test)}
        for label, (idx, har_f) in sets.items():
            x = pd.DataFrame({"GARCH": d["garch_all"].loc[idx], "HAR": har_f, "VIX2": iv.loc[idx]}) * SCALE
            y = y_all.loc[idx] * SCALE
            lags = hac_lags(len(y), h)
            full = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
            for term in full.params.index:
                coef_rows.append({"h": h, "sample": label, "term": term, "coef": full.params[term],
                                  "hac_se": full.bse[term], "t": full.tvalues[term], "p": full.pvalues[term]})
            fit_rows.append({"h": h, "sample": label, "n": int(full.nobs), "hac_lags": lags, "R2": full.rsquared,
                             "b1+b2+b3": full.params[["GARCH", "HAR", "VIX2"]].sum()})
            c = x.corr()
            for a in c.index:
                for b in c.columns:
                    if a < b:
                        corr_rows.append({"h": h, "sample": label, "pair": f"{a} / {b}", "correlation": c.loc[a, b]})
            for drop in ["GARCH", "HAR", "VIX2"]:
                keep = [k for k in x.columns if k != drop]
                red = sm.OLS(y, sm.add_constant(x[keep])).fit()
                drop_rows.append({"h": h, "sample": label, "dropped": drop, "R2_full": full.rsquared,
                                  "R2_without": red.rsquared, "R2_loss": full.rsquared - red.rsquared,
                                  "t_of_dropped": full.tvalues[drop]})
    return {"enc_coefficients": pd.DataFrame(coef_rows), "enc_fit": pd.DataFrame(fit_rows),
            "enc_correlations": pd.DataFrame(corr_rows), "enc_drop_one": pd.DataFrame(drop_rows)}


# ---------------------------------------------------------------- D: regimes

def regime_groups(index: pd.DatetimeIndex, origins: pd.DatetimeIndex, h: int) -> pd.Series:
    """Label every test origin: calm, crash, aftermath, or (dropped) transition.

    A calm origin must have its whole target window outside the crash and aftermath period, so origins
    in the h days before 1 Feb 2020, whose targets already contain crash days, are left out.
    """
    pos = pd.Series(np.arange(len(index)), index=index)
    lo = pos[CRASH[0]:].iloc[0]
    hi = pos[:CRASH[1]].iloc[-1]
    aft = pos[:AFTERMATH_END].iloc[-1]
    p = pos.loc[origins]
    label = pd.Series("transition", index=origins)
    label[(p + h < lo) | (p > aft)] = GROUPS[0]
    label[(p >= lo) & (p <= hi)] = GROUPS[1]
    label[(p > hi) & (p <= aft)] = GROUPS[2]
    return label


def regime_tables(built, n_boot=2000) -> dict:
    v = built["v"]
    score_rows, stab_rows, dm_rows, mcs_rows, roll_rows, count_rows = [], [], [], [], [], []
    for h, d in built["by_h"].items():
        y = d["targets"]["CC"].loc[d["origins"]]
        f = d["forecasts"]["CC"]
        loss = {m: losses(f[m], y) for m in f}
        labels = regime_groups(v.index, d["origins"], h)
        ranks = {}
        for grp in GROUPS:
            idx = labels.index[labels == grp]
            n = len(idx)
            count_rows.append({"h": h, "group": grp, "origins": n, "approx_independent_windows": n / h})
            sc = pd.DataFrame({m: loss_summary(f.loc[idx, m], y.loc[idx]) for m in f}).T
            sc["MSE_x1e8"] = sc.RMSE_x1e4**2
            sc["MSE_ratio_vs_GARCH"] = sc.MSE_x1e8 / sc.loc["GARCH", "MSE_x1e8"]
            sc["QLIKE_minus_GARCH"] = sc.QLIKE - sc.loc["GARCH", "QLIKE"]
            sc["rank_QLIKE"] = sc.QLIKE.rank().astype(int)
            sc["rank_MSE"] = sc.MSE_x1e8.rank().astype(int)
            ranks[grp] = sc[["rank_QLIKE", "rank_MSE"]]
            sc.insert(0, "family", [family(m) for m in sc.index])
            sc.insert(0, "group", grp)
            sc.insert(0, "h", h)
            score_rows.append(sc.rename_axis("model").reset_index())

            lags = min(hac_lags(n, h), max(1, n // 4))      # capped: a short sample cannot support long lags
            for m in f:
                if m == "GARCH":
                    continue
                row = {"h": h, "group": grp, "model": m, "family": family(m), "origins": n, "dm_lags": lags}
                for key, label in [("qlike", "QLIKE"), ("sq", "SqErr")]:
                    stat = dm_from_losses(loss[m][key].loc[idx], loss["GARCH"][key].loc[idx], lags)
                    row[f"DM_{label}_vs_GARCH"] = stat
                    row[f"p_{label}"] = 2 * (1 - stats.norm.cdf(abs(stat)))
                dm_rows.append(row)

            frame = pd.DataFrame({m: loss[m]["qlike"].loc[idx] for m in f})
            t = model_confidence_set(frame, alpha=0.10, block=max(2, min(max(10, 2 * h), n // 4)),
                                     n_boot=n_boot, seed=100 + h)
            mcs_rows.append(t.rename_axis("model").reset_index().assign(h=h, group=grp, n=n))

        for ref in GROUPS[1:]:
            for key in ["rank_QLIKE", "rank_MSE"]:
                tau = stats.kendalltau(ranks[GROUPS[0]][key], ranks[ref].loc[ranks[GROUPS[0]].index, key])
                rho = stats.spearmanr(ranks[GROUPS[0]][key], ranks[ref].loc[ranks[GROUPS[0]].index, key])
                stab_rows.append({"h": h, "calm_vs": ref, "ranking_by": key.replace("rank_", ""),
                                  "kendall_tau": tau.statistic, "spearman_rho": rho.statistic,
                                  "best_in_calm": ranks[GROUPS[0]][key].idxmin(), "best_in_other": ranks[ref][key].idxmin()})

        # rolling one-year relative loss, on the full test sample
        for m in ROLLING_MODELS:
            for key, label in [("sq", "mse_ratio"), ("qlike", "qlike_diff")]:
                a = loss[m][key].rolling(ROLLING_WINDOW).mean()
                b = loss["GARCH"][key].rolling(ROLLING_WINDOW).mean()
                rel = a / b if key == "sq" else a - b
                roll_rows.append(pd.DataFrame({"date": rel.index, "h": h, "model": m, "measure": label,
                                               "value": rel.to_numpy()}).dropna())
    mcs = pd.concat(mcs_rows, ignore_index=True)
    mcs.insert(2, "family", [family(m) for m in mcs.model])
    return {"reg_scores": pd.concat(score_rows, ignore_index=True), "reg_rank_stability": pd.DataFrame(stab_rows),
            "reg_dm_vs_garch": pd.DataFrame(dm_rows), "reg_mcs_qlike": mcs,
            "reg_rolling": pd.concat(roll_rows, ignore_index=True), "reg_group_sizes": pd.DataFrame(count_rows)}


def run(n_boot=2000) -> dict:
    built = build()
    scores, best = score_tables(built)
    tables = {"cmp_scores": scores, "cmp_top3": best, "cmp_dm": dm_table(built),
              "cmp_mcs": mcs_tables(built, n_boot=n_boot),
              **encompassing(built), **regime_tables(built, n_boot=n_boot),
              "cmp_garch_params": pd.DataFrame({"omega": [built["fit"].omega], "alpha": [built["fit"].alpha],
                                                "beta": [built["fit"].beta],
                                                "persistence": [built["fit"].persistence]})}
    return {"built": built, "tables": tables}


def save(results: dict) -> None:
    for name, table in results["tables"].items():
        table.to_csv(ROOT / "results" / "tables" / f"07_{name}.csv", index=False)


def main() -> None:
    from . import plots_questions
    results = run()
    save(results)
    figs = plots_questions.make_all(results)
    for name, fig in figs.items():
        fig.savefig(ROOT / "results" / "figures" / f"07_{name}.png", dpi=150)
    print("saved", len(results["tables"]), "tables and", len(figs), "figures")


if __name__ == "__main__":
    main()
