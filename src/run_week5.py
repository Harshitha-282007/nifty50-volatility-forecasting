"""Week 5: forecast evaluation by horizon, on the Week 4 walk-forward forecast table.

    python -m src.run_week5

Reads  results/tables/08_forecast_table.csv and 08_fit_log.csv (nothing is re-estimated, the Week 4 outputs are
not modified) and config.yaml. Writes results/tables/09_*.csv, results/figures/09_loss_ratio_by_horizon.png and
results/week5_report.md. The only hand-written part of the report is results/week5_conclusions.md, which is
appended if it exists.

Sections (A-I of the Week 5 brief)
    A  evaluation dataset and validation        09_eval_dataset, 09_eval_exclusions, 09_eval_checks
    B  loss functions                           src.forecast_eval.qlike / squared_error
    C  loss comparison tables                   09_loss_comparison_h{h}, 09_loss_ratios
    D  Mincer-Zarnowitz                         09_mz_regressions
    E  Diebold-Mariano with HLN                 09_dm_tests, 09_dm_nonoverlap
    F  Clark-West (nested pairs only)           09_nested_check, 09_clark_west
    G  Model Confidence Set                     09_mcs
    H  encompassing regression                  09_encompassing, 09_encompassing_fit, 09_encompassing_diagnostics
    I  investigations                           09_loss_ratio_by_horizon.png, week5_report.md
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import forecast_eval as fe  # noqa: E402
from .data import ROOT, load_config  # noqa: E402
from .mcs import model_confidence_set  # noqa: E402
from .plots import ACTUAL, AQUA, BLUE, INK, ORANGE, STYLE  # noqa: E402
from .plots_har import PURPLE  # noqa: E402

TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
ALPHA_TEST = 0.05          # level of the DM, MZ, Clark-West and encompassing tests (MCS level comes from config)
ENC_NAMES = {"GARCH": "h_GARCH", "HAR-RV": "h_HAR", "VIX-only": "h_VIX"}

# Pairs considered for Clark-West. Only a pair that passes `nested_terms` (read from the fit log) is tested.
CW_CANDIDATES = [
    ("HAR-RV", "HAR-VIX", None),
    ("GARCH", "GJR-t", "different error distribution (normal vs Student t) and estimated by likelihood, not least "
                       "squares: the MSPE adjustment is derived for nested least-squares forecasts"),
    ("HAR-RV", "VIX-only", "VIX-only is not a regression (one constant times IV, constant from a ratio of means): "
                           "HAR-RV and VIX-only are not restrictions of each other"),
    ("VIX-only", "HAR-VIX", "VIX-only fixes the HAR coefficients at zero but estimates its constant by a ratio of "
                            "means and has no intercept, so it is not the HAR-VIX regression with a restriction"),
    ("EWMA", "HV20", "fixed rules with no estimated parameters; neither contains the other"),
    ("HV20", "HAR-RV", "HV20 is a fixed rule, not a restricted regression estimated on the same target"),
    ("COMB", "HAR-VIX", "COMB is an average of three different models; it is not a restriction of HAR-VIX"),
]


# ----------------------------------------------------------------------------------- computation

def run(table: pd.DataFrame, fit_log: pd.DataFrame, cfg: dict, n_boot: int | None = None) -> dict:
    mcs_cfg = cfg["tests"]["model_confidence_set"]
    benchmark = cfg["tests"]["diebold_mariano"]["benchmark"]
    n_boot = n_boot or mcs_cfg["n_boot"]
    dataset, exclusions, checks = fe.build_eval_dataset(table, target=cfg["primary_target"])
    models = [c for c in dataset.columns if c != "target"]
    horizons = sorted(dataset.index.get_level_values("h").unique())

    # share of forecasts that sit on the HAR floor (from the Week 4 fit log; a data-quality flag, not an exclusion)
    floor_rows = []
    for m in fit_log.model.unique():
        for h in horizons:
            col = f"floored_h{h}"
            if col in fit_log and fit_log.loc[fit_log.model == m, col].notna().any():
                n_floor = fit_log.loc[fit_log.model == m, col].sum()
                floor_rows.append({"h": h, "model": m, "n_floored": int(n_floor),
                                   "share_floored": n_floor / len(table.xs(h, level="h"))})
    floors = pd.DataFrame(floor_rows)

    loss_tables, mz, dm, dm_no, cw, nested, mcs, enc, enc_fit, enc_diag = {}, [], [], [], [], [], [], [], [], []
    for h in horizons:
        g = dataset.xs(h, level="h")
        loss_tables[h] = fe.loss_table(g, benchmark)
        q = pd.DataFrame({m: fe.qlike(g[m], g.target) for m in models})
        se = pd.DataFrame({m: fe.squared_error(g[m], g.target) for m in models})

        for m in models:                                                          # D. Mincer-Zarnowitz
            r = fe.mincer_zarnowitz(g[m], g.target, h, alpha=ALPHA_TEST)
            mz.append({"model": m, **r, "calibration": fe.calibration_label(r, ALPHA_TEST)})

        for loss_name, L in (("QLIKE", q), ("MSE", se)):                          # E. Diebold-Mariano
            for m in models:
                if m == benchmark:
                    continue
                r = fe.dm_test(L[m], L[benchmark], h)
                ratio = L[m].mean() / L[benchmark].mean()
                dm.append({"loss": loss_name, "challenger": m, "baseline": benchmark, **r, "loss_ratio": ratio,
                           "significant_5pct": bool(r["p_value"] < ALPHA_TEST)})
        sub = np.arange(0, len(g), h)                                             # non-overlapping origins
        for m in models:
            if m != benchmark:
                r = fe.dm_test(q[m].iloc[sub], q[benchmark].iloc[sub], h, lags=0)
                dm_no.append({"loss": "QLIKE", "challenger": m, "baseline": benchmark, **r,
                              "loss_ratio": q[m].iloc[sub].mean() / q[benchmark].iloc[sub].mean(),
                              "significant_5pct": bool(r["p_value"] < ALPHA_TEST)})

        for small, big, reason in CW_CANDIDATES:                                  # F. Clark-West
            if reason is None:
                added = fe.nested_terms(fit_log, small, big, h)                   # raises unless truly nested
                nested.append({"h": h, "restricted": small, "larger": big, "eligible": True,
                               "reason": f"{big} = {small} + {', '.join(added)}; same least-squares regression on the same target"})
                r = fe.clark_west(g.target, g[small], g[big], h)
                cw.append({"restricted": small, "larger": big, **r, "reject_5pct": bool(r["p_value_one_sided"] < ALPHA_TEST)})
            elif h == horizons[0]:
                nested.append({"h": "all", "restricted": small, "larger": big, "eligible": False, "reason": reason})

        for loss_name, L in (("QLIKE", q), ("MSE", se)):                          # G. MCS
            res = model_confidence_set(L, alpha=mcs_cfg["alpha"], block=max(10, 2 * h), n_boot=n_boot,
                                       seed=mcs_cfg["seed"])
            mcs.append(res.rename_axis("model").reset_index().assign(h=h, loss=loss_name, alpha=mcs_cfg["alpha"],
                                                                     block=max(10, 2 * h)))

        f = g[list(ENC_NAMES)].rename(columns=ENC_NAMES)                          # H. encompassing
        coefs, fit, diag = fe.encompassing(g.target, f, h, alpha=ALPHA_TEST)
        enc.append(coefs.assign(h=h))
        enc_fit.append(fit)
        enc_diag.append(diag.assign(h=h))

    mcs = pd.concat(mcs, ignore_index=True)
    return {"dataset": dataset, "exclusions": exclusions, "checks": checks, "floors": floors,
            "loss_tables": loss_tables, "mz": pd.DataFrame(mz), "dm": pd.DataFrame(dm),
            "dm_nonoverlap": pd.DataFrame(dm_no), "nested": pd.DataFrame(nested), "cw": pd.DataFrame(cw),
            "mcs": mcs, "enc": pd.concat(enc, ignore_index=True), "enc_fit": pd.DataFrame(enc_fit),
            "enc_diag": pd.concat(enc_diag, ignore_index=True), "models": models, "horizons": horizons,
            "benchmark": benchmark, "alpha_mcs": mcs_cfg["alpha"]}


def save(res: dict) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    res["dataset"].to_csv(TABLES / "09_eval_dataset.csv")
    res["exclusions"].to_csv(TABLES / "09_eval_exclusions.csv", index=False)
    pd.concat([res["checks"].merge(res["floors"], on=["h", "model"], how="left")]).to_csv(
        TABLES / "09_eval_checks.csv", index=False)
    for h, t in res["loss_tables"].items():
        t.to_csv(TABLES / f"09_loss_comparison_h{h}.csv", index=False)
    ratios = pd.concat([t.assign(h=h) for h, t in res["loss_tables"].items()])
    ratios[["h", "model", "mean_qlike", "mean_mse", f"qlike_ratio_vs_{res['benchmark']}",
            f"mse_ratio_vs_{res['benchmark']}", "rank_qlike", "rank_mse"]].to_csv(TABLES / "09_loss_ratios.csv", index=False)
    for key, name in (("mz", "mz_regressions"), ("dm", "dm_tests"), ("dm_nonoverlap", "dm_nonoverlap"),
                      ("nested", "nested_check"), ("cw", "clark_west"), ("mcs", "mcs"), ("enc", "encompassing"),
                      ("enc_fit", "encompassing_fit"), ("enc_diag", "encompassing_diagnostics")):
        res[key].to_csv(TABLES / f"09_{name}.csv", index=False)


# ---------------------------------------------------------------------------------------- figure

LINES = {"GJR-t": (BLUE, "o", "-"), "EWMA": (ACTUAL, "s", "-"), "HV20": (INK, "^", ":"), "VIX-only": (PURPLE, "D", "-"),
         "HAR-RV": (AQUA, "o", "--"), "HAR-VIX": (ORANGE, "o", "-"), "COMB": ("#c9a400", "*", "-")}


def loss_ratio_by_horizon(res: dict):
    """Investigation B: challenger / GARCH mean loss against the forecast horizon (below 1 = better than GARCH)."""
    ratios = pd.concat([t.assign(h=h) for h, t in res["loss_tables"].items()])
    bench = res["benchmark"]
    sig = res["dm"].set_index(["loss", "challenger", "h"]).significant_5pct
    xs = {h: i for i, h in enumerate(res["horizons"])}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
        for ax, (loss, col, label) in zip(axes, (("QLIKE", f"qlike_ratio_vs_{bench}", "QLIKE ratio to GARCH"),
                                                 ("MSE", f"mse_ratio_vs_{bench}", "MSE ratio to GARCH"))):
            for m, (colour, marker, style) in LINES.items():
                g = ratios[ratios.model == m].sort_values("h")
                x = [xs[h] for h in g.h]
                ax.plot(x, g[col], color=colour, ls=style, lw=1.8, marker=marker, ms=6, label=m)
                for xi, h, v in zip(x, g.h, g[col]):                              # ring = DM p < 0.05 vs GARCH
                    if sig.get((loss, m, h), False):
                        ax.plot(xi, v, marker="o", ms=13, mfc="none", mec=colour, mew=1.3)
            ax.axhline(1, color=INK, lw=1)
            ax.set_xticks(list(xs.values()), [f"h = {h}" for h in xs])
            ax.set_xlim(-0.3, len(xs) - 0.7)
            ax.set(ylabel=label, title=loss + (" (headline)" if loss == "QLIKE" else " (secondary)"))
        axes[0].legend(ncol=2, fontsize=9, loc="best")
        fig.suptitle("Loss relative to GARCH by forecast horizon: below 1 = better than GARCH; "
                     "a ring marks a Diebold-Mariano (HLN) difference at 5%", x=0.01, ha="left", fontsize=11)
        fig.text(0.01, 0.005, "HAR-VIX QLIKE is inflated by the forecast floor, used on 28% of origins at h = 1 and 14% at h = 5 "
                              "(a HAR specification problem, see LOG.md EXP-07).", fontsize=8.5, color=INK)
        fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    return fig


# ----------------------------------------------------------------------------------------- report

def _fmt(v, nd=4):
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ""
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.3e}"
        return f"{v:.{nd}f}"
    return str(v)


def md_table(df: pd.DataFrame, nd: int = 4) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.astype(object).iterrows():
        lines.append("| " + " | ".join(_fmt(r[c], nd) for c in cols) + " |")
    return "\n".join(lines)


def p_fmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def p_eq(p, name="p"):
    return f"{name}<0.001" if p < 0.001 else f"{name}={p:.3f}"


def headline(res: dict) -> pd.DataFrame:
    """One row per horizon: the best model by QLIKE and the evidence about it."""
    bench = res["benchmark"]
    rows = []
    for h in res["horizons"]:
        lt = res["loss_tables"][h]
        best = lt.iloc[0]
        m = best.model
        mcs = res["mcs"][(res["mcs"].h == h) & (res["mcs"].loss == "QLIKE")].set_index("model")
        in_set = mcs.index[mcs.in_set].tolist()
        dm = res["dm"][(res["dm"].h == h) & (res["dm"].loss == "QLIKE") & (res["dm"].challenger == m)]
        mz = res["mz"][(res["mz"].h == h) & (res["mz"].model == m)].iloc[0]
        e = res["enc"][(res["enc"].h == h) & (res["enc"].term == "h_VIX")].iloc[0]
        rows.append({
            "h": h, "best by QLIKE": m, f"QLIKE ratio vs {bench}": best[f"qlike_ratio_vs_{bench}"],
            "HLN-DM stat (p)": "n/a (is the benchmark)" if dm.empty else f"{dm.dm_hln.iloc[0]:.2f} ({p_fmt(dm.p_value.iloc[0])})",
            f"MCS {int(round(100 * (1 - res['alpha_mcs'])))}%": f"{m} {'in' if mcs.loc[m, 'in_set'] else 'out'} "
                                                                f"(p={mcs.loc[m, 'mcs_p']:.3f}); set of {len(in_set)}: {', '.join(in_set)}",
            "MZ calibration of best": f"a={mz.a_1e4:.2f}e-4, b={mz.b:.2f}, {p_eq(mz.joint_p, 'joint p')}: {mz.calibration}",
            "VIX adds information?": f"{'yes' if e.p < ALPHA_TEST else 'no'}: b3={e.coef:.2f}, {p_eq(e.p)}"})
    return pd.DataFrame(rows)


def investigation_a(res: dict) -> pd.DataFrame:
    """A: every VIX-related model against the three baselines, by horizon (ratios of mean losses)."""
    bench = res["benchmark"]
    rows = []
    baselines = [b for b in ("GARCH", "EWMA", "HV20") if b in res["models"]]
    for h in res["horizons"]:
        lt = res["loss_tables"][h].set_index("model")
        mcs = res["mcs"][(res["mcs"].h == h) & (res["mcs"].loss == "QLIKE")].set_index("model")
        for m in [m for m in ("VIX-only", "HAR-VIX", "COMB", "HAR-RV") if m in res["models"]]:
            dm = res["dm"][(res["dm"].h == h) & (res["dm"].loss == "QLIKE") & (res["dm"].challenger == m)].iloc[0]
            row = {"h": h, "model": m}
            for b in baselines:
                row[f"QLIKE / {b}"] = lt.loc[m, "mean_qlike"] / lt.loc[b, "mean_qlike"]
            for b in baselines:
                row[f"MSE / {b}"] = lt.loc[m, "mean_mse"] / lt.loc[b, "mean_mse"]
            row[f"DM p vs {bench} (QLIKE)"] = dm.p_value
            row["MCS (QLIKE)"] = "in" if mcs.loc[m, "in_set"] else "out"
            rows.append(row)
    return pd.DataFrame(rows)


def investigation_b(res: dict) -> pd.DataFrame:
    """B: how much VIX adds at each horizon, measured several ways."""
    rows = []
    for h in res["horizons"]:
        lt = res["loss_tables"][h].set_index("model")
        enc = res["enc"][(res["enc"].h == h) & (res["enc"].term == "h_VIX")].iloc[0]
        cw = res["cw"][res["cw"].h == h].iloc[0]
        mz = res["mz"][(res["mz"].h == h) & (res["mz"].model == "VIX-only")].iloc[0]
        rows.append({"h": h,
                     "VIX-only / GARCH QLIKE": lt.loc["VIX-only", "mean_qlike"] / lt.loc["GARCH", "mean_qlike"],
                     "VIX-only / GARCH MSE": lt.loc["VIX-only", "mean_mse"] / lt.loc["GARCH", "mean_mse"],
                     "HAR-VIX / HAR-RV QLIKE": lt.loc["HAR-VIX", "mean_qlike"] / lt.loc["HAR-RV", "mean_qlike"],
                     "HAR-VIX / HAR-RV MSE": lt.loc["HAR-VIX", "mean_mse"] / lt.loc["HAR-RV", "mean_mse"],
                     "Clark-West t (HAR-VIX vs HAR-RV)": cw.cw_t,
                     "encompassing t(b3)": enc.t, "encompassing b3": enc.coef,
                     "VIX-only MZ slope b": mz.b, "VIX-only MZ joint p": mz.joint_p})
    return pd.DataFrame(rows)


METHODS = """\
## Methods and assumptions

* **Data.** The Week 4 walk-forward table (`08_forecast_table.csv`): monthly re-estimation, expanding window, out-of-sample
  origins 2019-01-01 to 2026-12-04. Forecasts are the mean daily variance over t+1 ... t+h; the proxy is the mean of r2
  over the same days. Nothing was re-estimated and no model was added.
* **Common sample.** An origin is used for a horizon only if every model has a valid forecast and the proxy is valid, so
  all models and all pairwise tests use identical dates. Exclusions are listed in section 1.
* **QLIKE** = x/f - ln(x/f) - 1 (never negative, zero at f = x). Because the proxy is noisy, even the true variance
  scores about 1.27 at h = 1 when returns are normal (E[chi2 - ln chi2 - 1] with one degree of freedom), so ratios of
  mean QLIKE sit close to 1 even for clear differences; read the ratio together with the DM test. It differs from ln f + x/f only by a term that does not
  depend on the model, so every ranking, difference, DM test and MCS is identical to the unnormalised form. Ratios of
  means are meaningful because the loss is non-negative. **MSE** = (x - f)^2 on variances. Invalid inputs raise errors.
* **Overlap.** Targets of neighbouring daily origins share h - 1 days. Every standard error is Newey-West (Bartlett kernel)
  with lag (h - 1) + floor(4 (T/100)^(2/9)) (7, 11 and 28 lags at T about 1,950), never shorter than h - 1. The MCS bootstrap
  uses circular blocks of max(10, 2h) days. DM on QLIKE is repeated on every h-th origin (no overlap) as a check.
* **Diebold-Mariano.** d_t = L(challenger) - L(GARCH); H0: equal expected loss, two-sided. DM* = DM x sqrt((n+1-2h+h(h-1)/n)/n)
  (Harvey-Leybourne-Newbold), p-value from Student t with n - 1 degrees of freedom. A negative statistic favours the
  challenger. HLN was derived with a rectangular kernel at lag h - 1; the longer Bartlett bandwidth here follows the frozen
  Week 4 plan, so the correction is approximate.
* **Mincer-Zarnowitz.** x = a + b f + e, Newey-West errors, Wald chi-square(2) for H0: a = 0, b = 1. a is in units of 1e-4.
  The proxy is a noisy one-day squared return, so R2 is low even for a perfect forecast; it is not read as forecast quality.
  Because the forecasts are estimates, b < 1 is also what errors in the forecast alone would produce.
* **Clark-West.** Squared error only. H0: the extra regressors of the larger model have zero coefficients (equal MSPE);
  H1: the larger model has lower MSPE (one-sided; reject for a large positive statistic, normal p-value). Applied only to a
  pair that `nested_terms` confirms from the fit log; all other pairs are listed as ineligible with the reason. The HAR
  forecasts used are the floored forecasts that enter every other comparison.
* **MCS.** Hansen-Lunde-Nason T_max with a circular block bootstrap (2000 draws, fixed seed), run separately per horizon
  and loss over all models. A model is in the set if its MCS p-value is at least alpha. Membership means it could not be
  eliminated as inferior at that level; it does not show the members are equally good, and with a noisy proxy a large set
  mainly reflects low power.
* **Encompassing.** x = a + b1 h_GARCH + b2 h_HAR(HAR-RV) + b3 h_VIX(VIX-only) + e on the out-of-sample table, Newey-West
  errors. VIX-only is c_h x IV with c_h refitted monthly on training data, so h_VIX is IV up to that monthly constant.
  Highly correlated forecasts make individual coefficients imprecise; the VIF and correlations are reported.
* **Multiple testing.** The headline family is 6 or 7 challengers per horizon and loss; at the 5% level about one in three
  such families would contain a false positive by chance alone. No correction is applied here. Read isolated marginal
  p-values (for example 0.03 to 0.05) with that in mind; MCS controls for multiplicity internally.
* **Statistical significance is not economic significance.** A significant loss difference says the ranking is unlikely
  to be a sampling accident; it says nothing about the size of any benefit in a trading or risk setting (Week 6).
"""


def report(res: dict, conclusions: str | None) -> str:
    bench, hs = res["benchmark"], res["horizons"]
    out = ["# Week 5: forecast evaluation by horizon", "",
           "Generated by `python -m src.run_week5` from the Week 4 forecast table. Method in the last section; "
           "tables are in `results/tables/09_*.csv`.", ""]

    out += ["## Headline results (QLIKE, one row per horizon)", "", md_table(headline(res), 3), "",
            "Best = lowest mean QLIKE. The DM statistic compares that model with GARCH (negative = better than GARCH). "
            "MCS is on QLIKE. MZ calibration describes the best model's forecasts. "
            "VIX adds information = the VIX coefficient in the encompassing regression is significantly non-zero.", ""]

    out += ["## Investigation A: VIX-based models against the three baselines", "",
            "Ratios below 1 = the model beats that baseline (ratio of mean losses). The Week 4 table contains no "
            "range-based HAR models, so only the VIX-based models and HAR-RV can be assessed; none was added. COMB averages "
            "GJR-t, HAR-RV and HAR-VIX. HAR-VIX is floored on 28% (h=1) and 14% (h=5) of origins, which depresses its QLIKE.",
            "", md_table(investigation_a(res), 3), "",
            "## Investigation B: horizon dependence of VIX's value", "",
            "![loss ratio by horizon](figures/09_loss_ratio_by_horizon.png)", "",
            md_table(investigation_b(res), 3), ""]
    out += ["## 1. Evaluation dataset and validation", "",
            f"Models in the table: {', '.join(res['models'])}. Rows kept per horizon: "
            + ", ".join(f"h={h}: {int((res['dataset'].index.get_level_values('h') == h).sum())}" for h in hs) + ".", "",
            "Excluded origins (applied to all models at once):", "", md_table(res["exclusions"]), "",
            "The last h origins lose their target because the h-day window runs past the end of the data. The origin with a "
            "zero proxy is a day on which the Nifty close did not change, so r2 = 0 exactly and QLIKE (which contains "
            "ln(proxy/forecast)) is infinite for every model; it is dropped for all models rather than altered.", ""]
    chk = res["checks"].pivot(index="model", columns="h", values="mean_forecast_over_mean_proxy")
    chk.columns = [f"mean f / mean x (h={h})" for h in chk.columns]
    out += ["Units check (all forecasts and proxies are variances in decimals; a ratio far from 1 would flag a unit "
            "or scaling problem):", "", md_table(chk.reset_index(), 3), ""]
    if not res["floors"].empty:
        fl = res["floors"].pivot(index="model", columns="h", values="share_floored")
        fl.columns = [f"floored share (h={h})" for h in fl.columns]
        out += ["Share of forecasts where the HAR floor (the lowest 22-day mean of r2 in training) replaced a "
                "negative or too-low regression forecast. This is a data-quality flag, not an exclusion; the floored "
                "forecasts are the ones scored:", "", md_table(fl.reset_index(), 3), ""]

    out += ["## 2. Loss comparison tables (C)", "",
            f"Loss ratio = mean loss of the model / mean loss of {bench}. Below 1 the model beats {bench}. "
            "Rank 1 = lowest loss. MSE shown in units of 1e-8.", ""]
    for h in hs:
        t = res["loss_tables"][h].copy()
        t["mean_mse"] = t.mean_mse * 1e8
        t = t.rename(columns={"mean_mse": "mean_mse_x1e8"})
        out += [f"### h = {h}", "", md_table(t, 4), ""]
    out += [f"## 3. Diebold-Mariano against {bench}, with the HLN correction (E)", "",
            "Negative statistic: challenger better. Significant = two-sided p < 0.05.", ""]
    for loss in ("QLIKE", "MSE"):
        d = res["dm"][res["dm"].loss == loss][["h", "challenger", "n", "lags", "loss_ratio", "mean_diff", "se", "dm",
                                              "hln_factor", "dm_hln", "p_value", "better", "significant_5pct"]]
        out += [f"### {loss}" + (" (headline)" if loss == "QLIKE" else " (secondary)"), "", md_table(d, 4), ""]
    d = res["dm_nonoverlap"][["h", "challenger", "n", "loss_ratio", "dm_hln", "p_value", "significant_5pct"]]
    out += ["### QLIKE on non-overlapping origins (every h-th origin, no HAC needed): robustness", "", md_table(d, 4), "",
            "If a result is significant with overlapping origins but not here, treat it as fragile: the non-overlapping "
            "sample is about h times smaller and therefore has less power, so a non-significant result here is not "
            "evidence against it, but agreement is reassuring.", ""]

    out += ["## 4. Mincer-Zarnowitz calibration (D)", "",
            "x = a + b f. a in units of 1e-4. Calibrated means a = 0 and b = 1 jointly. R2 is low by construction "
            "(noisy proxy) and is not evidence of poor forecasts.", "",
            md_table(res["mz"][["h", "model", "n", "a_1e4", "a_se", "a_ci_low", "a_ci_high", "b", "b_se", "b_ci_low", "b_ci_high",
                                "joint_wald", "joint_p", "r2", "calibration"]], 3), ""]

    out += ["## 5. Clark-West for nested comparisons (F)", "",
            "Eligibility is checked from the Week 4 fit log. H0: the larger model's extra terms add nothing (equal MSPE). "
            "H1: the larger model has lower MSPE (one-sided).", "", md_table(res["nested"], 3), ""]
    out += [md_table(res["cw"][["h", "restricted", "larger", "n", "lags", "mspe_restricted", "mspe_larger",
                                "mean_adjustment", "cw_t", "p_value_one_sided", "reject_5pct"]], 4), ""]

    out += ["## 6. Model Confidence Set (G)", "",
            f"Confidence level {int(round(100 * (1 - res['alpha_mcs'])))}%. In set = MCS p-value >= {res['alpha_mcs']}. "
            "Inclusion means the model cannot be eliminated as inferior; it does not mean the included models are equally good.", ""]
    for loss in ("QLIKE", "MSE"):
        piv = res["mcs"][res["mcs"].loss == loss].pivot(index="model", columns="h", values="mcs_p")
        piv.columns = [f"MCS p (h={h})" for h in piv.columns]
        sets = {h: ", ".join(res["mcs"][(res["mcs"].loss == loss) & (res["mcs"].h == h) & res["mcs"].in_set].model) for h in hs}
        out += [f"### {loss}" + (" (headline)" if loss == "QLIKE" else " (secondary)"), "", md_table(piv.reset_index(), 3), ""]
        out += [f"- h={h}: {sets[h]}" for h in hs] + [""]

    out += ["## 7. Encompassing regression (H)", "",
            "x = a + b1 h_GARCH + b2 h_HAR + b3 h_VIX + e; Newey-West errors; variables x 1e4. "
            "The question is whether b3 is non-zero given the other two forecasts.", "",
            md_table(res["enc"][["h", "term", "coef", "se", "t", "p", "ci_low", "ci_high"]], 3), "",
            md_table(res["enc_fit"], 4), "",
            "Collinearity (VIF of each forecast and the correlation between forecasts):", "",
            md_table(res["enc_diag"][["h", "forecast", "vif"] + [c for c in res["enc_diag"].columns if c.startswith("corr_")]], 3), ""]

    out += [METHODS]
    out += ["## Conclusions", "", conclusions or "_Not yet written (results/week5_conclusions.md is missing)._", ""]
    return "\n".join(out)


def main(n_boot: int | None = None):
    cfg = load_config()
    table = pd.read_csv(TABLES / "08_forecast_table.csv", index_col=[0, 1], parse_dates=[0])
    fit_log = pd.read_csv(TABLES / "08_fit_log.csv")
    res = run(table, fit_log, cfg, n_boot)
    save(res)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig = loss_ratio_by_horizon(res)
    fig.savefig(FIGURES / "09_loss_ratio_by_horizon.png", dpi=140)
    plt.close(fig)
    path = ROOT / "results" / "week5_conclusions.md"
    (ROOT / "results" / "week5_report.md").write_text(
        report(res, path.read_text(encoding="utf-8") if path.exists() else None), encoding="utf-8")
    return res


if __name__ == "__main__":
    main()
