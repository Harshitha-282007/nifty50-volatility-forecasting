"""Week 6 pipeline: VaR / ES backtests, volatility-targeted strategies, Investigations E and F.

    python -m src.run_week6

Reads the Week 4 forecast table (results/tables/08_forecast_table.csv) and fit log; refits the engine's models ONCE on
the first training window only to build the FHS seed residuals (and checks that this reproduces the table).
Writes results/tables/10_*.csv and results/figures/10_*.png. Nothing from Weeks 3-5 is modified.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from . import risk, strategy
from .data import ROOT, load_config, load_engine_data, load_horizons, load_periods
from .forecast_eval import build_eval_dataset, dm_test, loss_table
from .models.engine_models import default_models

TABLES, FIGURES = ROOT / "results" / "tables", ROOT / "results" / "figures"
PARAMETRIC = {"GARCH": "normal", "GJR-t": "student-t"}     # models with their own predictive distribution
HNA = 0                      # "no horizon" marker for signals that have none (raw VIX, buy and hold)
HEADLINE = lambda m: "parametric" if m in PARAMETRIC else "FHS"


# -------------------------------------------------------------------------------------------- inputs


def load_inputs():
    cfg = load_config()
    data = load_engine_data()
    table = pd.read_csv(TABLES / "08_forecast_table.csv", index_col=["origin", "h"], parse_dates=["origin"])
    log = pd.read_csv(TABLES / "08_fit_log.csv", parse_dates=["refit_date"])
    merged = pd.read_csv(ROOT / "data" / "processed" / "merged_daily.csv", index_col="date", parse_dates=True)
    return cfg, data, table, log, merged


def seed_forecasts(data: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One-day forecasts of every engine model for origins up to the first OOS origin, from ONE fit on the
    first training window (data up to oos.start's previous close) - exactly the engine's January-2019 fit."""
    oos_start = pd.Timestamp(cfg["oos"]["start"])
    horizons = load_horizons()
    train, visible = data.loc[: data.index[data.index < oos_start][-1]], data.loc[:oos_start]
    out = {}
    for m in default_models(cfg["vix_day_count"], cfg["ewma_lambda"]):
        m.fit(train, horizons)
        out[m.name] = m.forecast(visible, 1)
    out[cfg["combination"]["name"]] = pd.concat([out[k] for k in cfg["combination"]["members"]], axis=1).mean(axis=1)
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------ VaR / ES forecasts


def build_risk_forecasts(cfg, data, table, log, seed_f):
    h1 = table.xs(1, level="h")[[c for c in table.columns if not c.startswith("target")]]
    r_next = data.r.shift(-1)
    h1 = h1.loc[r_next.reindex(h1.index).notna()]                         # drop the last origin: no next-day return yet
    origins = h1.index
    oos_start = pd.Timestamp(cfg["oos"]["start"])
    cal = data.index
    ret_date = pd.Series(cal[cal.get_indexer(origins) + 1], index=origins)
    seed_f = seed_f.loc[seed_f.index < oos_start]
    nu = log[log.model == "GJR-t"].set_index("refit_date")["nu"].reindex(origins, method="ffill")
    pool_min = 250
    rows, pools = [], []
    for model in h1.columns:
        f_seed = seed_f[model].dropna()
        f_all = pd.concat([f_seed, h1[model]])
        z = risk.standardised_residuals(r_next.reindex(f_all.index), f_all)   # r_(s+1) / sqrt(h_s), known at s+1
        start = len(f_seed)
        for p in cfg["risk"]["tail_probs"]:
            fhs = risk.expanding_fhs_tail(z, p, pool_min, start).loc[origins]
            methods = {"FHS": (fhs.q_z.to_numpy(), fhs.es_z.to_numpy())}
            if model == "GARCH":
                methods["parametric"] = tuple(np.full(len(origins), v) for v in risk.normal_tail(p))
            if model == "GJR-t":
                methods["parametric"] = risk.student_t_tail(p, nu.to_numpy())
            for method, (q, es_z) in methods.items():
                var, es = risk.var_es(q, es_z, h1[model].to_numpy(), mu=0.0)
                rows.append(pd.DataFrame({"origin": origins, "ret_date": ret_date.to_numpy(), "model": model,
                                          "method": method, "p": p, "ret": r_next.reindex(origins).to_numpy(),
                                          "sigma": np.sqrt(h1[model].to_numpy()), "var": var, "es": es,
                                          "pool_n": fhs.pool_n.to_numpy() if method == "FHS" else np.nan}))
    long = pd.concat(rows, ignore_index=True)
    long["hit"] = risk.hit_sequence(long.ret, long["var"])
    return long


def backtest_table(long, cfg) -> pd.DataFrame:
    es_cfg = cfg["risk"]["es_test"]
    out = []
    for (model, method, p), g in long.groupby(["model", "method", "p"], sort=False):
        out.append({"model": model, "method": method, "headline": method == HEADLINE(model), "horizon_days": 1,
                    "p": p, **risk.backtest_row(g.ret, g["var"], g.es, g.sigma, p, es_cfg["n_boot"], es_cfg["seed"],
                                                es_cfg["min_exceedances"])})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------------------- Investigation E


def investigation_e(bt, long, table):
    ds, _, _ = build_eval_dataset(table)
    ql = loss_table(ds.xs(1, level="h").drop(columns=[]), "GARCH")[["model", "mean_qlike", "rank_qlike"]]
    rows = []
    for p, g in bt[bt.headline].groupby("p"):
        g = g.merge(ql, on="model")
        g["abs_rate_error"] = (g.rate - p).abs()
        g["rank_cov_error"] = g.abs_rate_error.rank(method="min")
        g["rank_tick"] = g.mean_tick_loss.rank(method="min")
        g["rank_cc_p"] = g.p_cc.rank(ascending=False, method="min")
        g["passes_uc_5pct"], g["passes_ind_5pct"] = g.p_uc >= 0.05, g.p_ind >= 0.05
        g["passes_cc_5pct"] = g.p_cc >= 0.05
        rows.append(g)
    e = pd.concat(rows)
    corr = []
    for p, g0 in e.groupby("p"):
        for variant, g in [("all 8 models", g0), ("excluding HAR-VIX (floored on 28% of h=1 origins, LOG EXP-07)",
                                                  g0[g0.model != "HAR-VIX"])]:
            for col in ["rank_cov_error", "rank_tick", "rank_cc_p"]:
                rho, pv = stats.spearmanr(g.mean_qlike, g[{"rank_cov_error": "abs_rate_error", "rank_tick": "mean_tick_loss",
                                                          "rank_cc_p": "p_cc"}[col]] * (-1 if col == "rank_cc_p" else 1))
                corr.append({"p": p, "sample": variant, "qlike_vs": col, "spearman_rho": rho, "p_value": pv,
                             "n_models": len(g), "note": "few models: very low power"})
    # same-method (FHS for every model) paired tests on the quantile loss vs the best-QLIKE model
    best = ql.sort_values("rank_qlike").model.iloc[0]
    dms = []
    for p in sorted(long.p.unique()):
        f = long[(long.method == "FHS") & (long.p == p)]
        loss = {m: pd.Series(risk.tick_loss(g.ret, g["var"], p), index=g.origin.to_numpy()) for m, g in f.groupby("model")}
        for m, l in loss.items():
            if m == best:
                continue
            t = dm_test(l, loss[best], h=1)
            dms.append({"p": p, "model": m, "benchmark_best_qlike": best, "mean_tick_diff": t["mean_diff"],
                        "dm_hln": t["dm_hln"], "p_value": t["p_value"], "lags": t["lags"], "better": t["better"]})
    return e, pd.DataFrame(corr), pd.DataFrame(dms), best


# ------------------------------------------------------------------------------------------- strategies


def build_strategies(cfg, data, table, merged):
    s = cfg["strategy"]
    origins = table.xs(1, level="h").index
    tri_ret = merged.tri.pct_change()
    r_next = tri_ret.shift(-1).reindex(origins)
    keep = r_next.notna()
    origins = origins[keep]
    r_next = r_next[keep]
    if r_next.isna().any():
        raise ValueError("missing TRI returns")
    cal = data.index
    ret_date = pd.Index(cal[cal.get_indexer(origins) + 1])
    rf = strategy.daily_risk_free(s["risk_free_annual"], s["day_count"])
    signals = {}
    for h in s["forecast_horizons"]:
        g = table.xs(h, level="h")
        for m in [c for c in g.columns if not c.startswith("target")]:
            signals[(m, h)] = g[m].reindex(origins)
    vix = data.vix_close.reindex(origins)
    signals[("VIX-raw", 0)] = (vix / 100.0) ** 2 / cfg["vix_day_count"]
    frames, expo = {}, {}
    for key, var in signals.items():
        w = strategy.exposure(var, s["target_vol"], s["max_exposure"], s["day_count"])
        f = strategy.portfolio_returns(w, r_next, rf, s["cost_per_unit"], s["initial_exposure"])
        f.index = ret_date                                               # dated when the return is earned
        frames[key] = f
    bh = strategy.portfolio_returns(pd.Series(1.0, index=origins), r_next, rf, s["cost_per_unit"], s["initial_exposure"])
    bh.index = ret_date
    frames[("Buy&Hold TRI", 0)] = bh
    return frames, rf, ret_date


def strategy_tables(frames, rf, cfg):
    s = cfg["strategy"]
    perf = pd.DataFrame([{"model": k[0], "horizon_days": k[1] or np.nan,
                          **strategy.performance(f, rf, s["target_vol"], s["day_count"])} for k, f in frames.items()])
    return perf


def lab(k):
    return k[0] if k[1] == HNA else f"{k[0]} h{k[1]}"


def sharpe_bootstrap(frames, rf, cfg):
    b = cfg["bootstrap"]["sharpe"]
    ex = pd.DataFrame({lab(k): f.net - rf for k, f in frames.items()})
    n = len(ex)
    bh, ew = ("Buy&Hold TRI", HNA), ("EWMA", 1)
    pairs = []
    for k in frames:
        if k != bh:
            pairs.append(("vs Buy&Hold", k, bh))
        if k not in (ew, bh) and k[1] in (1, HNA):
            pairs.append(("vs EWMA (h=1)", k, ew))
        if k[1] == 22:
            pairs.append(("22-day minus 1-day", k, (k[0], 1)))
    out = []
    for block in [b["block_length"]] + list(b["sensitivity_blocks"]):
        idx = strategy.block_indices(n, block, b["n_boot"], b["seed"])
        for kind, a, c in pairs:
            r = strategy.paired_sharpe_difference(ex[lab(a)], ex[lab(c)], block, b["n_boot"], b["seed"], b["ci"],
                                                  s_day(cfg), idx)
            out.append({"comparison": kind, "a": a[0], "a_h": a[1] or np.nan, "b": c[0], "b_h": c[1] or np.nan, **r})
    return pd.DataFrame(out)


def s_day(cfg):
    return cfg["strategy"]["day_count"]


def investigation_f(frames, perf, boot, cfg):
    rows = []
    for m in sorted({k[0] for k in frames if k[1] == 22}):
        a, b = frames[(m, 22)], frames[(m, 1)]
        identical = bool(np.allclose(a.w, b.w, rtol=0, atol=1e-12))
        pa = perf[(perf.model == m) & (perf.horizon_days == 22)].iloc[0]
        pb = perf[(perf.model == m) & (perf.horizon_days == 1)].iloc[0]
        d = boot[(boot.comparison == "22-day minus 1-day") & (boot.a == m) & (boot.block_length == cfg["bootstrap"]["sharpe"]["block_length"])]
        d = d.iloc[0]
        rows.append({"model": m, "identical_by_construction": identical,
                     **{f"{c}_h1": pb[c] for c in ["ann_return_net", "ann_vol_net", "sharpe_net", "sharpe_gross", "turnover_ann",
                                                  "costs_ann", "max_drawdown_net", "worst_month_net", "std_exposure"]},
                     **{f"{c}_h22": pa[c] for c in ["ann_return_net", "ann_vol_net", "sharpe_net", "sharpe_gross", "turnover_ann",
                                                   "costs_ann", "max_drawdown_net", "worst_month_net", "std_exposure"]},
                     "mean_abs_dw_h1": float(b.turnover.mean()), "mean_abs_dw_h22": float(a.turnover.mean()),
                     "exposure_corr_h1_h22": float(np.corrcoef(a.w, b.w)[0, 1]),
                     "sharpe_net_diff_22_minus_1": d["diff"], "ci_low": d.ci_low, "ci_high": d.ci_high, "p_value": d.p_value,
                     "ci_excludes_zero": d.excludes_zero,
                     "cost_drag_ann_diff_22_minus_1": pa.costs_ann - pb.costs_ann})
    return pd.DataFrame(rows)


# -------------------------------------------------------------------------------------------- checks


def run_checks(cfg, data, table, seed_f, long, frames):
    rows = []
    oos0 = pd.Timestamp(cfg["oos"]["start"])
    h1 = table.xs(1, level="h")
    for m in [c for c in h1.columns if not c.startswith("target")]:
        a, b = seed_f.loc[oos0, m], h1.loc[oos0, m]
        rows.append({"check": f"seed fit reproduces the engine's first forecast ({m})", "value": abs(a / b - 1),
                     "ok": bool(np.isclose(a, b, rtol=1e-6))})
    n_by = long.groupby(["model", "method", "p"]).origin.apply(lambda s: tuple(s.iloc[[0, -1]]) + (len(s),))
    rows.append({"check": "all VaR series cover identical origins (first, last, n)", "value": str(n_by.nunique()),
                 "ok": n_by.nunique() == 1})
    n_s = {k: (f.index[0], f.index[-1], len(f)) for k, f in frames.items()}
    rows.append({"check": "all strategies cover identical return dates", "value": str(len(set(n_s.values()))),
                 "ok": len(set(n_s.values())) == 1})
    rows.append({"check": "first strategy return date is after first origin", "value": str(next(iter(frames.values())).index[0].date()),
                 "ok": next(iter(frames.values())).index[0] > oos0})
    st = cfg["strategy"]
    recomputed = strategy.target_volatility(data.r, *load_periods()[:2], st["day_count"])
    rows.append({"check": "config target_vol equals training-window std x sqrt(252)", "value": recomputed,
                 "ok": bool(np.isclose(recomputed, st["target_vol"], rtol=0, atol=1e-12))})
    rows.append({"check": "no exposure above L_max / negative", "value": max(f.w.max() for f in frames.values()),
                 "ok": all((f.w <= st["max_exposure"] + 1e-12).all() and (f.w >= 0).all() for f in frames.values())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- main


def main():
    warnings.filterwarnings("ignore")
    cfg, data, table, log, merged = load_inputs()
    print("seed fits ...")
    seed_f = seed_forecasts(data, cfg)
    long = build_risk_forecasts(cfg, data, table, log, seed_f)
    print("backtests ...")
    bt = backtest_table(long, cfg)
    e, corr, dms, best = investigation_e(bt, long, table)
    frames, rf, ret_date = build_strategies(cfg, data, table, merged)
    perf = strategy_tables(frames, rf, cfg)
    boot = sharpe_bootstrap(frames, rf, cfg)
    f = investigation_f(frames, perf, boot, cfg)
    checks = run_checks(cfg, data, table, seed_f, long, frames)

    TABLES.mkdir(parents=True, exist_ok=True)
    long.to_csv(TABLES / "10_var_es_forecasts.csv", index=False)
    bt.to_csv(TABLES / "10_var_es_backtest.csv", index=False)
    e.to_csv(TABLES / "10_investigation_E.csv", index=False)
    corr.to_csv(TABLES / "10_investigation_E_rank_corr.csv", index=False)
    dms.to_csv(TABLES / "10_investigation_E_tick_dm.csv", index=False)
    perf.to_csv(TABLES / "10_strategy_results.csv", index=False)
    boot.to_csv(TABLES / "10_sharpe_bootstrap.csv", index=False)
    f.to_csv(TABLES / "10_investigation_F.csv", index=False)
    checks.to_csv(TABLES / "10_checks.csv", index=False)
    label = lab
    pd.DataFrame({label(k): v.w for k, v in frames.items()}).to_csv(TABLES / "10_strategy_exposure.csv")
    pd.DataFrame({label(k): v.net for k, v in frames.items()}).to_csv(TABLES / "10_strategy_net_returns.csv")
    (TABLES / "10_run_config.json").write_text(json.dumps(
        {"strategy": cfg["strategy"], "risk": cfg["risk"], "bootstrap": cfg["bootstrap"], "rf_daily": rf,
         "best_qlike_h1": best}, indent=1, default=str), encoding="utf-8")

    from .plots_week6 import make_figures
    FIGURES.mkdir(parents=True, exist_ok=True)
    make_figures(long, bt, frames, perf, f, FIGURES)
    print(checks.to_string())
    print("done")


if __name__ == "__main__":
    main()
