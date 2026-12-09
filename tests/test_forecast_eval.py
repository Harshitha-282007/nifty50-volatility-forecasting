"""Week 5: formulas, statistical tests and alignment of the forecast-evaluation code."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src import forecast_eval as fe
from src.mcs import model_confidence_set
from src.models.har import hac_lags


def make_table(n=300, hs=(1, 5), seed=0):
    """A small forecast table in the Week 4 layout, with a known truth."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", periods=n)
    rows = []
    for h in hs:
        truth = 1e-4 * np.exp(0.3 * rng.standard_normal(n))
        target = truth * rng.chisquare(1, n)
        df = pd.DataFrame({"GARCH": truth * np.exp(0.2 * rng.standard_normal(n)),
                           "GOOD": truth,
                           "BAD": truth * 3.0,
                           "target_r2": target, "target_pk": target}, index=idx)
        df.index = pd.MultiIndex.from_arrays([idx, [h] * n], names=["origin", "h"])
        rows.append(df)
    return pd.concat(rows)


# ------------------------------------------------------------------------------- losses

def test_qlike_hand_values():
    assert fe.qlike(np.array([1.0]), np.array([1.0]))[0] == pytest.approx(0.0)
    assert fe.qlike(np.array([1.0]), np.array([2.0]))[0] == pytest.approx(2 - np.log(2) - 1)
    assert fe.qlike(np.array([4.0]), np.array([1.0]))[0] == pytest.approx(0.25 - np.log(0.25) - 1)


def test_qlike_is_nonnegative_and_minimised_at_the_forecast_equal_to_proxy():
    x = np.full(50, 2.0)
    grid = np.linspace(0.5, 6, 200)
    loss = np.array([fe.qlike(np.array([g]), np.array([2.0]))[0] for g in grid])
    assert (loss >= -1e-12).all()
    assert grid[loss.argmin()] == pytest.approx(2.0, abs=0.03)
    assert fe.qlike(x, x).sum() == pytest.approx(0.0)


def test_qlike_differences_equal_those_of_the_unnormalised_form():
    rng = np.random.default_rng(1)
    x, f1, f2 = rng.chisquare(1, 400) + 0.01, rng.uniform(0.5, 2, 400), rng.uniform(0.5, 2, 400)
    old = lambda f: np.log(f) + x / f
    assert (fe.qlike(f1, x) - fe.qlike(f2, x)) == pytest.approx(old(f1) - old(f2))


def test_losses_refuse_invalid_inputs_instead_of_hiding_them():
    with pytest.raises(ValueError, match="strictly positive"):
        fe.qlike(np.array([0.0, 1.0]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="strictly positive"):
        fe.qlike(np.array([-1.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="proxy"):
        fe.qlike(np.array([1.0]), np.array([0.0]))
    with pytest.raises(ValueError):
        fe.qlike(np.array([np.nan]), np.array([1.0]))
    with pytest.raises(ValueError, match="non-finite"):
        fe.squared_error(np.array([np.inf]), np.array([1.0]))
    assert fe.squared_error(np.array([3.0]), np.array([1.0]))[0] == 4.0


def test_loss_table_ratio_and_rank():
    data = make_table(hs=(1,)).droplevel("h")[["GARCH", "GOOD", "BAD"]]
    data["target"] = data.GOOD                    # GOOD is exactly right (loss 0), GARCH is noisy, BAD is 3x too high
    t = fe.loss_table(data).set_index("model")
    assert t.loc["GARCH", "qlike_ratio_vs_GARCH"] == pytest.approx(1.0)
    assert t.loc["GOOD", "qlike_ratio_vs_GARCH"] == pytest.approx(
        fe.qlike(data.GOOD, data.target).mean() / fe.qlike(data.GARCH, data.target).mean())
    assert t.loc["GOOD", "rank_qlike"] == 1 and t.loc["BAD", "rank_qlike"] == 3
    assert (t.n == len(data)).all()


# ---------------------------------------------------------------------- dataset / alignment

def test_dataset_excludes_for_documented_reasons_and_keeps_models_on_identical_origins():
    t = make_table(hs=(1, 5))
    idx = t.index.get_level_values("origin")
    t.loc[(idx[10], 1), "target_r2"] = 0.0           # proxy <= 0
    t.loc[(idx[20], 1), "GOOD"] = np.nan             # missing forecast
    t.loc[(idx[30], 5), "BAD"] = -1.0                # invalid forecast
    t.loc[(idx[-1], 1), "target_r2"] = np.nan        # incomplete window
    ds, ex, chk = fe.build_eval_dataset(t)
    assert len(ds.xs(1, level="h")) == 300 - 3
    assert len(ds.xs(5, level="h")) == 300 - 1
    assert not ds.isna().any().any() and (ds.drop(columns="target") > 0).all().all()
    assert set(ex.reason) == {"proxy not available (the h-day window extends beyond the data)",
                              "forecast missing or not finite", "forecast <= 0", "proxy <= 0 (QLIKE undefined)"}
    assert ex.n.sum() == 4
    assert (chk.groupby("h").n.nunique() == 1).all()   # every model has the same n at a horizon


def test_dataset_rejects_duplicates_and_unknown_columns():
    t = make_table(hs=(1,))
    with pytest.raises(ValueError, match="duplicate"):
        fe.build_eval_dataset(pd.concat([t, t.iloc[:1]]))
    with pytest.raises(KeyError):
        fe.build_eval_dataset(t, models=["GARCH", "NOPE"])


def test_dataset_uses_the_requested_target():
    t = make_table(hs=(1,))
    t["target_pk"] = t.target_r2 * 2
    ds, _, _ = fe.build_eval_dataset(t, target="target_pk")
    assert np.allclose(ds.target, t.target_pk)


# ---------------------------------------------------------------- HAC and Diebold-Mariano

def test_long_run_variance_matches_the_earlier_dm_implementation():
    from src.evaluation import dm_from_losses
    rng = np.random.default_rng(2)
    a, b = pd.Series(rng.standard_normal(500) + 0.1), pd.Series(rng.standard_normal(500))
    d = a - b
    for lags in (0, 4, 11):
        lrv = fe.long_run_variance(d, lags)
        assert d.mean() / np.sqrt(lrv / len(d)) == pytest.approx(dm_from_losses(a, b, lags))


def test_long_run_variance_of_iid_data_is_the_variance_and_lags_are_validated():
    e = np.random.default_rng(3).standard_normal(20_000)
    assert fe.long_run_variance(e, 0) == pytest.approx(e.var())
    with pytest.raises(ValueError):
        fe.long_run_variance(e[:5], 5)


def test_hln_factor_hand_values():
    assert fe._hln_factor(100, 1) == pytest.approx(np.sqrt(99 / 100))
    assert fe._hln_factor(1944, 22) == pytest.approx(np.sqrt((1944 + 1 - 44 + 22 * 21 / 1944) / 1944))
    with pytest.raises(ValueError, match="too short"):
        fe._hln_factor(22, 22)                    # n + 1 - 2h + h(h-1)/n = 0


def test_dm_statistic_hand_calculation_and_sign():
    rng = np.random.default_rng(4)
    la, lb = pd.Series(rng.chisquare(1, 400)), pd.Series(rng.chisquare(1, 400) + 0.3)
    r = fe.dm_test(la, lb, h=1, lags=0)
    d = (la - lb).to_numpy()
    dm = d.mean() / np.sqrt(d.var() / len(d))
    assert r["dm"] == pytest.approx(dm)
    assert r["dm_hln"] == pytest.approx(dm * np.sqrt(399 / 400))
    assert r["p_value"] == pytest.approx(2 * stats.t.sf(abs(r["dm_hln"]), 399))
    assert r["mean_diff"] < 0 and r["better"] == "challenger" and r["dm_hln"] < 0
    assert fe.dm_test(lb, la, h=1, lags=0)["better"] == "baseline"


def test_dm_default_lag_covers_the_overlap():
    la, lb = pd.Series(np.random.default_rng(5).standard_normal(1000) ** 2), pd.Series(np.ones(1000))
    for h in (1, 5, 22):
        r = fe.dm_test(la, lb, h)
        assert r["lags"] == hac_lags(1000, h) and r["lags"] >= h - 1


def test_dm_identical_losses_is_reported_as_undefined_not_a_crash():
    x = pd.Series(np.arange(1.0, 101))
    r = fe.dm_test(x, x, h=1)
    assert np.isnan(r["dm_hln"]) and "undefined" in r["better"]


def test_dm_size_under_overlapping_dependence_is_reasonable_and_power_exists():
    """Loss differentials that are MA(h-1), as for h-day overlapping targets, with H0 true."""
    rng = np.random.default_rng(6)
    h, n, reps = 5, 400, 400
    rej = 0
    for _ in range(reps):
        e = rng.standard_normal(n + h - 1)
        d = pd.Series(np.convolve(e, np.ones(h), "valid"))          # MA(4): autocorrelated to lag h-1
        r = fe.dm_test(d, pd.Series(np.zeros(n)), h)
        rej += r["p_value"] < 0.05
    assert rej / reps < 0.12                                        # not wildly oversized
    d = pd.Series(np.convolve(rng.standard_normal(n + h - 1), np.ones(h), "valid") + 1.0)
    assert fe.dm_test(d, pd.Series(np.zeros(n)), h)["p_value"] < 0.01


# ----------------------------------------------------------------------- Mincer-Zarnowitz

def test_mz_matches_ols_and_wald_formula():
    rng = np.random.default_rng(7)
    f = 1e-4 * np.exp(0.3 * rng.standard_normal(1000))
    y = 0.2e-4 + 0.8 * f + 1e-5 * rng.standard_normal(1000)
    r = fe.mincer_zarnowitz(pd.Series(f), pd.Series(y), h=1)
    A = np.column_stack([np.ones(1000), f * 1e4])
    coef = np.linalg.lstsq(A, y * 1e4, rcond=None)[0]
    assert r["a_1e4"] == pytest.approx(coef[0]) and r["b"] == pytest.approx(coef[1])
    assert r["a_ci_low"] < r["a_1e4"] < r["a_ci_high"] and r["b_ci_low"] < r["b"] < r["b_ci_high"]
    assert r["joint_p"] < 1e-6                                       # a = 0.2e-4 and b = 0.8 are far from (0, 1)
    assert r["joint_wald"] > 0 and 0 <= r["r2"] <= 1


def test_mz_does_not_reject_a_calibrated_forecast_and_rejects_a_scaled_one():
    rng = np.random.default_rng(8)
    n = 3000
    f = 1e-4 * np.exp(0.4 * rng.standard_normal(n))
    y = f * rng.chisquare(1, n)                                      # E[y | f] = f: calibrated, noisy proxy
    good = fe.mincer_zarnowitz(pd.Series(f), pd.Series(y), h=1)
    assert good["joint_p"] > 0.01
    assert good["r2"] < 0.3                                          # low R2 even though calibrated
    assert "not rejected" in fe.calibration_label(good)
    bad = fe.mincer_zarnowitz(pd.Series(2 * f), pd.Series(y), h=1)
    assert bad["b"] == pytest.approx(good["b"] / 2) and bad["joint_p"] < 0.01
    assert "b < 1" in fe.calibration_label(bad)


# ----------------------------------------------------------------------------- Clark-West

def test_cw_hand_value_and_formula():
    y = np.array([1.0, 2.0, 3.0, 2.0])
    f1, f2 = np.array([1.5, 1.5, 2.5, 2.5]), np.array([1.0, 2.5, 2.5, 2.0])
    r = fe.clark_west(pd.Series(y), pd.Series(f1), pd.Series(f2), h=1, lags=0)
    adj = (y - f1) ** 2 - ((y - f2) ** 2 - (f1 - f2) ** 2)
    assert r["mean_adjusted_diff"] == pytest.approx(adj.mean())
    assert r["mspe_restricted"] == pytest.approx(np.mean((y - f1) ** 2))
    assert r["cw_t"] == pytest.approx(adj.mean() / np.sqrt(fe.long_run_variance(adj, 0) / 4))
    assert r["p_value_one_sided"] == pytest.approx(stats.norm.sf(r["cw_t"]))


def test_cw_detects_a_real_extra_regressor_and_not_a_useless_one():
    rng = np.random.default_rng(9)
    n = 1500
    x1, x2 = rng.standard_normal(n), rng.standard_normal(n)
    y_signal = 1 + x1 + 0.5 * x2 + rng.standard_normal(n)
    y_null = 1 + x1 + rng.standard_normal(n)

    def forecasts(y, split=300):                                    # recursive OLS, restricted vs larger
        f1, f2 = [], []
        for t in range(split, n):
            A1 = np.column_stack([np.ones(t), x1[:t]])
            A2 = np.column_stack([np.ones(t), x1[:t], x2[:t]])
            b1, b2 = np.linalg.lstsq(A1, y[:t], rcond=None)[0], np.linalg.lstsq(A2, y[:t], rcond=None)[0]
            f1.append(b1 @ [1, x1[t]]); f2.append(b2 @ [1, x1[t], x2[t]])
        return pd.Series(y[split:]), pd.Series(f1), pd.Series(f2)

    assert fe.clark_west(*forecasts(y_signal), h=1)["p_value_one_sided"] < 0.01
    assert fe.clark_west(*forecasts(y_null), h=1)["p_value_one_sided"] > 0.05


def test_cw_nesting_check_uses_the_fit_log_and_refuses_non_nested_models():
    log = pd.DataFrame({"model": ["HAR-RV", "HAR-VIX", "GARCH", "GJR-t"],
                        "const_h5": [1, 1, np.nan, np.nan], "d_h5": [1, 1, np.nan, np.nan], "iv_h5": [np.nan, 1, np.nan, np.nan],
                        "omega_h5": [np.nan, np.nan, 1, 1], "gamma_h5": [np.nan, np.nan, np.nan, 1],
                        "floor_h5": [1, 1, np.nan, np.nan]})
    assert fe.nested_terms(log, "HAR-RV", "HAR-VIX", 5) == ["iv"]
    with pytest.raises(ValueError, match="not nested"):
        fe.nested_terms(log, "HAR-VIX", "HAR-RV", 5)              # wrong direction
    with pytest.raises(ValueError, match="not nested"):
        fe.nested_terms(log, "HAR-RV", "GJR-t", 5)
    with pytest.raises(ValueError, match="not in the fit log"):
        fe.nested_terms(log, "HAR-RV", "NOPE", 5)


# ----------------------------------------------------------------------------- encompassing

def test_encompassing_recovers_coefficients_and_flags_an_irrelevant_forecast():
    rng = np.random.default_rng(10)
    n = 3000
    f = pd.DataFrame({"A": 1e-4 * np.exp(0.3 * rng.standard_normal(n)),
                      "B": 1e-4 * np.exp(0.3 * rng.standard_normal(n)),
                      "C": 1e-4 * np.exp(0.3 * rng.standard_normal(n))})
    y = 0.5 * f.A + 0.5 * f.B + 2e-6 * rng.standard_normal(n)           # C is irrelevant
    coefs, fit, diag = fe.encompassing(y, f, h=1)
    c = coefs.set_index("term")
    assert c.loc["A", "coef"] == pytest.approx(0.5, abs=0.05) and c.loc["B", "coef"] == pytest.approx(0.5, abs=0.05)
    assert abs(c.loc["C", "t"]) < 3 and c.loc["A", "p"] < 1e-6
    assert (c.ci_low < c.coef).all() and (c.coef < c.ci_high).all()
    assert fit["n"] == n and 0 < fit["r2"] < 1 and (diag.vif < 1.2).all()


def test_encompassing_reports_collinearity():
    rng = np.random.default_rng(11)
    base = 1e-4 * np.exp(0.3 * rng.standard_normal(1000))
    f = pd.DataFrame({"A": base, "B": base * (1 + 0.02 * rng.standard_normal(1000))})
    _, _, diag = fe.encompassing(pd.Series(base), f, h=1)
    assert (diag.vif > 100).all()


# ------------------------------------------------------------------------------------- MCS

def test_mcs_on_the_evaluation_losses_is_reproducible_and_drops_the_bad_model():
    ds, _, _ = fe.build_eval_dataset(make_table(n=400, hs=(1,)))
    d = ds.droplevel("h")
    losses = pd.DataFrame({m: fe.qlike(d[m], d.target) for m in ("GARCH", "GOOD", "BAD")})
    a = model_confidence_set(losses, alpha=0.10, block=10, n_boot=500, seed=0)
    b = model_confidence_set(losses, alpha=0.10, block=10, n_boot=500, seed=0)
    pd.testing.assert_frame_equal(a, b)
    assert not a.loc["BAD", "in_set"] and a.loc["GOOD", "in_set"]


# ------------------------------------------------------ real forecast table (when present)

TABLE = fe.__file__.replace("src\\forecast_eval.py", "results\\tables\\08_forecast_table.csv").replace(
    "src/forecast_eval.py", "results/tables/08_forecast_table.csv")


@pytest.mark.skipif(not __import__("os").path.exists(TABLE), reason="Week 4 forecast table not generated")
def test_real_table_targets_are_the_mean_of_the_next_h_squared_returns():
    from src.data import load_engine_data
    table = pd.read_csv(TABLE, index_col=[0, 1], parse_dates=[0])
    ds, ex, _ = fe.build_eval_dataset(table)
    r2 = load_engine_data().r2
    pos = {d: i for i, d in enumerate(r2.index)}
    for h in (1, 5, 22):
        g = ds.xs(h, level="h")
        for d in (g.index[0], g.index[len(g) // 2], g.index[-1]):
            i = pos[d]
            assert g.loc[d, "target"] == pytest.approx(r2.iloc[i + 1: i + 1 + h].mean())
        assert g.index.is_monotonic_increasing and g.index.is_unique
    assert not ds.isna().any().any()
    n_by_h = ds.groupby(level="h").size()
    assert n_by_h[1] > n_by_h[5] > n_by_h[22]                        # longer windows lose more final origins


# ----------------------------------------------------------------------- pipeline (small table)

def _pipeline_inputs(n=260, hs=(1, 5), seed=12):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", periods=n)
    frames = []
    for h in hs:
        truth = 1e-4 * np.exp(0.3 * rng.standard_normal(n))
        x = truth * rng.chisquare(1, n) + 1e-9
        df = pd.DataFrame({"GARCH": truth * np.exp(0.2 * rng.standard_normal(n)),
                           "HAR-RV": truth * np.exp(0.25 * rng.standard_normal(n)),
                           "HAR-VIX": truth * np.exp(0.15 * rng.standard_normal(n)),
                           "VIX-only": truth * np.exp(0.15 * rng.standard_normal(n)),
                           "target_r2": x, "target_pk": x})
        df.iloc[-h:, df.columns.get_loc("target_r2")] = np.nan
        df.index = pd.MultiIndex.from_arrays([idx, [h] * n], names=["origin", "h"])
        frames.append(df)
    table = pd.concat(frames)
    log = pd.DataFrame({"model": ["HAR-RV", "HAR-VIX"] * 2, "refit_date": 1,
                        "const_h1": 1.0, "d_h1": 1.0, "iv_h1": [np.nan, 1.0] * 2,
                        "const_h5": 1.0, "d_h5": 1.0, "iv_h5": [np.nan, 1.0] * 2})
    cfg = {"primary_target": "target_r2", "tests": {"diebold_mariano": {"benchmark": "GARCH"},
                                                    "model_confidence_set": {"alpha": 0.10, "n_boot": 100, "seed": 0}}}
    return table, log, cfg


def test_pipeline_runs_on_a_small_table_and_is_reproducible():
    from src import run_week5 as w5
    table, log, cfg = _pipeline_inputs()
    a, b = w5.run(table, log, cfg), w5.run(table, log, cfg)
    assert a["horizons"] == [1, 5] and a["models"] == ["GARCH", "HAR-RV", "HAR-VIX", "VIX-only"]
    for key in ("mz", "dm", "dm_nonoverlap", "cw", "mcs", "enc", "enc_fit", "enc_diag"):
        pd.testing.assert_frame_equal(a[key], b[key])             # fixed seed: identical output
    lt = a["loss_tables"][1].set_index("model")
    assert lt.loc["GARCH", "qlike_ratio_vs_GARCH"] == pytest.approx(1.0)
    assert (lt.n == 259).all()                                      # the one origin without a target is dropped for everyone
    assert len(a["dm"]) == 2 * 2 * 3                                # horizons x losses x challengers
    assert set(a["dm"].baseline) == {"GARCH"}
    assert len(a["cw"]) == 2 and a["nested"].eligible.sum() == 2    # only the HAR-RV / HAR-VIX pair is tested
    assert (a["mcs"].groupby(["h", "loss"]).in_set.sum() >= 1).all()   # an MCS is never empty
    assert a["mz"].groupby("h").size().eq(4).all()
    text = w5.report(a, "conclusion text")
    assert "Headline results" in text and "conclusion text" in text and "Investigation A" in text


def test_pipeline_never_applies_clark_west_to_a_pair_that_is_not_nested():
    from src import run_week5 as w5
    table, log, cfg = _pipeline_inputs()
    log.loc[log.model == "HAR-VIX", ["d_h1", "d_h5"]] = np.nan     # HAR-VIX no longer contains HAR-RV's terms
    with pytest.raises(ValueError, match="not nested"):
        w5.run(table, log, cfg)


def test_pipeline_headline_names_the_lowest_qlike_model():
    from src import run_week5 as w5
    table, log, cfg = _pipeline_inputs()
    res = w5.run(table, log, cfg)
    head = w5.headline(res)
    for h in (1, 5):
        assert head.loc[head.h == h, "best by QLIKE"].iloc[0] == res["loss_tables"][h].sort_values("mean_qlike").model.iloc[0]
