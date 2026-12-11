"""Week 6: volatility-targeted strategy, performance measures, block bootstrap and pipeline alignment."""
import numpy as np
import pandas as pd
import pytest

from src import strategy as st

SIGMA, CAP, C = 0.15, 1.0, 0.001


def test_target_volatility_uses_only_the_window_and_annualises_with_sqrt252():
    idx = pd.date_range("2010-01-01", periods=400, freq="B")
    r = pd.Series(np.random.default_rng(0).standard_normal(400) * 0.01, index=idx)
    r.iloc[300:] *= 50                                          # a wild "future" the window must not see
    got = st.target_volatility(r, idx[0], idx[199])
    assert got == pytest.approx(r.iloc[:200].std(ddof=1) * np.sqrt(252))
    assert got == pytest.approx(0.16, abs=0.03)


def test_daily_versus_annual_conversions_are_consistent():
    # a daily variance equal to (sigma_target / sqrt(252))^2 means annual vol == target, so exposure is exactly 1
    h = pd.Series([(SIGMA / np.sqrt(252)) ** 2] * 3)
    assert st.exposure(h, SIGMA, 5.0).tolist() == pytest.approx([1.0] * 3)
    assert st.exposure(h / 4, SIGMA, 5.0).tolist() == pytest.approx([2.0] * 3)      # half the vol, twice the exposure
    assert st.exposure(h * 4, SIGMA, 5.0).tolist() == pytest.approx([0.5] * 3)


def test_exposure_cap_and_invalid_forecasts():
    h = pd.Series([1e-8, (SIGMA / np.sqrt(252)) ** 2 / 2, 1e-3])
    w = st.exposure(h, SIGMA, 1.0)
    assert w.tolist() == pytest.approx([1.0, 1.0, SIGMA / np.sqrt(252 * 1e-3)]) and (w <= 1.0).all()
    assert st.exposure(h, SIGMA, 1.5).iloc[1] == pytest.approx(min(np.sqrt(2), 1.5))
    for bad in ([0.0, 1e-4], [np.nan, 1e-4], [-1e-4, 1e-4]):
        with pytest.raises(ValueError):
            st.exposure(pd.Series(bad), SIGMA, 1.0)


def test_risk_free_conversion_compounds_back_to_the_annual_rate():
    d = st.daily_risk_free(0.06)
    assert (1 + d) ** 252 == pytest.approx(1.06) and 0 < d < 0.06 / 252
    assert st.daily_risk_free(0.0) == 0.0


def _frame(w, r, rf=0.0001, c=C, w0=0.0):
    idx = pd.date_range("2020-01-01", periods=len(w), freq="B")
    return st.portfolio_returns(pd.Series(w, index=idx), pd.Series(r, index=idx), rf, c, w0)


def test_portfolio_return_and_costs_by_hand_including_the_initial_trade():
    f = _frame([0.5, 1.0, 0.25], [0.01, -0.02, 0.03], rf=0.0002)
    assert f.turnover.tolist() == pytest.approx([0.5, 0.5, 0.75])          # first trade from cash: |0.5 - 0|
    assert f.cost.tolist() == pytest.approx([C * 0.5, C * 0.5, C * 0.75])
    gross = [0.5 * 0.01 + 0.5 * 0.0002, 1.0 * -0.02, 0.25 * 0.03 + 0.75 * 0.0002]
    assert f.gross.tolist() == pytest.approx(gross)
    assert f.net.tolist() == pytest.approx(np.array(gross) - f.cost.to_numpy())


def test_constant_exposure_pays_cost_only_once_and_buy_and_hold_entry():
    f = _frame([1.0] * 10, [0.001] * 10)
    assert f.cost.iloc[0] == pytest.approx(C) and (f.cost.iloc[1:] == 0).all()
    assert _frame([1.0] * 10, [0.001] * 10, w0=1.0).cost.sum() == 0.0      # starting fully invested: no entry cost


def test_exposure_chosen_at_t_is_paired_with_the_return_of_the_next_day_only():
    r = [0.0, 0.0, 0.10, 0.0]
    f = _frame([1.0, 1.0, 0.0, 0.0], r, rf=0.0, c=0.0)
    # row 2 holds the position set at origin 2 (w = 0) for the +10% return: that return is NOT earned
    assert f.net.iloc[2] == 0.0
    f2 = _frame([1.0, 1.0, 1.0, 0.0], r, rf=0.0, c=0.0)
    assert f2.net.iloc[2] == pytest.approx(0.10)
    # exposure is a pointwise function of the forecast: changing later forecasts cannot change earlier exposure
    h = pd.Series([1e-4, 2e-4, 3e-4, 4e-4]); h2 = h.copy(); h2.iloc[2:] = 1e-2
    assert st.exposure(h, SIGMA, 1.0).iloc[:2].tolist() == st.exposure(h2, SIGMA, 1.0).iloc[:2].tolist()


def test_mismatched_index_is_rejected():
    idx = pd.date_range("2020-01-01", periods=3, freq="B")
    with pytest.raises(ValueError):
        st.portfolio_returns(pd.Series([1.0] * 3, index=idx), pd.Series([0.0] * 3, index=idx + pd.Timedelta(days=1)), 0.0, C)


def test_drawdown_worst_month_and_sharpe_by_hand():
    r = pd.Series([0.1, -0.2, 0.05, 0.1], index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-02-03", "2020-02-04"]))
    assert st.max_drawdown(r) == pytest.approx(-0.2)
    assert st.max_drawdown(pd.Series([0.01, 0.02])) == 0.0
    wm, month = st.worst_month(r)
    assert wm == pytest.approx(1.1 * 0.8 - 1) and month == "2020-01"
    x = np.array([0.01, 0.03, -0.01, 0.02])
    assert st.sharpe(x) == pytest.approx(x.mean() / x.std(ddof=1) * np.sqrt(252))


def test_performance_gross_net_turnover_and_vol_ratio():
    rng = np.random.default_rng(3)
    w = rng.uniform(0.3, 1, 500); r = rng.standard_normal(500) * 0.01
    f = _frame(w, r)
    p = st.performance(f, 0.0001, SIGMA)
    assert p["ann_return_gross"] > p["ann_return_net"] and p["sharpe_gross"] > p["sharpe_net"]
    assert p["costs_total"] == pytest.approx(C * f.turnover.sum()) and p["turnover_total"] == pytest.approx(f.turnover.sum())
    assert p["turnover_ann"] == pytest.approx(f.turnover.sum() / (500 / 252))
    assert p["realised_vol_over_target"] == pytest.approx(f.net.std(ddof=1) * np.sqrt(252) / SIGMA)


# ------------------------------------------------------------------------------------- block bootstrap
def test_block_indices_are_blocks_of_consecutive_observations():
    idx = st.block_indices(100, 10, 50, seed=0)
    assert idx.shape == (50, 100) and idx.min() >= 0 and idx.max() < 100
    steps = np.diff(idx.reshape(50, 10, 10), axis=2) % 100
    assert (steps == 1).all()                                   # inside every block: consecutive (circular) dates
    assert np.array_equal(idx, st.block_indices(100, 10, 50, seed=0)) and not np.array_equal(idx, st.block_indices(100, 10, 50, seed=1))


def test_block_bootstrap_keeps_serial_dependence_and_iid_bootstrap_does_not():
    rng = np.random.default_rng(0)
    e = rng.standard_normal(3000); x = np.zeros(3000)
    for t in range(1, 3000):
        x[t] = 0.8 * x[t - 1] + e[t]
    ac = lambda v: np.corrcoef(v[:-1], v[1:])[0, 1]
    block = np.mean([ac(x[i]) for i in st.block_indices(3000, 50, 40, 1)])
    iid = np.mean([ac(x[i]) for i in st.block_indices(3000, 1, 40, 1)])
    assert ac(x) == pytest.approx(0.8, abs=0.04)
    assert block == pytest.approx(0.8, abs=0.1) and abs(iid) < 0.06


def test_paired_difference_identical_series_gives_exact_zero_and_shifted_series_known_diff():
    rng = np.random.default_rng(1)
    a = pd.Series(rng.standard_normal(500) * 0.01 + 0.0005)
    same = st.paired_sharpe_difference(a, a, block_length=20, n_boot=300)
    assert same["diff"] == 0 and same["ci_low"] == same["ci_high"] == 0.0 and same["p_value"] == 1.0
    b = a + 0.001                                               # strictly better series, identical noise
    d = st.paired_sharpe_difference(b, a, block_length=20, n_boot=500, seed=2)
    x, y = b.to_numpy(), a.to_numpy()
    assert d["diff"] == pytest.approx(st.sharpe(x) - st.sharpe(y))
    assert d["ci_low"] < d["diff"] < d["ci_high"] and d["excludes_zero"] and d["n_boot"] == 500 and d["seed"] == 2


def test_paired_bootstrap_uses_the_same_dates_for_both_series():
    # if both series were resampled with different dates, perfectly correlated series would show a wide CI
    rng = np.random.default_rng(2)
    a = pd.Series(rng.standard_normal(800) * 0.01); b = a * 1.0000001
    d = st.paired_sharpe_difference(a, b, block_length=22, n_boot=400)
    assert d["boot_se"] < 1e-5
    ind = st.paired_sharpe_difference(a, pd.Series(rng.standard_normal(800) * 0.01), block_length=22, n_boot=400)
    assert ind["boot_se"] > 0.1


def test_paired_difference_is_not_rejected_for_equal_skill_series_and_ci_is_reproducible():
    rng = np.random.default_rng(7)
    a, b = pd.Series(rng.standard_normal(1500) * 0.01), pd.Series(rng.standard_normal(1500) * 0.01)
    r1 = st.paired_sharpe_difference(a, b, 22, 600, seed=5); r2 = st.paired_sharpe_difference(a, b, 22, 600, seed=5)
    assert r1 == r2 and r1["ci_low"] < 0 < r1["ci_high"]


# -------------------------------------------------------------------------- real repository pipeline
@pytest.fixture(scope="module")
def pipeline():
    pytest.importorskip("arch")
    from src import run_week6 as w6
    cfg, data, table, log, merged = w6.load_inputs()
    seed = w6.seed_forecasts(data, cfg)
    return w6, cfg, data, table, log, merged, seed


def test_config_target_vol_is_the_training_window_value(pipeline):
    w6, cfg, data, *_ = pipeline
    s = cfg["strategy"]
    assert s["target_vol"] == pytest.approx(st.target_volatility(data.r, cfg["sample"]["train_start"], cfg["sample"]["train_end"]), abs=1e-12)
    assert s["max_exposure"] == 1.0 and s["cost_per_unit"] == 0.001 and "FROZEN" in s["status"]


def test_all_models_share_dates_and_next_day_returns_are_aligned(pipeline):
    w6, cfg, data, table, log, merged, seed = pipeline
    long = w6.build_risk_forecasts(cfg, data, table, log, seed)
    sets = {k: tuple(g.origin) for k, g in long.groupby(["model", "method", "p"])}
    assert len(set(sets.values())) == 1
    g = long[(long.model == "GARCH") & (long.p == 0.01) & (long.method == "FHS")].set_index("origin")
    assert (g.ret_date > g.index).all()
    assert np.allclose(g.ret, data.r.shift(-1).reindex(g.index))        # the return scored is the NEXT day's
    assert g.index[-1] < data.index[-1]                                  # the last origin (no next return) is dropped


def test_fhs_forecasts_do_not_depend_on_data_after_the_origin(pipeline):
    w6, cfg, data, table, log, merged, seed = pipeline
    base = w6.build_risk_forecasts(cfg, data, table, log, seed)
    cut = pd.Timestamp("2022-06-30")
    d2 = data.copy()
    d2.loc[d2.index > cut, "r"] = np.random.default_rng(0).standard_normal((d2.index > cut).sum()) * 0.05   # wreck the future
    alt = w6.build_risk_forecasts(cfg, d2, table, log, seed)
    a, b = base[base.origin <= cut].reset_index(drop=True), alt[alt.origin <= cut].reset_index(drop=True)
    assert len(a) > 1000
    for col in ["var", "es", "pool_n"]:
        np.testing.assert_allclose(a[col].to_numpy(dtype=float), b[col].to_numpy(dtype=float), equal_nan=True)
    first = base[(base.model == "GARCH") & (base.method == "FHS") & (base.p == 0.05)].iloc[0]
    assert first.pool_n >= 1900                                          # the pool starts with the seed, not empty
