"""HAR feature construction, look-ahead, regression and sample splits."""
import numpy as np
import pandas as pd
import pytest

from src.models.har import (FLOOR, MONTH, WEEK, fit_har, har_components, har_target, hac_lags, implied_variance,
                            regressors, split_origins)


@pytest.fixture
def v():
    return pd.Series(np.arange(1.0, 101.0), index=pd.bdate_range("2015-01-01", periods=100))


def test_implied_variance_formula():
    assert implied_variance(pd.Series([16.0])).iloc[0] == pytest.approx(0.16**2 / 252)


def test_implied_variance_day_count_parameter():
    v = pd.Series([16.0, 20.0])
    assert implied_variance(v, day_count=365).iloc[1] == pytest.approx(0.20**2 / 365)
    # a different convention only rescales the series, by exactly the ratio of day counts
    ratio = implied_variance(v, 252) / implied_variance(v, 365)
    assert ratio.tolist() == pytest.approx([365 / 252] * 2)
    with pytest.raises(ValueError):
        implied_variance(v, day_count=0)


def test_components_are_trailing_means_including_today(v):
    c = har_components(v)
    t = 50
    assert c.d.iloc[t] == v.iloc[t]
    assert c.w.iloc[t] == pytest.approx(v.iloc[t - WEEK + 1:t + 1].mean())
    assert c.m.iloc[t] == pytest.approx(v.iloc[t - MONTH + 1:t + 1].mean())
    assert c.w.iloc[:WEEK - 1].isna().all() and c.m.iloc[:MONTH - 1].isna().all()   # not enough history: missing


@pytest.mark.parametrize("h", [1, 5, 22])
def test_target_is_mean_of_next_h_days(v, h):
    y = har_target(v, h)
    t = 40
    assert y.iloc[t] == pytest.approx(v.iloc[t + 1:t + h + 1].mean())
    assert y.iloc[-h:].isna().all()


def test_no_look_ahead_in_features_and_no_leak_into_target(v):
    t, h = 60, 5
    changed = v.copy()
    changed.iloc[t + 1:] *= 1000                      # change the future
    assert np.allclose(har_components(v).iloc[:t + 1].fillna(-1), har_components(changed).iloc[:t + 1].fillna(-1))
    changed2 = v.copy()
    changed2.iloc[t] *= 1000                          # change today: the target for today must not move
    assert har_target(v, h).iloc[t] == har_target(changed2, h).iloc[t]


def test_missing_values_propagate_instead_of_becoming_zero(v):
    v = v.copy()
    v.iloc[30] = np.nan
    c, y = har_components(v), har_target(v, 5)
    assert c.w.iloc[30:34 + 1].isna().all() and c.m.iloc[30:51].isna().all()
    assert y.iloc[25:30].isna().all()                 # targets whose window contains the gap
    assert not (c.dropna() == 0).any().any()


def test_hac_lags_rule():
    assert hac_lags(2000, 1) == 7
    assert hac_lags(2000, 5) == 4 + 7
    assert hac_lags(2000, 22) == 21 + 7


def test_split_origins_never_leaks_target_into_test():
    idx = pd.bdate_range("2010-01-01", "2013-12-31")
    for h in (1, 5, 22):
        complete = pd.Series(True, index=idx)
        complete.iloc[-h:] = False                    # the last origins have no complete target
        s = split_origins(idx, complete, h, "2010-03-01", "2012-12-31", "2013-01-01")
        pos = pd.Series(np.arange(len(idx)), index=idx)
        last_train = pos[:"2012-12-31"].iloc[-1]
        assert (pos[s.train] + h <= last_train).all()                        # whole target window inside training
        assert (idx[pos[s.test].to_numpy() + 1] >= pd.Timestamp("2013-01-01")).all()   # test targets start in the test period
        assert s.train.max() < s.test.min()


def test_split_drops_incomplete_origins():
    idx = pd.bdate_range("2010-01-01", "2013-12-31")
    complete = pd.Series(True, index=idx)
    complete.loc["2011-06-01"] = False
    s = split_origins(idx, complete, 1, "2010-03-01", "2012-12-31", "2013-01-01")
    assert pd.Timestamp("2011-06-01") not in s.train


def test_fit_recovers_coefficients_and_reports_hac():
    rng = np.random.default_rng(1)
    n = 4000
    x = pd.DataFrame(rng.gamma(2.0, 0.5, (n, 3)) * 1e-4, columns=["d", "w", "m"])
    y = pd.Series(0.2e-4 + 0.3 * x.d + 0.2 * x.w + 0.4 * x.m + rng.normal(0, 0.1e-4, n))
    fit = fit_har("HAR-X", "X", 1, x, y, with_vix=False)
    t = fit.table()
    assert t.coef["d"] == pytest.approx(0.3, abs=0.05)
    assert t.coef["w"] == pytest.approx(0.2, abs=0.05)
    assert t.coef["m"] == pytest.approx(0.4, abs=0.05)
    assert (t.hac_se > 0).all() and fit.lags == hac_lags(n, 1)


def test_iv_enters_only_the_vix_model():
    rng = np.random.default_rng(2)
    comps = pd.DataFrame(rng.gamma(2.0, 0.5, (300, 3)) * 1e-4, columns=["d", "w", "m"])
    iv = pd.Series(rng.gamma(2.0, 0.5, 300) * 1e-4)
    assert list(regressors(comps, None).columns) == ["d", "w", "m"]
    assert list(regressors(comps, iv).columns) == ["d", "w", "m", "iv"]


def test_forecasts_are_never_non_positive():
    rng = np.random.default_rng(3)
    x = pd.DataFrame(rng.gamma(2.0, 0.5, (500, 3)) * 1e-4, columns=["d", "w", "m"])
    y = pd.Series(-0.5e-4 + 0.9 * x.m + rng.normal(0, 0.05e-4, 500))      # negative intercept
    fit = fit_har("HAR-X", "X", 1, x, y, with_vix=False)
    tiny = pd.DataFrame({"d": [0.0], "w": [0.0], "m": [0.0]})
    assert fit.raw_predict(tiny).iloc[0] < 0
    assert fit.predict(tiny).iloc[0] >= FLOOR


def test_pipeline_uses_identical_samples_and_no_test_data_in_training():
    pytest.importorskip("statsmodels")
    from src.data import ROOT, load_periods
    if not (ROOT / "data" / "processed" / "merged_daily.csv").exists():
        pytest.skip("processed data not available")
    from src.run_har import run
    res = run()
    _, train_end, test_start = load_periods()
    for h, s in res["samples"].items():
        assert s.train.max() <= pd.Timestamp(train_end)
        assert s.test.min() >= pd.Timestamp(train_end) - pd.Timedelta(days=5)
        assert len(res["forecasts"][h]) == len(s.test)
    models = res["tables"]["har_models"]
    assert len(models) == 24
    assert models.groupby("h").train_obs.nunique().eq(1).all()      # every model at one horizon has the same sample
    assert models.groupby("h").test_obs.nunique().eq(1).all()
