from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import run_questions as q
from src.models.baselines import ewma
from src.models.har import har_target


def _fit(alpha=0.05, beta=0.9, omega=1e-6):
    p = alpha + beta
    return SimpleNamespace(persistence=p, long_run_variance=omega / (1 - p))


def test_garch_forecast_matches_explicit_recursion():
    fit, h = _fit(), 7
    sigma2 = pd.Series([3e-5, 2e-5, 4e-5, 1e-5])
    got = q.garch_forecast(fit, sigma2, h).iloc[0]
    # E[s2_{t+k+1}] = omega + (a+b) E[s2_{t+k}], with s2_{t+1} known; average the first h of them
    omega = fit.long_run_variance * (1 - fit.persistence)
    path = [sigma2.iloc[1]]
    for _ in range(h - 1):
        path.append(omega + fit.persistence * path[-1])
    assert got == pytest.approx(np.mean(path), rel=1e-12)


def test_garch_forecast_one_step_and_long_horizon():
    fit = _fit()
    sigma2 = pd.Series([3e-5, 2e-5, 4e-5])
    assert q.garch_forecast(fit, sigma2, 1).iloc[0] == pytest.approx(2e-5)
    assert q.garch_forecast(fit, sigma2, 100000).iloc[0] == pytest.approx(fit.long_run_variance, rel=1e-3)
    assert np.isnan(q.garch_forecast(fit, sigma2, 5).iloc[-1])  # no next-day variance at the last date


def test_baselines_use_only_data_up_to_the_origin():
    rng = np.random.default_rng(0)
    r2 = pd.Series(rng.chisquare(1, 300) * 1e-4, index=pd.bdate_range("2020-01-01", periods=300))
    t = 150
    changed = r2.copy()
    changed.iloc[t + 1:] = 1.0  # wildly different future
    for f in (lambda s: ewma(s, 0.94).shift(-1), lambda s: s.rolling(20).mean()):
        assert f(r2).iloc[t] == pytest.approx(f(changed).iloc[t])


def test_regime_groups_are_disjoint_and_exclude_overlapping_windows():
    idx = pd.bdate_range("2019-06-01", "2021-12-31")
    h = 22
    labels = q.regime_groups(idx, idx, h)
    first_crash = idx[idx >= q.CRASH[0]][0]
    pos = {d: i for i, d in enumerate(idx)}
    calm = labels.index[labels == "calm"]
    assert all(pos[d] + h < pos[first_crash] or d > pd.Timestamp(q.AFTERMATH_END) for d in calm)
    crash = labels.index[labels == q.GROUPS[1]]
    assert crash.min() == first_crash and crash.max() <= pd.Timestamp(q.CRASH[1])
    assert (labels == "transition").sum() == h  # the h origins just before the crash are dropped
    assert labels.isin(["calm", "transition", *q.GROUPS[1:]]).all()


@pytest.fixture(scope="module")
def built():
    return q.build([1, 5])


def test_all_models_share_origins_and_have_no_missing_forecasts(built):
    for h, d in built["by_h"].items():
        for tgt in q.TARGETS:
            f = d["forecasts"][tgt]
            assert f.shape[1] == 12 and not f.isna().any().any()
            assert f.index.equals(d["origins"])
        assert not d["targets"]["CC"].loc[d["origins"]].isna().any()


def test_target_is_mean_of_next_h_squared_returns(built):
    v = built["v"]
    h, d = 5, built["by_h"][5]
    t = d["origins"][100]
    i = v.index.get_loc(t)
    assert d["targets"]["CC"].loc[t] == pytest.approx(v["CC"].iloc[i + 1:i + 1 + h].mean())
    assert d["targets"]["CC"].equals(har_target(v["CC"], h))


def test_no_origin_in_test_sample_has_training_target_overlap(built):
    train_end = pd.Timestamp("2018-12-31")
    for d in built["by_h"].values():
        assert d["origins"].min() >= train_end            # forecasts are made on or after the last training day
        assert d["train"].max() < train_end


def test_vix_only_constant_is_estimated_on_training_data_only(built):
    d = built["by_h"][5]
    iv, v = built["iv"], built["v"]
    c = d["targets"]["CC"].loc[d["train"]].mean() / iv.loc[d["train"]].mean()
    assert (d["raw"]["VIX-only"] / iv.loc[d["origins"]]).to_numpy() == pytest.approx(c)
