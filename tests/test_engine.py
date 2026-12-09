"""Week 4: the walk-forward engine has no look-ahead, and the data and config are what the plan says."""
import numpy as np
import pandas as pd
import pytest

from src import engine
from src.data import ROOT, load_config, load_engine_data, load_oos, load_periods
from src.models.baselines import ewma
from src.models.engine_models import EwmaModel, GarchModel, GjrTModel, HarModel, Hv20Model, VixOnlyModel, default_models
from src.models.garch import fit_garch, mean_forecast, simulate
from src.models.har import har_target
from src.run_questions import garch_forecast


def make_data(n=1700, seed=3):
    """Simulated GARCH(1,1) returns with matching range and VIX series."""
    r = simulate(2e-6, 0.09, 0.89, n=n, seed=seed)
    idx = pd.bdate_range("2012-01-02", periods=n)
    r = pd.Series(r, index=idx)
    rng = np.random.default_rng(seed)
    smooth = (r**2).ewm(alpha=0.06, adjust=False).mean()
    return pd.DataFrame({"r": r, "r2": r**2,
                         "parkinson": r**2 * rng.lognormal(-0.3, 0.6, n),
                         "vix_close": 100 * np.sqrt(252 * smooth) * rng.lognormal(0, 0.1, n)})


@pytest.fixture(scope="module")
def sim():
    return make_data()


def run_small(sim, models, **kw):
    start, end = sim.index[1500], sim.index[1565]
    return engine.walk_forward(models, sim, (1, 5), start, end, **kw)


# ---------------------------------------------------------------- engine structure

def test_month_blocks_are_consecutive_single_months(sim):
    blocks = engine.month_blocks(sim.index, sim.index[1500], sim.index[1565])
    assert sum(len(b) for b in blocks) == 66
    for b in blocks:
        assert len({(d.year, d.month) for d in b}) == 1
    flat = blocks[0].append(blocks[1:])
    assert flat.is_monotonic_increasing and flat.is_unique


def test_parameters_use_only_data_before_the_month(sim):
    seen = []

    class Spy(Hv20Model):
        name = "SPY"

        def fit(self, data, horizons=None):
            seen.append(("fit", data.index.min(), data.index.max()))

        def forecast(self, data, h):
            seen.append(("forecast", data.index.min(), data.index.max()))
            return super().forecast(data, h)

    forecasts, log = run_small(sim, [Spy()], causal_check=False)
    fits = [s for s in seen if s[0] == "fit"]
    for (_, start, end), refit in zip(fits, log.refit_date):
        assert end < refit                                           # estimated before the month began
        assert sim.index.get_loc(end) == sim.index.get_loc(refit) - 1  # on the previous close exactly
        assert start == sim.index[0]                                 # expanding window
    last_origin = forecasts.index.get_level_values("origin").max()
    assert max(s[2] for s in seen if s[0] == "forecast") == last_origin


def test_rolling_window_has_fixed_length(sim):
    _, log = run_small(sim, [Hv20Model()], window=1000)
    assert (log.train_obs == 1000).all()
    assert ((log.train_end - log.train_start) > pd.Timedelta(days=900)).all()


def test_too_short_training_window_is_refused(sim):
    with pytest.raises(ValueError, match="training days"):
        run_small(sim, [Hv20Model()], min_train=1600)


def test_every_model_has_a_forecast_on_every_origin(sim):
    forecasts, _ = run_small(sim, [GarchModel(), EwmaModel(), Hv20Model(), VixOnlyModel(), HarModel(False), HarModel(True)])
    assert len(forecasts) == 66 * 2
    assert not forecasts.isna().any().any()
    assert (forecasts > 0).all().all()


# ---------------------------------------------------------------- look-ahead

def test_changing_the_future_does_not_change_earlier_forecasts(sim):
    models = lambda: [GarchModel(), EwmaModel(), Hv20Model(), VixOnlyModel(), HarModel(False), HarModel(True)]
    base, _ = run_small(sim, models())
    cut = sim.index[1530]                                    # in the middle of a month
    altered = sim.copy()
    altered.loc[altered.index > cut] *= 50
    other, _ = run_small(altered, models())
    origin = base.index.get_level_values("origin")
    keep = origin <= cut
    pd.testing.assert_frame_equal(base[keep], other[keep])
    assert not np.allclose(base[~keep], other[~keep])        # the alteration does matter later


def test_a_model_that_peeks_is_caught(sim):
    class Peeker(Hv20Model):
        name = "PEEK"

        def forecast(self, data, h):
            return har_target(data.r2, h).fillna(data.r2.mean())   # reads the future

    with pytest.raises(engine.LeakageError):
        run_small(sim, [Peeker()])


def test_shifting_the_target_one_day_collapses_a_leaky_model_but_not_an_honest_one(sim):
    class Oracle(Hv20Model):
        name = "ORACLE"

        def forecast(self, data, h):
            return har_target(data.r2, h).fillna(data.r2.mean())

    models = [GarchModel(), EwmaModel(), Oracle()]
    forecasts, _ = run_small(sim, models, causal_check=False)       # let the cheat through on purpose
    table = forecasts.join(engine.build_targets(sim, (1, 5)))
    d = engine.shift_diagnostic(table).set_index(["h", "model"])
    assert d.loc[(1, "ORACLE"), "MSE_ratio"] > 10
    assert d.loc[(1, "ORACLE"), "QLIKE_change"] > 0.3
    for m in ("GARCH", "EWMA"):
        assert d.loc[(1, m), "MSE_ratio"] < 1.5
        assert abs(d.loc[(1, m), "QLIKE_change"]) < 0.3


def test_targets_are_built_from_future_returns_only(sim):
    t = engine.build_targets(sim, (1, 5))
    i = 100
    d0 = sim.index[i]
    assert t.loc[(d0, 1), "target_r2"] == pytest.approx(sim.r2.iloc[i + 1])
    assert t.loc[(d0, 5), "target_r2"] == pytest.approx(sim.r2.iloc[i + 1: i + 6].mean())
    assert t.xs(5, level="h").target_r2.iloc[-5:].isna().all()       # incomplete windows are NaN, not zero


# ---------------------------------------------------------------- the models themselves

def test_ewma_model_matches_baseline_after_burn_in(sim):
    mine = EwmaModel().forecast(sim, 1)
    ref = ewma(sim.r2, 0.94).shift(-1)
    assert np.allclose(mine.iloc[400:-1], ref.iloc[400:-1], rtol=1e-9)


def test_garch_mean_forecast_matches_the_earlier_implementation(sim):
    fit = fit_garch(sim.r.iloc[:1200])
    r = sim.r.iloc[:1500]
    for h in (1, 5, 22):
        old = garch_forecast(fit, fit.filter(r), h)
        assert np.allclose(mean_forecast(fit, r, h).iloc[:-1], old.iloc[:-1], rtol=1e-12)
    assert np.isfinite(mean_forecast(fit, r, 5).iloc[-1])           # the last origin gets a forecast too


def test_gjr_one_step_forecast_equals_the_filtered_variance(sim):
    m = GjrTModel()
    m.fit(sim.iloc[:1200], (1,))
    r = sim.r.iloc[:1500]
    one = m.fit_.mean_forecast(r, 1)
    assert np.allclose(one.iloc[:-1], m.fit_.filter(r).shift(-1).iloc[:-1], rtol=1e-6)
    assert m.fit_.mean_forecast(r, 22).iloc[-1] > 0


def test_engine_garch_recovers_simulated_parameters():
    n = 15_000
    df = pd.DataFrame({"r": simulate(2e-6, 0.09, 0.89, n=n, seed=11)}, index=pd.bdate_range("1990-01-01", periods=n))
    m = GarchModel()
    m.fit(df, (1,))
    assert m.fit_.alpha == pytest.approx(0.09, abs=0.02)
    assert m.fit_.beta == pytest.approx(0.89, abs=0.02)
    assert m.fit_.omega == pytest.approx(2e-6, rel=0.35)


def test_har_recovers_a_known_har_process():
    """Simulate v_t with a known monthly-average dynamic and check the HAR slope on the monthly term."""
    rng = np.random.default_rng(5)
    n = 6000
    v = np.empty(n)
    v[:22] = 1e-4
    for t in range(22, n):
        v[t] = 2e-5 + 0.2 * v[t - 1] + 0.3 * v[t - 5:t].mean() + 0.4 * v[t - 22:t].mean()
        v[t] *= rng.lognormal(-0.02, 0.2)
    df = pd.DataFrame({"r2": v, "vix_close": 15.0}, index=pd.bdate_range("1990-01-01", periods=n))
    m = HarModel(False)
    m.fit(df, (1,))
    p = m.fits_[1].result.params
    assert p["w"] + p["m"] + p["d"] == pytest.approx(0.9, abs=0.12)   # total persistence recovered (windows overlap)
    assert p["d"] > 0 and p["m"] > 0


def test_vix_only_constant_uses_training_data_only(sim):
    m = VixOnlyModel()
    m.fit(sim.iloc[:1000], (5,))
    changed = sim.copy()
    changed.iloc[1000:] *= 10
    m2 = VixOnlyModel()
    m2.fit(changed.iloc[:1000], (5,))
    assert m.c_[5] == m2.c_[5]


# ---------------------------------------------------------------- real data: timing and config

def test_vix_and_nifty_closes_are_aligned_on_the_same_date():
    d = load_engine_data()
    dv = np.log(d.vix_close).diff()
    corr = {lag: d.r.corr(dv.shift(lag)) for lag in (-2, -1, 0, 1, 2)}
    assert corr[0] < -0.3                                            # falls and VIX rises happen the same day
    assert all(abs(corr[0]) > 2 * abs(corr[k]) for k in (-2, -1, 1, 2)), corr
    day = pd.Timestamp("2024-06-04")                                 # election-result sell-off
    assert d.r.loc[day] < -0.05 and dv.loc[day] > 0.15      # VIX jumps on the same day as the fall


def test_engine_data_is_complete_and_dated_at_the_close():
    d = load_engine_data()
    assert not d.isna().any().any()
    raw = pd.read_csv(ROOT / "data" / "processed" / "merged_daily.csv", index_col="date", parse_dates=True)
    same_day = raw.vix_close.reindex(d.index)
    assert (d.vix_close[same_day.notna()] == same_day.dropna()).all()  # the VIX of day t, not t-1


def test_config_holds_the_frozen_out_of_sample_dates():
    cfg = load_config()
    start, end = map(pd.Timestamp, load_oos())
    assert start < end
    assert str(start.date()) == load_periods()[2]                    # one test start for the whole project
    assert end <= load_engine_data().index[-1]
    assert cfg["engine"]["reestimate"] == "monthly" and cfg["engine"]["window"] == "expanding"
    assert load_periods()[0] < str(start.date())
    for key in ("models", "combination", "losses", "tests", "subperiods", "strategy"):
        assert key in cfg


def test_configured_models_match_the_code():
    cfg = load_config()
    names = [m.name for m in default_models()] + [cfg["combination"]["name"]]
    assert names == cfg["models"]
    assert set(cfg["combination"]["members"]) <= set(names[:-1])
    assert cfg["ewma_lambda"] == 0.94 and cfg["vix_day_count"] == 252


def test_every_model_has_enough_training_data_at_the_first_origin():
    d = load_engine_data()
    start, _ = load_oos()
    assert d.index.get_loc(d.index[d.index >= pd.Timestamp(start)][0]) >= load_config()["engine"]["min_train_obs"]


def test_har_floor_is_the_quietest_training_month_and_is_reported(sim):
    m = HarModel(True)
    train = sim.iloc[:1200]
    m.fit(train, (1, 5))
    month = train.r2.rolling(22).mean().min()
    for h in (1, 5):
        assert m.fits_[h].floor == pytest.approx(month)
    window = sim.iloc[:1400]
    raw = m.fits_[1].raw_predict(m._features(window).dropna())
    assert not m.floored(window, 1).iloc[40:].any()                  # nothing floored in this calm simulation
    m.fits_[1].floor = float(raw.median())                           # raise the floor: half the days must use it
    flag = m.floored(window, 1)
    f = m.forecast(window, 1).dropna()
    assert 0.4 < flag.iloc[40:].mean() < 0.6
    assert (f >= m.fits_[1].floor - 1e-15).all()
    assert np.allclose(f[flag.reindex(f.index)], m.fits_[1].floor)
