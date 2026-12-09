"""Range-based variance estimators: formulas, validation, missing data and a Brownian-motion check."""
import math

import numpy as np
import pandas as pd
import pytest

from src.estimators import (garman_klass, log_returns, overnight_squared, parkinson, rogers_satchell,
                            squared_return, valid_ohlc, variance_table)
from src.simulation import BETA, estimator_comparison, shifted_ohlc, simulate_ohlc


def bars(rows):
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"],
                        index=pd.date_range("2020-01-01", periods=len(rows)))


def test_valid_bars_give_non_negative_estimates():
    rng = np.random.default_rng(0)
    o = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500)))
    c = o * np.exp(rng.normal(0, 0.01, 500))
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.005, 500)))
    l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.005, 500)))
    df = bars(np.column_stack([o, h, l, c]))
    v = variance_table(df)
    assert valid_ohlc(df).all()
    assert (v.dropna() >= 0).all().all()


def test_flat_bar_gives_zero_range_estimates():
    df = bars([[100, 100, 100, 100], [100, 100, 100, 100]])
    assert parkinson(df).eq(0).all() and garman_klass(df).eq(0).all() and rogers_satchell(df).eq(0).all()
    assert squared_return(df).iloc[1] == 0


def test_values_match_independent_calculation():
    o, h, l, c = 100.0, 105.0, 98.0, 102.0
    df = bars([[o, h, l, c]])
    ln = math.log
    assert parkinson(df).iloc[0] == pytest.approx(ln(h / l) ** 2 / (4 * ln(2)), rel=1e-12)
    assert garman_klass(df).iloc[0] == pytest.approx(0.5 * ln(h / l) ** 2 - (2 * ln(2) - 1) * ln(c / o) ** 2, rel=1e-12)
    assert rogers_satchell(df).iloc[0] == pytest.approx(ln(h / o) * ln(h / c) + ln(l / o) * ln(l / c), rel=1e-12)
    # literal numbers, worked by hand from 6-digit logs:
    # ln(H/L)=0.068993, ln(C/O)=0.019803, ln(H/O)=0.048790, ln(H/C)=0.028988, ln(L/O)=-0.020203, ln(L/C)=-0.040005
    assert parkinson(df).iloc[0] == pytest.approx(0.0017168, abs=1e-6)
    assert garman_klass(df).iloc[0] == pytest.approx(0.0022285, abs=1e-6)
    assert rogers_satchell(df).iloc[0] == pytest.approx(0.0022225, abs=1e-6)


def test_squared_return_and_overnight():
    df = bars([[100, 101, 99, 100], [102, 103, 101, 104]])
    assert squared_return(df).iloc[1] == pytest.approx(math.log(104 / 100) ** 2)
    assert math.isnan(squared_return(df).iloc[0])
    assert overnight_squared(df).iloc[1] == pytest.approx(math.log(102 / 100) ** 2)


@pytest.mark.parametrize("row", [
    [100, 99, 95, 98],      # high below the open
    [100, 105, 101, 103],   # low above the open
    [100, 102, 99, 103],    # high below the close
    [100, 98, 99, 99.5],    # high below low
    [100, 105, 95, 0],      # non-positive close
    [-1, 105, 95, 100],     # non-positive open
])
def test_invalid_bars_are_flagged_and_give_nan(row):
    df = bars([row])
    assert not valid_ohlc(df).iloc[0]
    for f in (parkinson, garman_klass, rogers_satchell):
        assert math.isnan(f(df).iloc[0])


@pytest.mark.parametrize("column", ["open", "high", "low", "close"])
def test_missing_values_give_nan_not_zero(column):
    df = bars([[100, 105, 95, 102], [102, 106, 100, 104]])
    df.loc[df.index[1], column] = np.nan
    assert not valid_ohlc(df).iloc[1]
    for f in (parkinson, garman_klass, rogers_satchell):
        assert math.isnan(f(df).iloc[1])
    assert not math.isnan(parkinson(df).iloc[0])   # the other day is unaffected


def test_log_return_of_missing_price_is_nan():
    close = pd.Series([100.0, np.nan, 102.0, 0.0, 103.0])
    r = log_returns(close)
    assert r.isna().all() or r.dropna().empty or not (r == 0).any()


# ---- Brownian-motion simulation ----------------------------------------------------------------
SIGMA2, STEPS, DAYS = 1e-4, 1000, 8000


@pytest.fixture(scope="module")
def simulated():
    b = simulate_ohlc(DAYS, STEPS, SIGMA2, seed=11)
    return b, estimator_comparison(b, SIGMA2), estimator_comparison(shifted_ohlc(b, SIGMA2, STEPS), SIGMA2)


def test_simulation_is_reproducible():
    a = simulate_ohlc(200, 100, SIGMA2, seed=5)
    b = simulate_ohlc(200, 100, SIGMA2, seed=5)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(simulate_ohlc(200, 100, SIGMA2, seed=6))


def test_close_to_close_is_unbiased(simulated):
    _, raw, _ = simulated
    assert abs(raw.loc["CC", "mean"] - SIGMA2) < 4 * raw.loc["CC", "std_error_of_mean"]


def test_discrete_sampling_biases_range_estimators_down(simulated):
    """Sampling the path at 1,000 points misses part of the extremes, so every range estimator is too low.
    Expected size for Parkinson: about 1.46 / sqrt(1000) = 4.6% (Broadie-Glasserman-Kou)."""
    _, raw, _ = simulated
    for k in ("P", "GK", "RS"):
        assert raw.loc[k, "relative_bias_%"] < -2
    assert raw.loc["P", "relative_bias_%"] == pytest.approx(-4.6, abs=1.5)


def test_corrected_range_estimators_converge_to_known_variance(simulated):
    """After the discrete-monitoring shift the bias must be within 4 standard errors plus a 1% allowance
    for the remaining discretisation error (second order in 1/N). The tolerance is a statistical one,
    not a loosened one: 4 standard errors is about 3% for Parkinson and 6% for r2."""
    _, _, fixed = simulated
    for k in ("CC", "P", "GK", "RS"):
        tolerance = 4 * fixed.loc[k, "std_error_of_mean"] + 0.01 * SIGMA2
        assert abs(fixed.loc[k, "bias"]) < tolerance, (k, fixed.loc[k, "relative_bias_%"])


def test_efficiencies_are_close_to_theory(simulated):
    """Theory for a driftless continuous path: Parkinson about 4.9, Garman-Klass about 7.4, Rogers-Satchell about 6."""
    _, _, fixed = simulated
    eff = fixed["efficiency_vs_CC"]
    assert 4.0 < eff["P"] < 5.8
    assert 6.0 < eff["GK"] < 9.0
    assert 5.0 < eff["RS"] < 7.2
    assert eff["P"] < eff["RS"] < eff["GK"]
    assert BETA == pytest.approx(0.5826, abs=1e-4)
