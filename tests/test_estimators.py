"""Checks that link the manual GARCH, the arch models and the news impact formulas."""
import numpy as np
import pandas as pd
import pytest

from src.models.arch_models import SCALE, backcast, fit_all
from src.models.garch import fit_garch, simulate


@pytest.fixture(scope="module")
def returns():
    index = pd.bdate_range("2000-01-03", periods=3000)
    return pd.Series(simulate(2e-6, 0.09, 0.89, n=3000, seed=3), index=index)


@pytest.fixture(scope="module")
def fits(returns):
    return fit_all(returns.iloc[:2000])


def test_manual_matches_arch(returns, fits):
    train = returns.iloc[:2000]
    manual = fit_garch(train, backcast=backcast(train))
    arch = fits["GARCH-normal"]
    assert manual.loglik == pytest.approx(arch.loglik, abs=1e-3)
    assert manual.alpha == pytest.approx(arch.params["alpha[1]"], abs=1e-3)
    assert manual.beta == pytest.approx(arch.params["beta[1]"], abs=1e-3)


def test_news_impact_reproduces_arch_recursion(returns, fits):
    for f in fits.values():
        s2 = f.filter(returns).to_numpy()
        step = [f.news_impact(returns.iloc[t - 1], s2[t - 1]) for t in range(1, 200)]
        assert np.allclose(np.array(step, dtype=float) * SCALE**2, s2[1:200] * SCALE**2), f.name


def test_arch_forecasts_use_past_data_only(returns, fits):
    cut = 2500
    altered = returns.copy()
    altered.iloc[cut:] *= 5
    for f in fits.values():
        assert np.allclose(f.filter(returns).iloc[:cut + 1] * 1e4, f.filter(altered).iloc[:cut + 1] * 1e4), f.name
