"""The fit should recover the parameters of simulated GARCH(1,1) data."""
import numpy as np
import pytest

from src.models.garch import fit_garch, log_likelihood, simulate


def test_log_likelihood_hand_value():
    ll = log_likelihood(np.array([0.01, -0.02]), np.array([0.0001, 0.0001]))
    assert ll == pytest.approx(4.8725, abs=1e-4)


def test_recovers_known_parameters():
    omega, alpha, beta = 2e-6, 0.09, 0.89
    fit = fit_garch(simulate(omega, alpha, beta, n=20_000, seed=1))
    assert fit.converged
    assert fit.omega == pytest.approx(omega, rel=0.3)
    assert fit.alpha == pytest.approx(alpha, abs=0.02)
    assert fit.beta == pytest.approx(beta, abs=0.02)
    assert fit.omega > 0 and fit.alpha >= 0 and fit.beta >= 0 and fit.persistence < 1
