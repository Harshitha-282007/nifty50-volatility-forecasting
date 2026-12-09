"""Changing day t and later must not change any forecast up to and including day t."""
import numpy as np
import pandas as pd

from src.models.baselines import ewma, hist_var
from src.models.garch import simulate, variance_recursion


def test_forecasts_use_past_data_only():
    r = pd.Series(simulate(2e-6, 0.09, 0.89, n=1000))
    cut = 600
    altered = r.copy()
    altered.iloc[cut:] *= 100

    models = [lambda s: hist_var(s**2),
              lambda s: ewma(s**2, 0.94),
              lambda s: pd.Series(variance_recursion((2e-6, 0.09, 0.89), s, 1e-4))]
    for model in models:
        assert np.allclose(model(r).iloc[20:cut + 1], model(altered).iloc[20:cut + 1])
