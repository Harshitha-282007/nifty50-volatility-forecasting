import numpy as np
import pandas as pd
import pytest

from src.mcs import model_confidence_set


def _losses(shifts, n=600, seed=1):
    rng = np.random.default_rng(seed)
    common = rng.normal(size=n)  # shared component: models face the same shocks
    return pd.DataFrame({f"m{i}": 1.0 + s + 0.3 * common + 0.2 * rng.normal(size=n) for i, s in enumerate(shifts)})


def test_clearly_worse_model_is_eliminated():
    table = model_confidence_set(_losses([0, 0, 0, 0.5]), alpha=0.10, block=5, n_boot=500)
    assert not table.loc["m3", "in_set"]
    assert table.loc["m3", "elimination_order"] == 1
    assert table.loc[["m0", "m1", "m2"], "in_set"].all()


def test_equal_models_are_all_kept():
    table = model_confidence_set(_losses([0, 0, 0, 0]), alpha=0.10, block=5, n_boot=500)
    assert table.in_set.all()


def test_p_values_are_valid_and_ordered_by_elimination():
    table = model_confidence_set(_losses([0, 0.05, 0.2, 0.6]), alpha=0.10, block=5, n_boot=500)
    assert table.mcs_p.between(0, 1).all()
    eliminated = table[table.elimination_order > 0].sort_values("elimination_order")
    assert eliminated.mcs_p.is_monotonic_increasing  # running maximum never decreases


def test_rejects_missing_values_and_single_model():
    with pytest.raises(ValueError):
        model_confidence_set(pd.DataFrame({"a": [1.0, np.nan, 2.0], "b": [1.0, 2.0, 3.0]}))
    with pytest.raises(ValueError):
        model_confidence_set(pd.DataFrame({"a": [1.0, 2.0, 3.0]}))


def test_same_seed_gives_same_answer():
    x = _losses([0, 0.1, 0.4])
    a = model_confidence_set(x, block=5, n_boot=300, seed=7)
    b = model_confidence_set(x, block=5, n_boot=300, seed=7)
    pd.testing.assert_frame_equal(a, b)
