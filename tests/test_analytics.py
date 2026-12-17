import numpy as np
import pandas as pd
import pytest

from metrics.analytics import (
    implied_correlation,
    index_variance,
    realised_variance,
)


def test_realised_variance_constant_returns():
    r = pd.Series([0.01] * 21)
    assert realised_variance(r) == pytest.approx(252 * 0.0001)


def test_realised_variance_ignores_nan():
    r = pd.DataFrame({"a": [0.01, np.nan, -0.01]})
    assert realised_variance(r)["a"] == pytest.approx(252 * 0.0001)


@pytest.mark.parametrize("rho", [0.0, 0.25, 0.6, 1.0])
def test_implied_correlation_round_trip(rho):
    rng = np.random.default_rng(1)
    w = rng.random(10)
    w /= w.sum()
    v = rng.uniform(0.02, 0.2, 10)
    idx = index_variance(w, v, rho)
    assert implied_correlation(idx, w, v) == pytest.approx(rho)


def test_perfect_correlation_equal_vols_index_equals_stock_var():
    w = np.full(5, 0.2)
    v = np.full(5, 0.09)
    assert index_variance(w, v, 1.0) == pytest.approx(0.09)
