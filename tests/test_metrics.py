import numpy as np
import pandas as pd
import pytest

from metrics.performance import max_drawdown, summarise


def test_max_drawdown():
    pnl = pd.Series([1.0, 2.0, -4.0, 1.0, 3.0])  # equity 1,3,-1,0,3 -> peak 3, trough -1
    assert max_drawdown(pnl) == pytest.approx(-4.0)


def test_drawdown_from_start_counts():
    assert max_drawdown(pd.Series([-1.0, -1.0, 5.0])) == pytest.approx(-2.0)


def test_summarise_basic():
    idx = pd.date_range("2020-01-01", periods=4, freq="MS")
    pnl = pd.Series([1.0, -1.0, 2.0, 2.0], index=idx)
    s = summarise(pnl)
    assert s["n_periods"] == 4
    assert s["hit_rate"] == pytest.approx(0.75)
    assert s["worst_period_date"] == idx[1]
    assert s["sharpe_ann"] == pytest.approx(pnl.mean() / pnl.std() * np.sqrt(12))
