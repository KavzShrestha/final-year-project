"""Variance and correlation formulas used by the dispersion strategy.

All variances are annualised and in decimal units (0.04 = 20% vol).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def realised_variance(log_returns: pd.DataFrame | pd.Series | np.ndarray) -> pd.Series | float:
    """Annualised realised variance: 252/n * sum(r^2), the variance-swap convention
    (zero mean). NaNs are ignored per column."""
    if isinstance(log_returns, np.ndarray):
        r = log_returns[~np.isnan(log_returns)]
        return TRADING_DAYS * float(np.mean(r**2))
    sq = log_returns.pow(2)
    return TRADING_DAYS * sq.mean()


def _cross_term(weights: np.ndarray, vols: np.ndarray) -> float:
    """sum_{i != j} w_i w_j s_i s_j."""
    ws = weights * vols
    return float(ws.sum() ** 2 - (ws**2).sum())


def implied_correlation(index_var: float, weights, stock_vars) -> float:
    """Average correlation that makes the stock variances add up to the index variance:

        rho = (s_I^2 - sum w_i^2 s_i^2) / sum_{i != j} w_i w_j s_i s_j

    Used both for implied correlation (implied inputs) and realised correlation
    (realised inputs).
    """
    w = np.asarray(weights, dtype=float)
    v = np.asarray(stock_vars, dtype=float)
    s = np.sqrt(v)
    own = float(((w * s) ** 2).sum())
    cross = _cross_term(w, s)
    if cross <= 0:
        return float("nan")
    return (index_var - own) / cross


def index_variance(weights, stock_vars, rho: float) -> float:
    """Index variance from stock variances and one average correlation
    (the inverse of :func:`implied_correlation`)."""
    w = np.asarray(weights, dtype=float)
    s = np.sqrt(np.asarray(stock_vars, dtype=float))
    return float(((w * s) ** 2).sum() + rho * _cross_term(w, s))
