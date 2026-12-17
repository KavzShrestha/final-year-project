"""Performance metrics for a series of per-period P&L.

P&L is a fraction of the index notional, so metrics are reported in basis points
of notional (P&L x 10,000). The Sharpe ratio doesn't depend on units.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BPS = 10_000


def max_drawdown(pnl: pd.Series) -> float:
    """Largest peak-to-trough fall in cumulative P&L (returned as a negative number)."""
    equity = pnl.cumsum()
    peak = np.maximum.accumulate(np.concatenate([[0.0], equity.values]))[1:]
    return float((equity.values - peak).min()) if len(equity) else 0.0


def summarise(pnl: pd.Series, periods_per_year: int = 12) -> dict:
    pnl = pnl.dropna()
    if pnl.empty:
        return {"n_periods": 0}
    std = pnl.std(ddof=1)
    return {
        "n_periods": int(len(pnl)),
        "mean_pnl": float(pnl.mean()),
        "vol_pnl": float(std),
        "sharpe_ann": float(pnl.mean() / std * np.sqrt(periods_per_year)) if std > 0 else float("nan"),
        "hit_rate": float((pnl > 0).mean()),
        "skew": float(pnl.skew()),
        "worst_period": float(pnl.min()),
        "worst_period_date": pnl.idxmin(),
        "best_period": float(pnl.max()),
        "total_pnl": float(pnl.sum()),
        "max_drawdown": max_drawdown(pnl),
    }


def format_summary(stats: dict) -> str:
    money = {"mean_pnl", "vol_pnl", "worst_period", "best_period", "total_pnl", "max_drawdown"}
    lines = []
    for k, v in stats.items():
        if k in money:
            lines.append(f"{k:>18}: {v * BPS:10.2f} bps")
        elif isinstance(v, float):
            lines.append(f"{k:>18}: {v:10.3f}")
        else:
            lines.append(f"{k:>18}: {v}")
    return "\n".join(lines)
