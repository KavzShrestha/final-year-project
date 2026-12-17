"""Backtest engine: option positions, their settlement and delta hedging
(engine.py, options.py). Strategy- and data-source-agnostic: it reads a
``Market`` (see ``data_loader``) and asks a strategy for its holding periods
and, at each entry, for ``positions(view)``."""

from .engine import Backtester, BacktestResult, HedgePolicy, OptionPosition, Positions, Strategy

__all__ = ["Backtester", "BacktestResult", "HedgePolicy", "OptionPosition", "Positions", "Strategy"]
