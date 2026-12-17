"""The market data a backtest runs against, and the point-in-time view of it that
strategies get.

``Market`` holds raw market data only: underlying prices and returns, split
factors, shares outstanding, the index universe, the trading/expiry calendar,
and access to option quotes. It makes no trading decisions: which options to
trade, when, and how to hedge are left to the strategy.

Option data is fetched on request from an ``OptionSource`` (WRDS, or a simulated
source in tests) and cached, so a strategy only pays for the options it asks for.

Strategies receive a ``MarketView`` pinned to one date, which refuses any data
after that date, so a strategy cannot look ahead by accident.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np
import pandas as pd

from .calendar import exdate_candidates, last_trading_day

CHAIN_COLUMNS = ["secid", "date", "expiry", "exdate", "cp", "strike", "bid", "ask", "iv", "delta", "open_interest",
                 "optionid"]
HISTORY_COLUMNS = ["optionid", "date", "bid", "ask", "iv", "delta"]


class OptionSource(Protocol):
    """Where option quotes come from. Strikes are in the underlying's price units,
    cp is "C" or "P", and rows are standard (non-adjusted) contracts only."""

    def option_chain(self, date: pd.Timestamp, secids: list, exdates: list | None,
                     max_days: int | None) -> pd.DataFrame:
        """Quotes on ``date`` with columns secid, date, exdate, cp, strike, bid, ask,
        iv, delta, open_interest, optionid; restricted to ``exdates`` if given, else to exdates
        within ``max_days`` calendar days."""

    def option_history(self, optionids: list, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Daily quotes (optionid, date, bid, ask, iv, delta) between start and end."""


@dataclass(frozen=True)
class MarketCalendar:
    """Trading days and listed monthly option expiries (each expiry is the options'
    last trading day). Both are known in advance."""

    trading_days: pd.DatetimeIndex
    expiries: pd.DatetimeIndex

    def next_expiry(self, t: pd.Timestamp, min_days: int = 1) -> pd.Timestamp | None:
        later = self.expiries[self.expiries >= t + pd.Timedelta(days=min_days)]
        return later[0] if len(later) else None

    def trading_days_between(self, t0: pd.Timestamp, t1: pd.Timestamp) -> int:
        """Number of trading days after t0 up to and including t1."""
        d = self.trading_days
        return int(((d > t0) & (d <= t1)).sum())


@dataclass
class Market:
    """Raw market data (one column per security id, one row per trading day):

    closes:        raw closing prices (the units option strikes are quoted in)
    total_returns: daily total returns, including dividends
    adj_factor:    cumulative split adjustment factor; close * adj_factor is
                   continuous through splits
    shares:        shares outstanding
    universe:      t -> security ids of the index universe on date t
    options:       source of option quotes (None if the backtest needs none)
    """

    closes: pd.DataFrame
    total_returns: pd.DataFrame
    index_id: object
    calendar: MarketCalendar
    universe: Callable[[pd.Timestamp], list]
    options: OptionSource | None = None
    adj_factor: pd.DataFrame | None = None
    shares: pd.DataFrame | None = None
    names: dict = field(default_factory=dict)
    max_chain_days: int = 120
    _log_returns: pd.DataFrame | None = field(default=None, repr=False)
    _chains: dict = field(default_factory=dict, repr=False)
    _history: dict = field(default_factory=dict, repr=False)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.closes.index

    @property
    def log_returns(self) -> pd.DataFrame:
        if self._log_returns is None:
            self._log_returns = np.log1p(self.total_returns)
        return self._log_returns

    def view(self, t: pd.Timestamp) -> "MarketView":
        return MarketView(self, pd.Timestamp(t))

    def members(self, t: pd.Timestamp) -> list:
        return list(self.universe(t))

    def returns_between(self, t0: pd.Timestamp, t1: pd.Timestamp) -> pd.DataFrame:
        """Log returns over (t0, t1]."""
        r = self.log_returns
        return r.loc[(r.index > t0) & (r.index <= t1)]

    def adjusted_path(self, sec, t0: pd.Timestamp, t1: pd.Timestamp) -> pd.Series:
        """Closes from t0 to t1 in t0's share units, so a split during the period
        doesn't look like a price jump (options are adjusted for splits too)."""
        px = self.closes[sec].loc[t0:t1].ffill()
        if self.adj_factor is not None and sec in self.adj_factor:
            f = self.adj_factor[sec].loc[t0:t1].ffill().fillna(1.0)
            px = px * f / f.iloc[0]
        return px

    # ------------------------------------------------------------------ options

    def option_chain(self, t: pd.Timestamp, secids=None, expiries=None, max_days: int | None = None,
                     max_moneyness: float | None = None) -> pd.DataFrame:
        """Option quotes on date t (columns: CHAIN_COLUMNS).

        secids:        underlyings (default: the universe on t plus the index)
        expiries:      listed expiries to include (last trading days, e.g. from
                       ``calendar.expiries``); or
        max_days:      include every expiry within this many calendar days
        max_moneyness: keep strikes with |K / S_t - 1| <= this
        """
        if self.options is None:
            raise RuntimeError("this market has no option source")
        if expiries is None and max_days is None:
            raise ValueError("give expiries or max_days")
        if max_days is not None and max_days > self.max_chain_days:
            raise ValueError(f"max_days {max_days} exceeds the data layer's limit of {self.max_chain_days}")
        t = pd.Timestamp(t)
        secids = sorted(set(self.members(t)) | {self.index_id}) if secids is None else sorted(set(secids))
        expiries = None if expiries is None else sorted({pd.Timestamp(e) for e in expiries})
        exdates = None if expiries is None else sorted({d for e in expiries for d in exdate_candidates(e)})

        key = (t, tuple(secids), None if exdates is None else tuple(exdates), max_days)
        if key not in self._chains:
            raw = self.options.option_chain(t, secids, exdates, max_days)
            raw = raw.copy()
            raw["expiry"] = last_trading_day(raw["exdate"], self.calendar.trading_days)
            self._chains[key] = raw.reindex(columns=CHAIN_COLUMNS)
        df = self._chains[key]
        if expiries is not None:
            df = df[df["expiry"].isin(expiries)]
        if max_moneyness is not None:
            spot = df["secid"].map(self.closes.loc[t])
            df = df[(df["strike"] / spot - 1.0).abs() <= max_moneyness]
        return df.reset_index(drop=True)

    def option_history(self, optionids, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Daily quotes (columns: HISTORY_COLUMNS) of the given options."""
        if self.options is None:
            raise RuntimeError("this market has no option source")
        key = (tuple(sorted(set(optionids))), pd.Timestamp(start), pd.Timestamp(end))
        if key not in self._history:
            df = self.options.option_history(list(key[0]), key[1], key[2])
            self._history[key] = df.reindex(columns=HISTORY_COLUMNS)
        return self._history[key]


@dataclass(frozen=True)
class MarketView:
    """The market as seen at the close of date t. Every accessor returns data up to
    and including t only."""

    market: Market
    t: pd.Timestamp

    @property
    def index_id(self):
        return self.market.index_id

    @property
    def calendar(self) -> MarketCalendar:
        return self.market.calendar

    @property
    def names(self) -> dict:
        return self.market.names

    def members(self) -> list:
        return self.market.members(self.t)

    def spot(self) -> pd.Series:
        return self.market.closes.loc[self.t]

    def closes(self) -> pd.DataFrame:
        return self.market.closes.loc[: self.t]

    def returns(self) -> pd.DataFrame:
        return self.market.total_returns.loc[: self.t]

    def shares(self) -> pd.Series | None:
        s = self.market.shares
        if s is None or self.t not in s.index:
            return None
        return s.loc[self.t]

    def option_chain(self, secids=None, expiries=None, max_days: int | None = None,
                     max_moneyness: float | None = None) -> pd.DataFrame:
        return self.market.option_chain(self.t, secids, expiries, max_days, max_moneyness)

    def option_history(self, optionids, start: pd.Timestamp, end: pd.Timestamp | None = None) -> pd.DataFrame:
        end = self.t if end is None else pd.Timestamp(end)
        if end > self.t:
            raise ValueError(f"option history after {self.t.date()} is in the future")
        return self.market.option_history(optionids, start, end)
