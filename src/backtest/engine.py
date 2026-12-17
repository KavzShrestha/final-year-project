"""A generic engine for option strategies.

For each holding period the strategy chooses (``strategy.schedule``), the engine
gives the strategy a point-in-time view of the market at entry and asks for
positions: individual option contracts plus a hedge policy per underlying. It
then settles them:

  * options expiring by the end of the period settle at intrinsic value;
    options still alive are closed at their quoted mid (less a share of the
    spread);
  * hedges hold -(sum of the options' dollar deltas), reset on the policy's
    schedule (daily, weekly, or only at entry), either in each option's own
    underlying or in another instrument (e.g. stock options hedged with the
    index); hedges in the same instrument are netted;
  * P&L is split into gross, option spread cost and hedge cost, and by the
    groups the strategy labels its legs with (e.g. "index", "stock").

The engine knows nothing about dispersion or about where the data comes from.
P&L is in currency units per unit of the strategy's notional.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd

from data_loader.market import Market, MarketCalendar, MarketView

from .options import HedgeFrequency, bs_delta, bs_price, hedge_holdings, hedge_pnl, intrinsic, rebalance_mask, years_to_expiry


@dataclass
class OptionPosition:
    """quantity options (negative = short) on ``underlying``.

    mid_price:    quoted mid at entry (fair value)
    traded_price: price actually paid (long) or received (short)
    entry_delta:  quoted delta at entry (used for the entry hedge)
    group:        label for P&L attribution (e.g. "index", "stock")
    """

    optionid: object
    underlying: object
    cp: str
    strike: float
    expiry: pd.Timestamp
    quantity: float
    mid_price: float
    traded_price: float
    implied_vol: float = float("nan")
    entry_delta: float = float("nan")
    group: str = ""
    weight: float = 0.0


@dataclass
class HedgePolicy:
    """How to delta-hedge the options on one underlying.

    instrument: what the hedge trades; None = the underlying itself. Otherwise the
                options' dollar delta is hedged with that many dollars of the
                instrument (e.g. stock options hedged with the index).
    """

    frequency: HedgeFrequency = "daily"
    cost_bps: float = 0.0
    instrument: object = None


@dataclass
class Positions:
    legs: list[OptionPosition]
    hedges: dict = field(default_factory=dict)  # underlying -> HedgePolicy
    info: dict = field(default_factory=dict)  # strategy diagnostics saved in the results
    exit_fill: float = 1.0  # share of the half spread paid when closing options before expiry
    # End of the holding period, if the strategy sets it (e.g. the expiry it chose);
    # otherwise the scheduled exit. Scheduled entries before it are skipped.
    exit: pd.Timestamp | None = None


class Strategy(Protocol):
    def schedule(self, calendar: MarketCalendar) -> pd.DataFrame:
        """Candidate holding periods: a DataFrame with columns ``entry`` and ``exit``
        (the exit can be overridden by ``Positions.exit``)."""

    def positions(self, view: MarketView) -> Positions | None:
        """Positions to open at the close of view.t, or None to stay flat."""

    def settle_info(self, positions: Positions, returns: pd.DataFrame, market: Market) -> dict:  # optional
        """Diagnostics once the period is over, from the daily log returns of the
        legs' underlyings over the holding period."""


@dataclass
class BacktestResult:
    periods: pd.DataFrame  # one row per holding period
    legs: pd.DataFrame  # one row per option leg and per hedge, per period

    @property
    def pnl(self) -> pd.Series:
        return self.periods["pnl"]


log = logging.getLogger(__name__)


class Backtester:
    def __init__(self, strategy: Strategy, market: Market):
        self.strategy = strategy
        self.market = market

    # ------------------------------------------------------------- settlement

    def _days_left(self, d: pd.DatetimeIndex, expiry: pd.Timestamp) -> np.ndarray:
        cal = self.market.calendar.trading_days
        return cal.searchsorted(expiry, side="right") - cal.searchsorted(pd.DatetimeIndex(d), side="right")

    def _deltas(self, leg: OptionPosition, path: pd.Series, history: pd.DataFrame | None) -> np.ndarray:
        """The option's delta on each hedge date: the entry quote at entry, quoted
        deltas on later rebalance dates (carried forward over missing days), and
        Black-Scholes at the entry implied vol where no quote exists. Zero once
        the option has expired."""
        dates = path.index[:-1]
        d = pd.Series(np.nan, index=dates)
        h = history[history["optionid"] == leg.optionid] if history is not None and len(history) else None
        if h is not None and len(h):
            d = h.set_index("date")["delta"].reindex(dates)
        if np.isfinite(leg.entry_delta):
            d.iloc[0] = leg.entry_delta
        # Carry quoted deltas over short gaps; with no daily quotes at all, don't
        # stretch the entry delta over the period, use Black-Scholes instead.
        if h is not None and len(h):
            d = d.ffill()
        if d.isna().any():
            sigma = leg.implied_vol if np.isfinite(leg.implied_vol) and leg.implied_vol > 0 else 0.3
            bs = bs_delta(path.to_numpy()[:-1], leg.strike, years_to_expiry(self._days_left(dates, leg.expiry)),
                          sigma, kind=leg.cp)
            d = d.fillna(pd.Series(np.atleast_1d(bs), index=dates))
        d[dates >= leg.expiry] = 0.0
        return d.to_numpy()

    def _close_value(self, leg: OptionPosition, path: pd.Series, t1: pd.Timestamp, history, exit_fill: float):
        """(value per option at the end of the period, exit spread cost per option)."""
        if leg.expiry <= t1:
            s = path.loc[: leg.expiry].iloc[-1]
            return intrinsic(float(s), leg.strike, leg.cp), 0.0
        q = None
        if history is not None and len(history):
            q = history[(history["optionid"] == leg.optionid) & (history["date"] == t1)]
        if q is not None and len(q) and q["bid"].notna().all() and q["ask"].notna().all():
            bid, ask = float(q["bid"].iloc[0]), float(q["ask"].iloc[0])
            return (bid + ask) / 2.0, exit_fill * (ask - bid) / 2.0
        sigma = leg.implied_vol if np.isfinite(leg.implied_vol) and leg.implied_vol > 0 else 0.3
        T = years_to_expiry(self.market.calendar.trading_days_between(t1, leg.expiry))
        return float(bs_price(float(path.iloc[-1]), leg.strike, T, sigma, kind=leg.cp)), 0.0

    def _settle(self, pos: Positions, t0: pd.Timestamp, t1: pd.Timestamp):
        m = self.market
        # Fetch daily quotes only for options that need them: those closed before
        # expiry (for the exit price) and those on underlyings hedged more often
        # than at entry (for their deltas).
        rehedged = {u for u, p in pos.hedges.items() if p.frequency in ("daily", "weekly")}
        need = [leg.optionid for leg in pos.legs if leg.expiry > t1 or leg.underlying in rehedged]
        history = m.option_history(need, t0, t1) if need else None

        totals = {"gross": 0.0, "option_cost": 0.0, "hedge_cost": 0.0}
        by_group: dict = {}
        rows = []
        paths = {u: m.adjusted_path(u, t0, t1) for u in {leg.underlying for leg in pos.legs}}

        for leg in pos.legs:
            path = paths[leg.underlying]
            value, exit_cost = self._close_value(leg, path, t1, history, pos.exit_fill)
            gross = leg.quantity * (value - leg.mid_price)
            cost = abs(leg.quantity) * (abs(leg.traded_price - leg.mid_price) + exit_cost)
            totals["gross"] += gross
            totals["option_cost"] += cost
            by_group[leg.group] = by_group.get(leg.group, 0.0) + gross - cost
            rows.append({"entry": t0, "kind": "option", "underlying": leg.underlying, "optionid": leg.optionid,
                         "cp": leg.cp, "strike": leg.strike, "expiry": leg.expiry, "quantity": leg.quantity,
                         "mid_price": leg.mid_price, "traded_price": leg.traded_price, "close_value": value,
                         "implied_vol": leg.implied_vol, "group": leg.group, "gross": gross, "cost": cost})

        # Dollar deltas to hedge, netted per (instrument, frequency).
        books: dict = {}
        for u, policy in pos.hedges.items():
            legs = [leg for leg in pos.legs if leg.underlying == u]
            if not legs or policy.frequency == "none":
                continue
            path = paths[u]
            dollar = -sum(leg.quantity * self._deltas(leg, path, history) for leg in legs) * path.to_numpy()[:-1]
            inst = u if policy.instrument is None else policy.instrument
            book = books.setdefault((inst, policy.frequency), {"dollar": 0.0, "cost_bps": policy.cost_bps, "groups": set()})
            book["dollar"] = book["dollar"] + dollar
            book["groups"] |= {leg.group for leg in legs}

        for (inst, freq), book in books.items():
            path = paths[inst] if inst in paths else m.adjusted_path(inst, t0, t1)
            held = hedge_holdings(book["dollar"] / path.to_numpy()[:-1], rebalance_mask(len(path) - 1, freq))
            rets = m.total_returns[inst].loc[path.index[1:]].fillna(path.pct_change().iloc[1:])
            pnl, cost = hedge_pnl(path.to_numpy(), held, rets.to_numpy(), book["cost_bps"])
            totals["gross"] += pnl
            totals["hedge_cost"] += cost
            # A hedge covering one group's options counts towards that group;
            # one shared across groups is reported on its own.
            group = next(iter(book["groups"])) if len(book["groups"]) == 1 else "hedge"
            by_group[group] = by_group.get(group, 0.0) + pnl - cost
            rows.append({"entry": t0, "kind": "hedge", "underlying": inst, "group": group, "hedge_frequency": freq,
                         "quantity": held[0], "gross": pnl, "cost": cost})
        return totals, by_group, rows

    # -------------------------------------------------------------------- run

    def run(self) -> BacktestResult:
        period_rows, leg_rows = [], []
        schedule = self.strategy.schedule(self.market.calendar)[["entry", "exit"]]
        n = len(schedule)
        busy_until = None
        for i, (t0, t1) in enumerate(schedule.itertuples(index=False), 1):
            if busy_until is not None and t0 <= busy_until:
                continue  # still holding the previous position
            pos = self.strategy.positions(self.market.view(t0))
            if pos is None or not pos.legs:
                log.info("period %d/%d: %s no trade", i, n, t0.date())
                continue
            if pos.exit is not None:
                t1 = pd.Timestamp(pos.exit)
            busy_until = t1
            log.info("period %d/%d: %s -> %s", i, n, t0.date(), t1.date())
            totals, by_group, rows = self._settle(pos, t0, t1)
            for r in rows:
                r["name"] = self.market.names.get(r["underlying"], r["underlying"])
            leg_rows += rows

            rets = self.market.returns_between(t0, t1)
            row = {
                "entry": t0,
                "exit": t1,
                "days": len(rets),
                "n_legs": len(pos.legs),
                "pnl_gross": totals["gross"],
                "option_cost": totals["option_cost"],
                "hedge_cost": totals["hedge_cost"],
                "cost": totals["option_cost"] + totals["hedge_cost"],
                "pnl": totals["gross"] - totals["option_cost"] - totals["hedge_cost"],
                **{f"{g}_pnl": v for g, v in by_group.items() if g},
                **pos.info,
            }
            if hasattr(self.strategy, "settle_info"):
                underlyings = sorted({leg.underlying for leg in pos.legs}, key=str)
                row.update(self.strategy.settle_info(pos, rets[underlyings], self.market))
            period_rows.append(row)

        periods = pd.DataFrame(period_rows)
        if not periods.empty:
            periods = periods.set_index("entry")
        return BacktestResult(periods=periods, legs=pd.DataFrame(leg_rows))


__all__ = ["Backtester", "BacktestResult", "HedgePolicy", "OptionPosition", "Positions", "Strategy"]
