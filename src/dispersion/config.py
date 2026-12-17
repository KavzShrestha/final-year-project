from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass
class DispersionConfig:
    """Settings for the baseline dispersion strategy, following Driessen,
    Maenhout & Vilkov (2009), section IV, with their option filters (section II)."""

    # Short index straddles worth this index notional (in dollars of underlying):
    # sell notional / I_0 index straddles. Stocks are equally weighted.
    notional: float = 1.0

    # How many stock straddles to buy against the short index straddle:
    #   "vega"        the paper's equation (10): on each stock, just enough to offset
    #                 the index straddle's sensitivity to that stock's variance (about
    #                 sqrt(correlation) straddles per index straddle in total);
    #   "replication" one stock straddle per index straddle, split by index weight.
    stock_sizing: Literal["vega", "replication"] = "vega"
    # Correlation used in the vega sizing: the average pairwise correlation of daily
    # stock returns over this many trading days before entry (the paper uses 1 month).
    corr_window: int = 21

    # Delta hedging, always traded in the index:
    #   "position"  the whole position (index and stock straddles), as in the
    #               paper's equation (11);
    #   "index"     the index straddle only;
    #   "none"      no hedge.
    # "monthly" sets the hedge at entry and holds it to expiry (the paper rebalances
    # monthly); "daily"/"weekly" reset it more often.
    hedge: Literal["position", "index", "none"] = "position"
    hedge_frequency: Literal["daily", "weekly", "monthly"] = "monthly"
    hedge_cost_bps: float = 0.5

    # Options: those expiring at the next monthly expiry (held to maturity, one
    # month per period, as in the paper), at the strike nearest to spot with both
    # a call and a put. Quote filters (the paper's section II): drop zero bids,
    # missing implied vol or delta, zero open interest, calls with delta below
    # min_call_delta and puts with delta above max_put_delta.
    require_open_interest: bool = True
    min_call_delta: float = 0.15
    max_put_delta: float = -0.05
    # Not in the paper: skip an underlying whose nearest strike is further than this
    # from spot, so a straddle is never far from at-the-money.
    max_moneyness: float = 0.05
    # Not in the paper (None = off): skip straddles whose quoted spread is wider
    # than this fraction of mid.
    max_rel_spread: float | None = None

    # Fraction of the quoted half spread paid at entry: 1.0 = sell index options at
    # the bid and buy stock options at the ask (the paper's section VI), 0.0 = mid
    # (its main results). Options are held to expiry, so there is no exit spread.
    fill: float = 1.0

    # Minimum stocks with a usable straddle needed to trade.
    min_stocks: int = 30
