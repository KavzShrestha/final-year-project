"""The baseline's choices of what to trade: entry dates, the option quote filters
of Driessen, Maenhout & Vilkov (2009, section II), and the ATM straddle on each
underlying. ``choose_expiry`` (the paper's maturity choice for its daily
implied-variance data) is not used by the baseline, which trades the next
monthly expiry, but is available to variants."""

from __future__ import annotations

import pandas as pd

from data_loader.market import MarketCalendar

STRADDLE_COLUMNS = ["strike", "expiry", "call_id", "put_id", "call_bid", "call_ask", "put_bid", "put_ask",
                    "call_iv", "put_iv", "call_delta", "put_delta"]


def expiry_cycles(calendar: MarketCalendar) -> pd.DataFrame:
    """Entry dates: the first trading day after each monthly expiry, with the next
    expiry as the default exit."""
    days, exps = calendar.trading_days, calendar.expiries
    rows = []
    for prev, nxt in zip(exps[:-1], exps[1:]):
        after = days[days > prev]
        if len(after) and after[0] < nxt:
            rows.append({"entry": after[0], "exit": nxt})
    return pd.DataFrame(rows, columns=["entry", "exit"])


def filter_quotes(chain: pd.DataFrame, require_open_interest: bool = True, min_call_delta: float = 0.15,
                  max_put_delta: float = -0.05) -> pd.DataFrame:
    """The paper's quote filters: drop zero bids, crossed quotes, missing implied
    vol or delta, zero open interest, and calls/puts of extreme moneyness."""
    c = chain
    ok = (c["bid"] > 0) & (c["ask"] >= c["bid"]) & c["iv"].notna() & c["delta"].notna()
    if require_open_interest:
        ok &= c["open_interest"].fillna(0) > 0
    ok &= ~((c["cp"] == "C") & (c["delta"] < min_call_delta))
    ok &= ~((c["cp"] == "P") & (c["delta"] > max_put_delta))
    return c[ok]


def matched_strikes(chain: pd.DataFrame) -> pd.Series:
    """Number of strikes with both a call and a put, per (expiry, secid)."""
    sides = chain.groupby(["expiry", "secid", "strike"])["cp"].nunique()
    return (sides == 2).groupby(level=["expiry", "secid"]).sum()


def choose_expiry(chain: pd.DataFrame, t: pd.Timestamp, n_underlyings: int, min_days: int, max_days: int):
    """The expiry between min_days and max_days calendar days after t with the
    largest average number of matched call/put strikes per underlying (the
    nearer one on a tie), or None."""
    days = (chain["expiry"] - t).dt.days
    c = chain[(days >= min_days) & (days <= max_days)]
    if c.empty:
        return None
    avg = matched_strikes(c).groupby(level="expiry").sum() / max(n_underlyings, 1)
    return min(avg[avg == avg.max()].index)


def select_atm_straddles(chain: pd.DataFrame, spot: pd.Series, max_moneyness: float) -> pd.DataFrame:
    """For each underlying in an option chain (one date, one expiry), the straddle
    at the listed strike nearest to spot. Only strikes with both a call and a put
    quoted count; duplicate contracts keep the tightest quote; underlyings whose
    nearest strike is further than ``max_moneyness`` from spot are skipped.

    Returns one row per underlying (index: secid) with STRADDLE_COLUMNS.
    """
    empty = pd.DataFrame(columns=STRADDLE_COLUMNS, index=pd.Index([], name="secid"))
    if chain.empty:
        return empty
    c = chain.copy()
    c["spread"] = c["ask"] - c["bid"]
    c = c.sort_values("spread").drop_duplicates(["secid", "expiry", "cp", "strike"])
    keep = ["optionid", "bid", "ask", "iv", "delta"]
    calls = c[c["cp"] == "C"].set_index(["secid", "expiry", "strike"])[keep]
    puts = c[c["cp"] == "P"].set_index(["secid", "expiry", "strike"])[keep]
    pair = calls.merge(puts, left_index=True, right_index=True, suffixes=("_c", "_p")).reset_index()
    if pair.empty:
        return empty
    pair["dist"] = (pair["strike"] / pair["secid"].map(spot) - 1.0).abs()
    pair = pair[pair["dist"] <= max_moneyness].sort_values("dist").drop_duplicates("secid")
    out = pd.DataFrame({
        "secid": pair["secid"], "strike": pair["strike"], "expiry": pair["expiry"],
        "call_id": pair["optionid_c"], "put_id": pair["optionid_p"],
        "call_bid": pair["bid_c"], "call_ask": pair["ask_c"], "put_bid": pair["bid_p"], "put_ask": pair["ask_p"],
        "call_iv": pair["iv_c"], "put_iv": pair["iv_p"], "call_delta": pair["delta_c"], "put_delta": pair["delta_p"],
    })
    return out.set_index("secid").sort_index()
