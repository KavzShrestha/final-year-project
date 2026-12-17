"""Market calendar facts: trading days and listed monthly option expiries.

These are properties of the market, known in advance, not trading decisions.
How a strategy uses them (e.g. rolling from one monthly expiry to the next) is
up to the strategy.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd


def third_friday(year: int, month: int) -> pd.Timestamp:
    first = date(year, month, 1)
    return pd.Timestamp(first + timedelta(days=(4 - first.weekday()) % 7 + 14))


def monthly_expiries(trading_days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each month's standard (third-Friday) options: the third
    Friday, or the trading day before it when that Friday is a holiday."""
    days = pd.DatetimeIndex(trading_days).sort_values()
    out = []
    if len(days) == 0:
        return pd.DatetimeIndex(out)
    for p in pd.period_range(days[0], days[-1], freq="M"):
        fri = third_friday(p.year, p.month)
        on_or_before = days[days <= fri]
        if fri <= days[-1] and len(on_or_before) and on_or_before[-1].to_period("M") == p:
            out.append(on_or_before[-1])
    return pd.DatetimeIndex(out)


def exdate_candidates(expiry: pd.Timestamp) -> list[pd.Timestamp]:
    """Dates OptionMetrics may list as the exdate of options whose last trading day
    is ``expiry``: the day itself, or a later non-trading day up to the Saturday
    (pre-2015 standard options were listed with a Saturday exdate)."""
    return [expiry + pd.Timedelta(days=k) for k in range(0, 3) if (expiry + pd.Timedelta(days=k)).weekday() <= 5]


def last_trading_day(exdates: pd.Series, trading_days: pd.DatetimeIndex) -> pd.Series:
    """Map OptionMetrics exdates to the options' last trading day (on or before)."""
    days = pd.DatetimeIndex(trading_days).sort_values()
    pos = days.searchsorted(pd.DatetimeIndex(exdates), side="right") - 1
    out = pd.Series(pd.NaT, index=exdates.index, dtype="datetime64[ns]")
    ok = pos >= 0
    out[ok] = days[pos[ok]]
    return out
