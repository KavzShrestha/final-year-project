import numpy as np
import pandas as pd
import pytest

from backtest import Backtester, HedgePolicy, OptionPosition, Positions
from data_loader import Market, MarketCalendar
from data_loader.calendar import monthly_expiries


# ---------------------------------------------------------------- engine only


def tiny_market(closes=None):
    dates = pd.bdate_range("2021-01-04", "2021-03-31")
    if closes is None:
        lp = np.cumsum([0.0] + [0.01 * (-1) ** i for i in range(len(dates) - 1)])
        closes = 100 * np.exp(lp)
    prices = pd.DataFrame({"X": closes}, index=dates)
    cal = MarketCalendar(dates, monthly_expiries(dates))
    return Market(prices, prices.pct_change(), "X", cal, universe=lambda t: ["X"])


class OneOption:
    """Strategy holding one option per period: [entry, exit] = [dates[a], dates[b]]."""

    def __init__(self, cp="C", quantity=1.0, mid=3.0, traded=3.5, delta=0.5, hedge=None):
        self.cp, self.q, self.mid, self.traded, self.delta, self.hedge = cp, quantity, mid, traded, delta, hedge

    def schedule(self, calendar):
        d = calendar.trading_days
        return pd.DataFrame({"entry": [d[5], d[30]], "exit": [d[25], d[50]]})

    def positions(self, view):
        t = view.t
        d = view.calendar.trading_days
        exit_ = d[d > t][19]  # the period's exit (20 trading days later)
        k = float(view.spot()["X"])
        leg = OptionPosition("o1", "X", self.cp, k, exit_, self.q, self.mid, self.traded, entry_delta=self.delta)
        hedges = {"X": HedgePolicy(self.hedge, 0.0)} if self.hedge else {}
        return Positions([leg], hedges)


def test_engine_settles_options_at_intrinsic_value():
    m = tiny_market()
    res = Backtester(OneOption("C"), m).run()
    assert len(res.periods) == 2
    for t0, row in res.periods.iterrows():
        s0, s1 = m.closes.loc[t0, "X"], m.closes.loc[row["exit"], "X"]
        assert row["pnl_gross"] == pytest.approx(max(s1 - s0, 0.0) - 3.0)
        assert row["option_cost"] == pytest.approx(0.5)
        assert row["pnl"] == pytest.approx(max(s1 - s0, 0.0) - 3.5)


def test_monthly_hedge_is_set_at_entry_and_held():
    closes = np.linspace(100, 120, 63)  # steady rise
    m = tiny_market(closes)
    res = Backtester(OneOption("C", delta=0.5, hedge="monthly"), m).run()
    hedge = res.legs[res.legs["kind"] == "hedge"].iloc[0]
    t0, t1 = res.periods.index[0], res.periods["exit"].iloc[0]
    # Short 0.5 units from entry to exit, never adjusted.
    assert hedge["gross"] == pytest.approx(-0.5 * (m.closes.loc[t1, "X"] - m.closes.loc[t0, "X"]))


def test_split_during_holding_period_is_not_a_price_jump():
    m = tiny_market()
    t0, t1 = m.dates[5], m.dates[25]
    split = m.closes.index[15]
    m.closes.loc[m.closes.index >= split] /= 2
    m.adj_factor = pd.DataFrame({"X": np.where(m.closes.index >= split, 2.0, 1.0)}, index=m.closes.index)
    path = m.adjusted_path("X", t0, t1)
    assert path.iloc[-1] == pytest.approx(2 * m.closes.loc[t1, "X"])


# ---------------------------------------------------------- cross hedges, exits


def two_asset_market():
    dates = pd.bdate_range("2021-01-04", "2021-03-31")
    x = 100 * np.exp(np.linspace(0, 0.10, len(dates)))
    prices = pd.DataFrame({"X": x, "Y": 2 * x}, index=dates)
    cal = MarketCalendar(dates, monthly_expiries(dates))
    return Market(prices, prices.pct_change(), "X", cal, universe=lambda _t: ["X", "Y"])


class CrossHedged:
    """One call on Y, its delta hedged in X; holds to an exit it chooses itself."""

    def __init__(self, hold):
        self.hold = hold

    def schedule(self, calendar):
        d = calendar.trading_days
        return pd.DataFrame({"entry": [d[1], d[5], d[30]], "exit": [d[10], d[15], d[40]]})

    def positions(self, view):
        d = view.calendar.trading_days
        exit_ = d[d > view.t][self.hold - 1]
        leg = OptionPosition("o", "Y", "C", float(view.spot()["Y"]), exit_, 1.0, 5.0, 5.0, entry_delta=0.5)
        return Positions([leg], {"Y": HedgePolicy("monthly", 0.0, instrument="X")}, exit=exit_)


def test_hedge_in_another_instrument_matches_dollar_delta():
    m = two_asset_market()
    res = Backtester(CrossHedged(hold=20), m).run()
    t0, t1 = res.periods.index[0], res.periods["exit"].iloc[0]
    hedge = res.legs[res.legs["kind"] == "hedge"].iloc[0]
    assert hedge["underlying"] == "X"
    # Short 0.5 x Y_0 dollars of X, i.e. 0.5 * Y_0 / X_0 = 1 unit of X.
    assert hedge["quantity"] == pytest.approx(-1.0)
    assert hedge["gross"] == pytest.approx(-(m.closes.loc[t1, "X"] - m.closes.loc[t0, "X"]))


def test_strategy_exit_skips_overlapping_entries():
    m = two_asset_market()
    res = Backtester(CrossHedged(hold=20), m).run()
    d = m.dates
    # Entered at d[1] and held 20 days (to d[21]), so d[5] is skipped; d[30] trades.
    assert list(res.periods.index) == [d[1], d[30]]
    assert res.periods["exit"].iloc[0] == d[21]
