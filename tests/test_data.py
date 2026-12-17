"""Offline tests of the data layer's pure functions: the calendar, the universe
and ATM straddle selection."""

import pandas as pd

from data_loader import MarketCalendar
from data_loader.calendar import exdate_candidates, last_trading_day, monthly_expiries, third_friday
from data_loader.wrds_loader import _sql_list, top_n_members
from dispersion import choose_expiry, expiry_cycles, filter_quotes, select_atm_straddles

IDX = 109764


# ------------------------------------------------------------------ calendar


def test_third_friday():
    assert third_friday(2024, 3) == pd.Timestamp("2024-03-15")
    assert third_friday(2026, 5) == pd.Timestamp("2026-05-15")


def test_monthly_expiries_move_to_thursday_on_holidays():
    days = pd.bdate_range("2022-01-01", "2022-06-30")
    days = days[days != pd.Timestamp("2022-04-15")]  # Good Friday
    e = monthly_expiries(days)
    assert list(e[:5].strftime("%m-%d")) == ["01-21", "02-18", "03-18", "04-14", "05-20"]


def test_exdates_map_to_last_trading_day():
    fri = pd.Timestamp("2012-03-16")
    assert exdate_candidates(fri) == [fri, pd.Timestamp("2012-03-17")]  # pre-2015 Saturday exdate
    days = pd.bdate_range("2012-03-01", "2012-03-31")
    got = last_trading_day(pd.Series(pd.to_datetime(["2012-03-17", "2012-03-16"])), days)
    assert (got == fri).all()


def test_expiry_cycles_roll_from_one_expiry_to_the_next():
    days = pd.bdate_range("2022-01-01", "2022-06-30")
    c = expiry_cycles(MarketCalendar(days, monthly_expiries(days))).set_index("entry")
    assert c.loc["2022-01-24", "exit"] == pd.Timestamp("2022-02-18")
    assert (c.index[1:] > c["exit"].iloc[:-1].values).all()


# ------------------------------------------------------------------ universe


def test_top_n_members_ranks_by_previous_month_end_cap():
    ranked = pd.DataFrame({
        "permno": [1, 2, 3, 4, 1, 2, 3, 4],
        "date": pd.to_datetime(["2020-01-31"] * 4 + ["2020-02-28"] * 4),
        "cap": [400, 300, 200, 100, 100, 300, 200, 400],
    })
    link = pd.DataFrame({"permno": [1, 2, 3], "secid": [11, 22, 33]})  # permno 4 has no options
    assert top_n_members(ranked, link, pd.Timestamp("2020-02-24"), 2) == [11, 22]
    assert top_n_members(ranked, link, pd.Timestamp("2020-03-23"), 2) == [22, 33]
    assert top_n_members(ranked, link, pd.Timestamp("2019-12-20"), 2) == []


# ----------------------------------------------------------------- selection


def test_select_atm_straddles_picks_nearest_strike_with_both_sides():
    x = pd.Timestamp("2020-02-21")
    rows = [{"secid": 7, "expiry": x, "cp": cp, "strike": float(k), "bid": 1.0, "ask": 1.2, "iv": 0.2,
             "delta": 0.5, "optionid": oid}
            for k, cp, oid in [(95, "C", 1), (95, "P", 2), (100, "C", 3), (105, "C", 5), (105, "P", 6)]]
    spot = pd.Series({7: 101.0})
    out = select_atm_straddles(pd.DataFrame(rows), spot, max_moneyness=0.1)
    # 100 has no put, so the nearest complete straddle is 105 (4 away), not 95 (6 away).
    assert out.loc[7, "strike"] == 105.0
    assert (out.loc[7, "call_id"], out.loc[7, "put_id"]) == (5, 6)
    assert select_atm_straddles(pd.DataFrame(rows), spot, max_moneyness=0.02).empty


def test_sql_lists_never_contain_percent():
    s = _sql_list([1, 2, pd.Timestamp("2020-01-02"), "O'X"])
    assert s == "1, 2, '2020-01-02', 'O''X'"
    assert "%" not in s


# ------------------------------------------------- the paper's option choice


def _quotes(rows):
    base = {"bid": 1.0, "ask": 1.2, "iv": 0.2, "open_interest": 10.0}
    out = []
    for i, (sec, exp, k, cp, delta) in enumerate(rows):
        out.append({**base, "secid": sec, "expiry": pd.Timestamp(exp), "strike": float(k), "cp": cp,
                    "delta": delta, "optionid": i})
    return pd.DataFrame(out)


def test_filter_quotes_applies_the_papers_filters():
    q = _quotes([(1, "2020-02-21", 100, "C", 0.5), (1, "2020-02-21", 130, "C", 0.05),
                 (1, "2020-02-21", 70, "P", -0.01), (1, "2020-02-21", 100, "P", -0.5)])
    q.loc[3, "open_interest"] = 0
    kept = filter_quotes(q)
    assert kept["optionid"].tolist() == [0]


def test_choose_expiry_takes_the_most_matched_strikes_within_the_window():
    t = pd.Timestamp("2020-01-21")
    rows = []
    for k in (95, 100, 105):
        rows += [(1, "2020-02-21", k, "C", 0.5), (1, "2020-02-21", k, "P", -0.5)]
    for k in (90, 95, 100, 105, 110):
        rows += [(1, "2020-03-20", k, "C", 0.5), (1, "2020-03-20", k, "P", -0.5)]
        rows += [(1, "2020-01-31", k, "C", 0.5), (1, "2020-01-31", k, "P", -0.5)]  # only 10 days away
    q = _quotes(rows)
    assert choose_expiry(q, t, 1, 14, 60) == pd.Timestamp("2020-03-20")
    assert choose_expiry(q, t, 1, 14, 45) == pd.Timestamp("2020-02-21")
    assert choose_expiry(q, t, 1, 70, 90) is None
