"""Load market data from WRDS, and cache every query result as parquet.

This module only loads data; it makes no trading decisions.

Sources:
  * CRSP ``crsp.msf`` + ``crsp.stocknames`` (+ ``crsp.msp500list``): the index
    universe. S&P 100 membership history is not complete on WRDS (Compustat's
    has 26 members in 1998, 89 in 2024), so it is approximated. By default
    ("sp500_top100") it is the n largest S&P 500 members by market cap at the
    month-end before each date, among those with listed options: the S&P 100
    is drawn from the S&P 500's largest names, so this is its closest point-in-
    time stand-in. "us_top100" ranks all US common stocks instead. CRSP
    includes delisted firms, so there is no survivorship bias. Linked to OptionMetrics by historical 8-digit CUSIP
    (``crsp.stocknames.ncusip`` -> ``optionm.secnmd.cusip``).
  * OptionMetrics ``optionm.secprd``: closes, total returns, split factors and
    shares outstanding for the index and every stock that is ever in the universe.
  * OptionMetrics ``optionm.opprcdYYYY``: option quotes, fetched on request by
    ``WrdsOptionSource`` (one query per date for chains, per request for
    histories). The yearly tables are views over tables indexed on (date, secid)
    and on optionid, and every query filters on one of those.

Query text never contains '%': the wrds driver reads it as a parameter placeholder.
"""

from __future__ import annotations

import hashlib
import logging
import time
from datetime import date
from functools import partial
from pathlib import Path
from typing import Iterable

import pandas as pd

from .calendar import monthly_expiries
from .config import DataConfig
from .market import Market, MarketCalendar

log = logging.getLogger(__name__)


class WrdsClient:
    """Runs SQL on WRDS (connecting on first use) and caches each result by query text."""

    def __init__(self, username: str | None, cache_dir: Path, refresh: bool = False):
        self.username = username
        self.cache_dir = Path(cache_dir)
        self.refresh = refresh
        self._db = None

    def _connect(self):
        if self._db is None:
            import wrds

            log.info("connecting to WRDS as %s (approve the Duo push if asked)", self.username)
            self._db = wrds.Connection(wrds_username=self.username)
        return self._db

    def query(self, sql: str) -> pd.DataFrame:
        sql = " ".join(sql.split())
        path = self.cache_dir / f"{hashlib.sha1(sql.encode()).hexdigest()[:16]}.parquet"
        if path.exists() and not self.refresh:
            return pd.read_parquet(path)
        db = self._connect()
        log.debug("WRDS query: %s", sql[:200])
        t0 = time.perf_counter()
        df = db.raw_sql(sql)
        secs = time.perf_counter() - t0
        (log.warning if secs > 60 else log.debug)("WRDS query took %.0fs (%d rows): %s", secs, len(df), sql[:120])
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        return df

    def close(self):
        if self._db is not None:
            self._db.close()
            self._db = None


def _sql_list(values: Iterable) -> str:
    out = []
    for v in values:
        if isinstance(v, (pd.Timestamp, date)):
            out.append(f"'{pd.Timestamp(v):%Y-%m-%d}'")
        elif isinstance(v, str):
            out.append("'" + v.replace("'", "''") + "'")
        else:
            out.append(str(int(v)))
    if not out:
        raise ValueError("empty SQL list")
    return ", ".join(out)


def _d(t) -> str:
    return f"'{pd.Timestamp(t):%Y-%m-%d}'"


def _num(df: pd.DataFrame, cols) -> pd.DataFrame:
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df


# ------------------------------------------------------------------ universe


def top_n_members(ranked: pd.DataFrame, link: pd.DataFrame, t: pd.Timestamp, n: int) -> list:
    """The n largest stocks by market cap at the last month-end before t that have
    an OptionMetrics secid.

    ranked: permno, date (month-end), cap -- CRSP market caps.
    link:   permno, secid.
    """
    past = ranked[ranked["date"] < t]
    if past.empty:
        return []
    month = past[past["date"] == past["date"].max()].merge(link, on="permno")
    month = month.sort_values("cap", ascending=False).drop_duplicates("secid")
    return sorted(month["secid"].head(n).astype(int).tolist())


def load_ranked_caps(client: WrdsClient, start, end, buffer: int, sp500_only: bool = True) -> pd.DataFrame:
    """The ``buffer`` largest US common stocks by market cap at each CRSP month-end
    (ranked in SQL, so only the top of each month is downloaded); if
    ``sp500_only``, only stocks in the S&P 500 at that month-end."""
    sp500 = ("join crsp.msp500list s on s.permno = m.permno and m.date between s.start and s.ending"
             if sp500_only else "")
    df = client.query(f"""
        select permno, date, cap from (
            select m.permno, m.date, abs(m.prc) * m.shrout as cap,
                   row_number() over (partition by m.date order by abs(m.prc) * m.shrout desc) as rk
            from crsp.msf m
            join crsp.stocknames n on n.permno = m.permno and m.date between n.namedt and n.nameenddt
            {sp500}
            where m.date between {_d(start)} and {_d(end)} and m.prc is not null and m.shrout > 0
              and n.shrcd in (10, 11) and n.exchcd in (1, 2, 3)
        ) ranked where rk <= {int(buffer)}
    """)
    df = _num(df, ["permno", "cap"]).dropna()
    df["permno"] = df["permno"].astype(int)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_permno_secid_link(client: WrdsClient, permnos: list[int]) -> pd.DataFrame:
    """CRSP permno -> OptionMetrics secid, matched on historical 8-digit CUSIP.
    If a permno matches more than one secid, the one with the latest name record is used."""
    names = client.query(f"""
        select distinct permno, ncusip from crsp.stocknames
        where permno in ({_sql_list(permnos)}) and ncusip is not null
    """)
    names = _num(names, ["permno"]).dropna()
    names["permno"] = names["permno"].astype(int)
    names["ncusip"] = names["ncusip"].astype("string").str[:8]
    om = client.query(f"""
        select secid, effect_date, cusip, ticker from optionm.secnmd
        where cusip in ({_sql_list(sorted(names["ncusip"].dropna().unique().tolist()))})
    """)
    om = _num(om, ["secid"]).dropna(subset=["secid"])
    om["secid"] = om["secid"].astype(int)
    om["effect_date"] = pd.to_datetime(om["effect_date"])
    link = names.merge(om, left_on="ncusip", right_on="cusip")
    link = link.sort_values("effect_date").drop_duplicates("permno", keep="last")
    missing = sorted(set(permnos) - set(link["permno"]))
    if missing:
        log.info("%d of %d large-cap permnos have no OptionMetrics secid (no listed options)",
                 len(missing), len(permnos))
    return link[["permno", "secid", "ticker"]].reset_index(drop=True)


# ------------------------------------------------------------- prices, options


def load_security_prices(client: WrdsClient, secids: list[int], start, end) -> pd.DataFrame:
    df = client.query(f"""
        select secid, date, close, "return" as ret, cfadj, shrout from optionm.secprd
        where secid in ({_sql_list(secids)}) and date between {_d(start)} and {_d(end)}
    """)
    df = _num(df, ["secid", "close", "ret", "cfadj", "shrout"])
    df["secid"] = df["secid"].astype(int)
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = df["close"].abs()  # negative = bid/ask midpoint, as in CRSP
    return df


class WrdsOptionSource:
    """Option quotes from OptionMetrics, in the ``OptionSource`` format. Only
    standard contracts (ss_flag = '0') are returned; strikes are converted from
    OptionMetrics' x1000 units."""

    def __init__(self, client: WrdsClient):
        self.client = client

    def option_chain(self, date: pd.Timestamp, secids: list, exdates: list | None, max_days: int | None) -> pd.DataFrame:
        if exdates is not None:
            when = f"exdate in ({_sql_list(exdates)})"
        else:
            when = f"exdate between {_d(date)} and {_d(date + pd.Timedelta(days=int(max_days)))}"
        df = self.client.query(f"""
            select secid, date, exdate, cp_flag, strike_price, best_bid, best_offer, impl_volatility, delta,
                   open_interest, optionid
            from optionm.opprcd{date.year}
            where date = {_d(date)} and secid in ({_sql_list(secids)}) and {when} and ss_flag = '0'
        """)
        df = _num(df, ["secid", "strike_price", "best_bid", "best_offer", "impl_volatility", "delta", "open_interest",
                       "optionid"])
        return pd.DataFrame({
            "secid": df["secid"].astype(int),
            "date": pd.to_datetime(df["date"]),
            "exdate": pd.to_datetime(df["exdate"]),
            "cp": df["cp_flag"].astype(str).str.upper(),
            "strike": df["strike_price"] / 1000.0,
            "bid": df["best_bid"],
            "ask": df["best_offer"],
            "iv": df["impl_volatility"],
            "delta": df["delta"],
            "open_interest": df["open_interest"],
            "optionid": df["optionid"].astype(int),
        })

    def option_history(self, optionids: list, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        out = []
        for year in range(start.year, end.year + 1):
            lo, hi = max(start, pd.Timestamp(year, 1, 1)), min(end, pd.Timestamp(year, 12, 31))
            out.append(self.client.query(f"""
                select optionid, date, best_bid, best_offer, impl_volatility, delta from optionm.opprcd{year}
                where optionid in ({_sql_list(optionids)}) and date between {_d(lo)} and {_d(hi)}
            """))
        df = _num(pd.concat(out, ignore_index=True), ["optionid", "best_bid", "best_offer", "impl_volatility", "delta"])
        return pd.DataFrame({
            "optionid": df["optionid"].astype(int),
            "date": pd.to_datetime(df["date"]),
            "bid": df["best_bid"],
            "ask": df["best_offer"],
            "iv": df["impl_volatility"],
            "delta": df["delta"],
        })


# --------------------------------------------------------------------- market


def load_market(cfg: DataConfig, refresh: bool = False, client: WrdsClient | None = None) -> Market:
    """Underlying data and the universe are loaded up front; option quotes are
    fetched from WRDS when a strategy asks for them (and cached)."""
    client = client or WrdsClient(cfg.wrds_username, cfg.cache_dir / "wrds", refresh)
    start = pd.Timestamp(cfg.start)
    end = pd.Timestamp(cfg.end) if cfg.end else pd.Timestamp.today().normalize()
    idx = cfg.index_secid

    # Universe: top n by market cap at the month-end before each date (needs the
    # month-end before the start, hence the earlier date).
    ranked = load_ranked_caps(client, start - pd.DateOffset(months=2), end, cfg.universe_buffer,
                              sp500_only=cfg.universe == "sp500_top100")
    link = load_permno_secid_link(client, sorted(ranked["permno"].unique().tolist()))
    secids = sorted(set(link["secid"]) | {idx})
    px = load_security_prices(client, secids, start, end)
    piv = lambda col: px.pivot_table(index="date", columns="secid", values=col, aggfunc="last").sort_index()
    closes, rets, cfadj, shrout = piv("close"), piv("ret"), piv("cfadj"), piv("shrout")
    if idx not in closes:
        raise RuntimeError(f"no OptionMetrics prices for index secid {idx}")
    closes = closes.loc[closes[idx].notna()]
    rets, cfadj, shrout = (x.reindex(closes.index) for x in (rets, cfadj, shrout))

    calendar = MarketCalendar(trading_days=closes.index, expiries=monthly_expiries(closes.index))
    names = link.drop_duplicates("secid", keep="last").set_index("secid")["ticker"].astype(str).to_dict()
    names[idx] = "OEX"
    log.info("market loaded: %s -> %s, %d securities, %d monthly expiries, universe %s",
             closes.index[0].date(), closes.index[-1].date(), closes.shape[1], len(calendar.expiries), cfg.universe)
    return Market(
        closes=closes,
        total_returns=rets.fillna(closes.pct_change()),
        index_id=idx,
        calendar=calendar,
        universe=partial(top_n_members, ranked, link[["permno", "secid"]], n=cfg.n_members),
        options=WrdsOptionSource(client),
        adj_factor=cfadj,
        shares=shrout,
        names=names,
        max_chain_days=cfg.max_chain_days,
    )
