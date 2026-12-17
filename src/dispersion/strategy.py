"""Baseline dispersion trade with ATM straddles, after Driessen, Maenhout & Vilkov
(2009), "The Price of Correlation Risk", section IV.

Monthly, between option expiration dates ("monthly non-overlapping returns of
holding options to their maturity date", section IV.B): on the first trading
day after each monthly expiry,

  1. Option choice. Take the options expiring at the next monthly expiry (about
     one month away), drop quotes with a zero bid, missing implied vol or delta,
     zero open interest or extreme deltas (the paper's section II filters), and
     on each underlying take the straddle at the strike nearest to spot that has
     both a call and a put.
  2. Sell notional / I_0 index straddles.
  3. Buy straddles on each member, equally weighted, sized by equation (10): on
     stock i, just enough to cancel the index straddle's exposure to stock i's
     variance, using Black-Scholes vegas at the straddles' implied vols and the
     past month's average pairwise correlation. That leaves the position exposed
     to correlation only (about sqrt(correlation) stock straddles per index
     straddle in total, ~0.58 in the paper).
  4. Delta-hedge the whole position with the index (equation 11), set at entry
     and held, and hold everything to expiry.

The short index straddles earn the correlation risk premium when index options
are priced for more correlation than is then realised.

Everything here is a trading decision; the market data comes from the
``MarketView`` the engine passes in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.engine import HedgePolicy, OptionPosition, Positions
from backtest.options import bs_vega, years_to_expiry
from data_loader.market import Market, MarketCalendar, MarketView
from metrics.analytics import implied_correlation, realised_variance

from .config import DispersionConfig
from .selection import expiry_cycles, filter_quotes, select_atm_straddles


def _straddle_quote(row: pd.Series) -> tuple[float, float]:
    """(bid, ask) of the straddle."""
    return row["call_bid"] + row["put_bid"], row["call_ask"] + row["put_ask"]


def _usable(row: pd.Series, cfg: DispersionConfig) -> bool:
    bid, ask = _straddle_quote(row)
    if not (np.isfinite(bid) and np.isfinite(ask)) or bid <= 0 or ask < bid:
        return False
    if cfg.max_rel_spread is None:
        return True
    return (ask - bid) / ((ask + bid) / 2.0) <= cfg.max_rel_spread


def _iv(row: pd.Series) -> float:
    v = row[["call_iv", "put_iv"]].astype(float)
    return float(v.mean()) if v.notna().any() else float("nan")


def _mid(row: pd.Series) -> float:
    bid, ask = _straddle_quote(row)
    return (bid + ask) / 2.0


def average_correlation(returns: pd.DataFrame) -> float:
    """Equally weighted average pairwise correlation of the columns' returns."""
    c = returns.corr(min_periods=max(len(returns) // 2, 3)).to_numpy()
    off = c[~np.eye(len(c), dtype=bool)]
    return float(np.nanmean(off)) if np.isfinite(off).any() else float("nan")


def vega_matched_quantities(n_index: float, index_vega: float, index_iv: float, stock_vegas: np.ndarray,
                            stock_ivs: np.ndarray, weights: np.ndarray, rho: float) -> np.ndarray:
    """Stock straddles that offset a short of ``n_index`` index straddles'
    exposure to each stock's variance (the paper's equation 10).

    With index variance sigma_I^2 = sum_ij w_i w_j rho_ij sigma_i sigma_j (rho_ii = 1),
        d sigma_I^2 / d sigma_i^2 = w_i^2 + rho w_i (sum_{j!=i} w_j sigma_j) / sigma_i,
    and a straddle's sensitivity to its variance is vega / (2 sigma), so
        n_i = n_index * [vega_I / (2 sigma_I)] * (d sigma_I^2 / d sigma_i^2) / [vega_i / (2 sigma_i)].
    """
    w, s = np.asarray(weights, float), np.asarray(stock_ivs, float)
    others = np.dot(w, s) - w * s
    dvar = w**2 + rho * w * others / s
    return n_index * (index_vega / (2.0 * index_iv)) * dvar / (np.asarray(stock_vegas, float) / (2.0 * s))


class DispersionStrategy:
    def __init__(self, config: DispersionConfig | None = None):
        self.config = config or DispersionConfig()

    def schedule(self, calendar: MarketCalendar) -> pd.DataFrame:
        """Enter after each monthly expiry and hold to the next one."""
        return expiry_cycles(calendar)

    def _legs(self, row: pd.Series, sec, quantity: float, group: str, weight: float, iv: float) -> list[OptionPosition]:
        """Call and put legs of one straddle, each traded at mid -/+ fill x half spread."""
        side = 1.0 if quantity > 0 else -1.0
        legs = []
        for cp, pre in (("C", "call"), ("P", "put")):
            bid, ask = float(row[f"{pre}_bid"]), float(row[f"{pre}_ask"])
            mid = (bid + ask) / 2.0
            leg_iv = float(row[f"{pre}_iv"])
            legs.append(OptionPosition(
                optionid=row[f"{pre}_id"], underlying=sec, cp=cp, strike=float(row["strike"]),
                expiry=row["expiry"], quantity=quantity, mid_price=mid,
                traded_price=mid + side * self.config.fill * (ask - bid) / 2.0,
                implied_vol=leg_iv if np.isfinite(leg_iv) else iv,
                entry_delta=float(row[f"{pre}_delta"]), group=group, weight=weight,
            ))
        return legs

    # Reads only the view (data up to its date), so there is no look-ahead.
    def positions(self, view: MarketView) -> Positions | None:
        cfg = self.config
        t, idx = view.t, view.index_id
        spot = view.spot()
        members = [s for s in view.members() if s != idx]

        # 1. Option choice: the next monthly expiry, the paper's quote filters, then
        # the ATM straddle on each underlying.
        expiry = view.calendar.next_expiry(t)
        if expiry is None or expiry > view.calendar.trading_days[-1]:
            return None
        chain = view.option_chain(secids=members + [idx], expiries=[expiry])
        chain = filter_quotes(chain, cfg.require_open_interest, cfg.min_call_delta, cfg.max_put_delta)
        quotes = select_atm_straddles(chain, spot, cfg.max_moneyness)
        if idx not in quotes.index or not _usable(quotes.loc[idx], cfg):
            return None
        tickers = [
            s for s in members
            if s in quotes.index and _usable(quotes.loc[s], cfg) and np.isfinite(spot.get(s, np.nan)) and spot[s] > 0
            and np.isfinite(_iv(quotes.loc[s]))
        ]
        if len(tickers) < cfg.min_stocks:
            return None

        # 2-3. Size the legs.
        n = len(tickers)
        w = np.full(n, 1.0 / n)
        T = years_to_expiry(view.calendar.trading_days_between(t, expiry))
        i_row, i_iv = quotes.loc[idx], _iv(quotes.loc[idx])
        ivs = np.array([_iv(quotes.loc[s]) for s in tickers])
        n_index = cfg.notional / spot[idx]
        rho_hist = average_correlation(view.returns()[tickers].iloc[-cfg.corr_window:])
        rho_imp = implied_correlation(i_iv**2, w, ivs**2)
        if cfg.stock_sizing == "vega":
            rho = rho_hist if np.isfinite(rho_hist) else rho_imp
            i_vega = bs_vega(spot[idx], i_row["strike"], T, i_iv)
            s_vega = np.array([bs_vega(spot[s], quotes.loc[s, "strike"], T, v) for s, v in zip(tickers, ivs)])
            qty = vega_matched_quantities(n_index, i_vega, i_iv, s_vega, ivs, w, rho)
        else:
            qty = cfg.notional * w / spot[tickers].to_numpy()

        legs = self._legs(i_row, idx, -n_index, "index", 0.0, i_iv)
        for s, q, wi, v in zip(tickers, qty, w, ivs):
            legs += self._legs(quotes.loc[s], s, float(q), "stock", float(wi), float(v))

        # 4. Delta hedge, in the index.
        hedges = {}
        if cfg.hedge in ("position", "index"):
            hedges[idx] = HedgePolicy(cfg.hedge_frequency, cfg.hedge_cost_bps)
        if cfg.hedge == "position":
            hedges.update({s: HedgePolicy(cfg.hedge_frequency, cfg.hedge_cost_bps, instrument=idx) for s in tickers})

        stock_value = float(np.dot(qty, spot[tickers].to_numpy()))
        info = {
            "expiry": expiry,
            "days_to_expiry": (expiry - t).days,
            "n_members": len(members),
            "n_stocks": n,
            "coverage": n / len(members) if members else np.nan,  # share of the universe traded
            "index_iv": i_iv,
            "avg_stock_iv": float(ivs.mean()),
            "implied_corr": rho_imp,
            "hist_corr": rho_hist,
            # Stock straddles bought per index straddle sold, with every underlying
            # normalised to 1 (the paper reports 0.58 on average).
            "stock_straddles_per_index": stock_value / (n_index * spot[idx]),
            # Premium of the short index straddles: the paper's returns are per dollar of it.
            "index_premium": n_index * _mid(i_row),
            "stock_premium": float(sum(q * _mid(quotes.loc[s]) for s, q in zip(tickers, qty))),
        }
        return Positions(legs=legs, hedges=hedges, info=info, exit=expiry)

    def settle_info(self, positions: Positions, returns: pd.DataFrame, market: Market) -> dict:
        idx = market.index_id
        weights = {leg.underlying: leg.weight for leg in positions.legs if leg.group == "stock"}
        stocks = [s for s in weights if s in returns]
        rv = realised_variance(returns[stocks])
        stocks = [s for s in stocks if np.isfinite(rv[s])]
        w = np.array([weights[s] for s in stocks])
        w = w / w.sum()
        rv = rv[stocks].to_numpy()
        rv_index = float(realised_variance(returns[idx]))
        # How closely the stock basket tracked the index over the period: the
        # correlation of daily basket and index returns (1 = perfect replication).
        basket = returns[stocks].fillna(0.0).to_numpy() @ w
        index = returns[idx].to_numpy()
        tracking = float(np.corrcoef(basket, index)[0, 1]) if len(index) >= 3 else np.nan
        return {
            "index_realised_vol": float(np.sqrt(rv_index)),
            "avg_stock_realised_vol": float(np.dot(w, np.sqrt(rv))),
            "realised_corr": implied_correlation(rv_index, w, rv),
            "basket_index_corr": tracking,
        }
