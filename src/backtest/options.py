"""Option maths used by the engine: payoffs, delta-hedge P&L on a rebalance
schedule, and Black-Scholes helpers.

In a backtest, premiums are real quotes and hedge ratios are quoted deltas.
Black-Scholes is only a fallback for a missing delta or mark, and is used by the
simulated data source.

For a delta-hedged option the P&L is approximately

    1/2 * sum_t Gamma_t S_t^2 (r_t^2 - sigma_imp^2 dt),

so a hedged long option earns money when realised vol comes in above the vol it
was bought at. Hedging less often (e.g. only at entry) leaves the position
exposed to the underlying's direction between rebalances.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from metrics.analytics import TRADING_DAYS

HedgeFrequency = Literal["daily", "weekly", "monthly", "none"]

_erf = np.vectorize(math.erf, otypes=[float])


def norm_cdf(x):
    return 0.5 * (1.0 + _erf(np.asarray(x, dtype=float) / math.sqrt(2.0)))


def norm_pdf(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x**2) / math.sqrt(2.0 * math.pi)


def _d1_d2(S, K, T, sigma, r):
    S, T, sigma = np.asarray(S, float), np.asarray(T, float), np.asarray(sigma, float)
    vt = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / vt
    return d1, d1 - vt


def _kind(cp: str) -> str:
    return {"C": "call", "P": "put"}.get(cp, cp)


def bs_price(S, K, T, sigma, r: float = 0.0, kind: str = "straddle"):
    """Black-Scholes price of a European call, put or straddle (no dividends).
    kind may be "call"/"C", "put"/"P" or "straddle". At T <= 0 or sigma <= 0 it
    returns the intrinsic value."""
    kind = _kind(kind)
    S, T, sigma = np.asarray(S, float), np.asarray(T, float), np.asarray(sigma, float)
    live = (T > 0) & (sigma > 0)
    disc_k = K * np.exp(-r * np.where(live, T, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        d1, d2 = _d1_d2(S, K, np.where(live, T, 1.0), np.where(live, sigma, 1.0), r)
    call = np.where(live, S * norm_cdf(d1) - disc_k * norm_cdf(d2), np.maximum(S - disc_k, 0.0))
    put = np.where(live, disc_k * norm_cdf(-d2) - S * norm_cdf(-d1), np.maximum(disc_k - S, 0.0))
    out = {"call": call, "put": put, "straddle": call + put}[kind]
    return float(out) if out.ndim == 0 else out


def bs_delta(S, K, T, sigma, r: float = 0.0, kind: str = "straddle"):
    """Black-Scholes delta of a call (N(d1)), put (N(d1) - 1) or straddle (2N(d1) - 1)."""
    kind = _kind(kind)
    S, T, sigma = np.asarray(S, float), np.asarray(T, float), np.asarray(sigma, float)
    live = (T > 0) & (sigma > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1, _ = _d1_d2(S, K, np.where(live, T, 1.0), np.where(live, sigma, 1.0), r)
    nd1 = np.where(live, norm_cdf(d1), (S > K).astype(float))
    out = {"call": nd1, "put": nd1 - 1.0, "straddle": 2.0 * nd1 - 1.0}[kind]
    return float(out) if out.ndim == 0 else out


def bs_vega(S, K, T, sigma, r: float = 0.0, kind: str = "straddle"):
    """Black-Scholes vega (d price / d sigma) of a call, put or straddle (2x)."""
    d1, _ = _d1_d2(S, K, T, sigma, r)
    v = np.asarray(S, float) * norm_pdf(d1) * np.sqrt(np.asarray(T, float))
    out = 2.0 * v if _kind(kind) == "straddle" else v
    return float(out) if np.ndim(out) == 0 else out


def bs_gamma(S, K, T, sigma, r: float = 0.0, kind: str = "straddle"):
    d1, _ = _d1_d2(S, K, T, sigma, r)
    g = norm_pdf(d1) / (np.asarray(S, float) * np.asarray(sigma, float) * np.sqrt(np.asarray(T, float)))
    out = 2.0 * g if _kind(kind) == "straddle" else g
    return float(out) if np.ndim(out) == 0 else out


def intrinsic(S: float, K: float, cp: str) -> float:
    return max(S - K, 0.0) if cp == "C" else max(K - S, 0.0)


def rebalance_mask(n: int, frequency: HedgeFrequency) -> np.ndarray:
    """Which of the n hedge dates (closes 0 .. n-1 of a holding period) the hedge is
    reset on. "monthly" resets only at entry: with one-month holding periods the
    position is made delta-neutral when opened and the hedge is then held."""
    mask = np.zeros(n, dtype=bool)
    if n == 0 or frequency == "none":
        return mask
    step = {"daily": 1, "weekly": 5, "monthly": n}[frequency]
    mask[::step] = True
    return mask


def hedge_holdings(target: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Units held over each day: the target holding on rebalance days, carried
    forward in between."""
    held = np.where(mask, target, np.nan)
    # forward-fill (first day is always a rebalance day when hedging)
    idx = np.where(mask, np.arange(len(held)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = held[idx]
    return np.where(np.isnan(out), 0.0, out)


def hedge_pnl(path, holdings, returns=None, cost_bps: float = 0.0) -> tuple[float, float]:
    """P&L and trading cost of holding ``holdings[t]`` units of the underlying from
    close t to close t+1, for t = 0 .. n-1 over a path S_0 .. S_n.

    returns: total return over each day 1..n (includes dividends); defaults to the
    price return of the path. The hedge is opened at S_0 and closed at S_n, and
    every change in holdings costs ``cost_bps`` of the traded value.
    """
    S = np.asarray(path, dtype=float)
    h = np.asarray(holdings, dtype=float)
    if len(h) != len(S) - 1:
        raise ValueError("need one holding per close before the last")
    rets = S[1:] / S[:-1] - 1.0 if returns is None else np.asarray(returns, dtype=float)
    pnl = float(np.sum(h * S[:-1] * rets))
    trades = np.abs(np.diff(np.concatenate([[0.0], h, [0.0]])))
    cost = float(np.sum(trades * S)) * cost_bps / 10_000.0
    return pnl, cost


def years_to_expiry(n_days) -> np.ndarray:
    return np.asarray(n_days, dtype=float) / TRADING_DAYS
