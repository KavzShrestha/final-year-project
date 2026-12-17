import math

import numpy as np
import pytest

from backtest.options import (
    bs_delta,
    bs_gamma,
    bs_price,
    bs_vega,
    hedge_holdings,
    hedge_pnl,
    intrinsic,
    rebalance_mask,
    years_to_expiry,
)

S, K, T, SIG = 100.0, 100.0, 21 / 252, 0.2


def gbm_paths(n_paths, vol, drift=0.0, n=21, s0=100.0, seed=0):
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    r = (drift - 0.5 * vol**2) * dt + vol * math.sqrt(dt) * rng.standard_normal((n_paths, n))
    return s0 * np.exp(np.hstack([np.zeros((n_paths, 1)), np.cumsum(r, axis=1)]))


def hedged_straddle(path, sigma, quantity, frequency="daily"):
    """Straddle P&L with Black-Scholes premium and deltas, hedged on a schedule."""
    path = np.asarray(path, float)
    n = len(path) - 1
    premium = bs_price(path[0], K, years_to_expiry(n), sigma)
    payoff = intrinsic(path[-1], K, "C") + intrinsic(path[-1], K, "P")
    deltas = np.atleast_1d(bs_delta(path[:-1], K, years_to_expiry(n - np.arange(n)), sigma))
    mask = rebalance_mask(n, frequency)
    pnl, _ = hedge_pnl(path, hedge_holdings(-quantity * deltas, mask))
    return quantity * (payoff - premium) + pnl


def test_put_call_parity():
    for k in (90.0, 100.0, 110.0):
        c = bs_price(S, k, T, SIG, r=0.03, kind="call")
        p = bs_price(S, k, T, SIG, r=0.03, kind="put")
        assert c - p == pytest.approx(S - k * math.exp(-0.03 * T))


def test_cp_codes_match_kind_names():
    assert bs_price(S, 95, T, SIG, kind="C") == bs_price(S, 95, T, SIG, kind="call")
    assert bs_delta(S, 95, T, SIG, kind="P") == bs_delta(S, 95, T, SIG, kind="put")


@pytest.mark.parametrize("kind", ["call", "put", "straddle"])
def test_delta_and_gamma_match_finite_differences(kind):
    h = 0.01
    for s in (90.0, 100.0, 112.0):
        fd = (bs_price(s + h, K, T, SIG, kind=kind) - bs_price(s - h, K, T, SIG, kind=kind)) / (2 * h)
        assert bs_delta(s, K, T, SIG, kind=kind) == pytest.approx(fd, abs=1e-6)
    fd_d = (bs_delta(S + h, K, T, SIG) - bs_delta(S - h, K, T, SIG)) / (2 * h)
    assert bs_gamma(S, K, T, SIG) == pytest.approx(fd_d, rel=1e-4)


def test_intrinsic():
    assert intrinsic(105.0, 100.0, "C") == 5.0 and intrinsic(105.0, 100.0, "P") == 0.0
    assert intrinsic(95.0, 100.0, "P") == 5.0


def test_rebalance_schedules():
    assert rebalance_mask(6, "daily").all()
    assert rebalance_mask(12, "weekly").tolist() == [True] + [False] * 4 + [True] + [False] * 4 + [True, False]
    assert rebalance_mask(6, "monthly").tolist() == [True] + [False] * 5
    assert not rebalance_mask(6, "none").any()
    # Holdings are reset on rebalance days and carried forward in between.
    held = hedge_holdings(np.array([1.0, 2, 3, 4, 5, 6]), rebalance_mask(6, "monthly"))
    assert held.tolist() == [1.0] * 6


def test_hedge_pnl_includes_dividends_and_costs():
    path = [100.0, 100.0, 100.0]
    pnl, cost = hedge_pnl(path, [0.5, 0.5], returns=[0.0, 0.01], cost_bps=10.0)
    assert pnl == pytest.approx(0.5)  # 0.5 units x 1% dividend on 100
    # Open 0.5 units at 100 and close them at 100: 100 of traded value at 10 bps.
    assert cost == pytest.approx(0.1)


def test_daily_hedged_pnl_is_zero_on_average_when_realised_equals_implied():
    pnl = [hedged_straddle(p, SIG, 1.0) for p in gbm_paths(4000, SIG)]
    assert abs(np.mean(pnl)) < 0.05 * bs_price(S, K, T, SIG)


def test_daily_hedged_long_straddle_earns_vol_spread():
    sig_r = 0.3
    pnl = np.mean([hedged_straddle(p, SIG, 1.0) for p in gbm_paths(4000, sig_r, seed=1)])
    approx = 0.5 * bs_gamma(S, K, T, SIG) * S**2 * (sig_r**2 - SIG**2) * T
    assert pnl == pytest.approx(approx, rel=0.35)


def test_hedging_frequency_trades_noise_for_cost():
    # Same expected P&L, but daily hedging removes most of the path noise that an
    # entry-only (monthly) hedge leaves.
    paths = gbm_paths(3000, SIG, seed=2)
    daily = np.array([hedged_straddle(p, SIG, -1.0, "daily") for p in paths])
    monthly = np.array([hedged_straddle(p, SIG, -1.0, "monthly") for p in paths])
    assert daily.std() < 0.6 * monthly.std()
    assert abs(daily.mean() - monthly.mean()) < 3 * monthly.std() / np.sqrt(len(paths))


def test_daily_hedge_removes_direction():
    up = 100.0 * np.exp(np.linspace(0, 0.10, 22))
    down = 100.0 * np.exp(np.linspace(0, -0.10, 22))
    hedged_up, hedged_down = hedged_straddle(up, SIG, -1.0), hedged_straddle(down, SIG, -1.0)
    assert hedged_up > 0 and hedged_down > 0
    assert hedged_up == pytest.approx(hedged_down, rel=0.1)
    assert hedged_straddle(up, SIG, -1.0, "monthly") < hedged_up  # entry-only hedge loses on the trend


def test_straddle_vega_matches_finite_difference():
    h = 1e-4
    fd = (bs_price(S, K, T, SIG + h) - bs_price(S, K, T, SIG - h)) / (2 * h)
    assert bs_vega(S, K, T, SIG) == pytest.approx(fd, rel=1e-5)
