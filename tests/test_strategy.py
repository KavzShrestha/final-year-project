import numpy as np
import pandas as pd
import pytest

from backtest.options import bs_vega
from dispersion import average_correlation, vega_matched_quantities


def test_vega_sizing_buys_sqrt_rho_straddles_per_index_straddle():
    # N identical stocks at 1, equally weighted; the index straddle's vol is then
    # sigma * sqrt(1/N + rho (1 - 1/N)). The paper's sizing buys sqrt(rho)-ish
    # stock straddles in total per index straddle (0.58 at its average rho).
    n, sigma, rho, T = 100, 0.3, 0.34, 21 / 252
    w = np.full(n, 1 / n)
    sig_i = sigma * np.sqrt(1 / n + rho * (1 - 1 / n))
    q = vega_matched_quantities(1.0, bs_vega(1, 1, T, sig_i), sig_i, np.full(n, bs_vega(1, 1, T, sigma)),
                                np.full(n, sigma), w, rho)
    assert q.sum() == pytest.approx(np.sqrt(rho), rel=0.03)
    assert q.sum() == pytest.approx(0.58, abs=0.02)


def test_vega_sizing_offsets_index_variance_exposure():
    # Numerically: bumping one stock's variance changes the index straddle and the
    # matching stock straddles by the same amount.
    from backtest.options import bs_price

    rng = np.random.default_rng(0)
    n, rho, T = 5, 0.4, 30 / 252
    s = rng.uniform(0.2, 0.5, n)
    w = np.full(n, 1 / n)

    def index_vol(s):
        cov = rho * np.outer(s, s)
        np.fill_diagonal(cov, s**2)
        return np.sqrt(w @ cov @ w)

    q = vega_matched_quantities(1.0, bs_vega(1, 1, T, index_vol(s)), index_vol(s), bs_vega(1, 1, T, s), s, w, rho)
    for i in range(n):
        h = 1e-5
        up = s.copy(); up[i] = np.sqrt(s[i] ** 2 + h)
        d_index = bs_price(1, 1, T, index_vol(up)) - bs_price(1, 1, T, index_vol(s))
        d_stock = bs_price(1, 1, T, up[i]) - bs_price(1, 1, T, s[i])
        assert q[i] * d_stock == pytest.approx(d_index, rel=1e-3)


def test_average_correlation():
    rng = np.random.default_rng(1)
    common = rng.standard_normal(5000)
    r = pd.DataFrame({k: common + rng.standard_normal(5000) for k in "abc"})
    assert average_correlation(r) == pytest.approx(0.5, abs=0.03)
