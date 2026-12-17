"""Run the baseline dispersion backtest (Driessen, Maenhout & Vilkov, 2009) on WRDS data.

    python -m backtest.cli                            # the paper's setup: vega-matched, whole position hedged monthly
    python -m backtest.cli --fill 0                   # trade at mid (the paper's main results)
    python -m backtest.cli --end 2003-12-31           # the paper's sample period
    python -m backtest.cli --stock-sizing replication # one stock straddle per index straddle
    python -m backtest.cli --hedge index              # hedge the index straddle only
    python -m backtest.cli --hedge-frequency daily    # re-hedge every day
    python -m backtest.cli --universe us_top100       # rank all US stocks, not just S&P 500 members
    python -m backtest.cli --refresh                  # re-run the WRDS queries instead of using the cache

Needs a WRDS login saved with wrds.Connection().create_pgpass_file() and the
WRDS_USERNAME environment variable (or --wrds-username).
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path

from dispersion import DispersionConfig, DispersionStrategy
from metrics.performance import format_summary, summarise
from metrics.report import plot_results

from data_loader import DataConfig, load_market

from .engine import Backtester


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default=DataConfig.start)
    p.add_argument("--end", default=None)
    p.add_argument("--universe", choices=["sp500_top100", "us_top100"], default=DataConfig.universe)
    p.add_argument("--stock-sizing", choices=["vega", "replication"], default=DispersionConfig.stock_sizing)
    p.add_argument("--hedge", choices=["position", "index", "none"], default=DispersionConfig.hedge,
                   help="delta-hedge the whole position, the index straddle only, or nothing (always in the index)")
    p.add_argument("--hedge-frequency", choices=["daily", "weekly", "monthly"], default=DispersionConfig.hedge_frequency,
                   help="how often the hedge is reset (monthly = once at entry, held to expiry)")
    p.add_argument("--fill", type=float, default=DispersionConfig.fill,
                   help="fraction of the quoted half-spread paid (1 = bid/ask, 0 = mid)")
    p.add_argument("--wrds-username", default=None)
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--refresh", action="store_true", help="re-run WRDS queries instead of using the cache")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = replace(DataConfig(), start=args.start, end=args.end, universe=args.universe)
    if args.wrds_username:
        cfg.wrds_username = args.wrds_username
    strat_cfg = replace(DispersionConfig(), stock_sizing=args.stock_sizing, hedge=args.hedge,
                        hedge_frequency=args.hedge_frequency, fill=args.fill)
    market = load_market(cfg, refresh=args.refresh)
    result = Backtester(DispersionStrategy(strat_cfg), market).run()
    periods = result.periods
    if periods.empty:
        raise SystemExit("no periods traded; check data availability")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{strat_cfg.stock_sizing}_hedge-{strat_cfg.hedge}-{strat_cfg.hedge_frequency}_{cfg.universe}"
    prefix = args.results_dir / f"straddle_{tag}_fill{strat_cfg.fill:g}"
    periods.to_csv(f"{prefix}_pnl.csv")
    result.legs.to_csv(f"{prefix}_legs.csv", index=False)
    plot_results(periods, prefix)

    # The paper reports returns per dollar of index straddle premium sold.
    ret = periods["pnl"] / periods["index_premium"]
    print(
        f"\nDispersion, ATM straddles from OptionMetrics ({strat_cfg.stock_sizing} sizing, equal weights, "
        f"fill={strat_cfg.fill:g}, hedge={strat_cfg.hedge} {strat_cfg.hedge_frequency}, universe={cfg.universe})"
    )
    print(f"{periods.index[0].date()} -> {periods['exit'].iloc[-1].date()}, {len(periods)} periods")
    print(format_summary(summarise(periods["pnl"])))
    print(
        f"{'return on premium':>18}: {ret.mean():+10.2%} per period (Sharpe {ret.mean() / ret.std() * 12**0.5:.2f} "
        f"annualised; paper 1996-2003: +10.37% at mid, +5.3% after spreads)\n"
        f"{'stock/index qty':>18}: {periods['stock_straddles_per_index'].mean():10.2f} (paper: 0.58)\n"
        f"{'mean implied corr':>18}: {periods['implied_corr'].mean():10.3f}\n"
        f"{'mean hist corr':>18}: {periods['hist_corr'].mean():10.3f}\n"
        f"{'mean realised corr':>18}: {periods['realised_corr'].mean():10.3f}\n"
        f"{'mean stocks traded':>18}: {periods['n_stocks'].mean():10.1f} of {periods['n_members'].mean():.1f} members\n"
        f"{'basket-OEX corr':>18}: {periods['basket_index_corr'].mean():10.3f} "
        f"(min {periods['basket_index_corr'].min():.3f})"
    )
    print(f"\nSaved {prefix}_pnl.csv, {prefix}_legs.csv and plots")


if __name__ == "__main__":
    main()
