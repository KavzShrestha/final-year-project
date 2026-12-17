"""Plots of a backtest's per-period results (P&L in bps of notional)."""

from __future__ import annotations

from .performance import BPS, summarise


def plot_results(periods, path_prefix) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    (periods["pnl"].cumsum() * BPS).plot(ax=ax, label="net")
    (periods["pnl_gross"].cumsum() * BPS).plot(ax=ax, label="gross", alpha=0.6)
    ax.set_title("Dispersion (ATM straddles): cumulative P&L")
    ax.set_ylabel("bps of notional")
    ax.axhline(0, color="grey", lw=0.8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{path_prefix}_equity.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    periods["implied_corr"].plot(ax=ax, label="implied (at entry)")
    periods["realised_corr"].plot(ax=ax, label="realised (over the month)")
    ax.set_title("Implied vs realised average correlation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{path_prefix}_correlation.png", dpi=120)
    plt.close(fig)

    # Summary report: cumulative P&L, drawdown, rolling Sharpe, P&L histogram, metrics table.
    net = periods["pnl"] * BPS
    gross = periods["pnl_gross"] * BPS
    stats = summarise(periods["pnl"])
    equity = net.cumsum()
    drawdown = equity - equity.cummax().clip(lower=0)
    roll_sharpe = net.rolling(12).mean() / net.rolling(12).std() * 12**0.5

    fig, axes = plt.subplots(3, 2, figsize=(13, 12))
    ax = axes[0, 0]
    ax.plot(equity.index, equity.values, label="net")
    ax.plot(gross.index, gross.cumsum().values, label="gross", alpha=0.6)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title("Cumulative P&L")
    ax.set_ylabel("bps of notional")
    ax.legend()

    ax = axes[0, 1]
    ax.plot(drawdown.index, drawdown.values)
    ax.fill_between(drawdown.index, drawdown.values, 0, alpha=0.2)
    ax.set_title(f"Drawdown (max {drawdown.min():,.0f} bps)")
    ax.set_ylabel("bps of notional")

    ax = axes[1, 0]
    ax.plot(roll_sharpe.index, roll_sharpe.values, label="rolling 12m")
    ax.axhline(0, color="grey", lw=0.8)
    ax.axhline(stats["sharpe_ann"], color="grey", ls="--", lw=0.8, label=f"full period {stats['sharpe_ann']:.2f}")
    ax.set_title("Rolling 12-month Sharpe (net)")
    ax.legend()

    ax = axes[1, 1]
    ax.hist(net, bins=50, edgecolor="white")
    ax.axvline(net.median(), color="black", lw=0.9, label=f"median {net.median():+,.0f}")
    ax.axvline(net.mean(), color="black", ls="--", lw=0.9, label=f"mean {net.mean():+,.0f}")
    ax.set_title("Monthly net P&L distribution")
    ax.set_xlabel("bps of notional")
    ax.set_ylabel("months")
    ax.legend()

    gross_stats = summarise(periods["pnl_gross"])
    total_cost = periods["cost"].sum() * BPS
    option_cost = periods["option_cost"].sum() * BPS
    hedge_cost = periods["hedge_cost"].sum() * BPS
    rows = [
        ["Sharpe (annualised)", f"{stats['sharpe_ann']:.2f}", f"{gross_stats['sharpe_ann']:.2f}"],
        ["Mean monthly P&L (bps)", f"{stats['mean_pnl'] * BPS:+,.0f}", f"{gross_stats['mean_pnl'] * BPS:+,.0f}"],
        ["Total P&L (bps)", f"{stats['total_pnl'] * BPS:+,.0f}", f"{gross_stats['total_pnl'] * BPS:+,.0f}"],
        ["Hit rate", f"{stats['hit_rate']:.0%}", f"{gross_stats['hit_rate']:.0%}"],
        ["Skew", f"{stats['skew']:.2f}", f"{gross_stats['skew']:.2f}"],
        ["Worst month (bps)", f"{stats['worst_period'] * BPS:,.0f} ({stats['worst_period_date']:%b %Y})",
         f"{gross_stats['worst_period'] * BPS:,.0f}"],
        ["Max drawdown (bps)", f"{stats['max_drawdown'] * BPS:,.0f}", f"{gross_stats['max_drawdown'] * BPS:,.0f}"],
        ["Total costs (bps)", f"{total_cost:,.0f} (options {option_cost:,.0f}, hedging {hedge_cost:,.0f})", ""],
        ["Total index / stock / hedge P&L (bps)",
         " / ".join(f"{periods[c].sum() * BPS:+,.0f}" if c in periods else "-"
                    for c in ("index_pnl", "stock_pnl", "hedge_pnl")), ""],
        ["Months traded", f"{stats['n_periods']}", ""],
    ]
    for ax in axes[2]:
        ax.axis("off")
    table_ax = fig.add_subplot(3, 1, 3)
    table_ax.axis("off")
    table = table_ax.table(cellText=rows, colLabels=["Metric", "Net", "Gross"], loc="center", cellLoc="left",
                           colWidths=[0.35, 0.25, 0.2])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    table_ax.set_title("Performance summary", pad=12)

    fig.suptitle("Dispersion (ATM straddles): results report", fontsize=14)
    fig.tight_layout()
    fig.savefig(f"{path_prefix}_report.png", dpi=120)
    plt.close(fig)
