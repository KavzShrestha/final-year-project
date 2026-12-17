# final-year-project

## Introduction

This project looks at the **correlation risk premium** in equity options. The plan is to use AI to find relevant research papers, then use what they report to improve a baseline correlation risk premium strategy. We will test that strategy with a backtest engine we build ourselves. Once the baseline and the backtester are working, we will connect the AI to the pipeline to see whether it can come up with changes that do better than the baseline.

## Starting problem: the price of correlation risk

Our starting point is:

> Driessen, J., Maenhout, P. J., & Vilkov, G. (2009). *The Price of Correlation Risk: Evidence from Equity Options.* The Journal of Finance, 64(3), 1377–1406.

### Summary

Index options are well known to be "expensive": index implied volatility is consistently higher than the volatility that is later realised, so the index carries a large negative variance risk premium. Options on the individual stocks in the index don't show this to anywhere near the same degree. Index variance depends on the variances of the individual stocks and on the correlations between them. So if individual variance risk is barely priced but index variance risk is heavily priced, the gap has to come from **correlation risk**.

The authors back out an **implied correlation** from the prices of index options and the options on the index's members (S&P 100 / OEX and its constituents). They then compare it with the correlation that is later realised. Implied correlation is consistently higher than realised correlation, so investors pay a premium to hedge against correlations rising. Correlations tend to rise in market downturns, exactly when diversification is most needed, which makes this insurance valuable.

### Key points

- **Correlation risk is priced.** There is a large, negative correlation risk premium: implied correlations are consistently higher than realised ones.
- **It explains why index options are expensive.** The index variance risk premium comes mainly from the price of correlation risk. Individual stock variance risk premia are small by comparison.
- **It explains option returns.** Exposure to correlation risk helps explain the gap in returns between index options and individual stock options.
- **Economic intuition.** Correlations spike in market crashes, which wipes out the benefit of diversifying. Investors pay to insure against this, which pushes index option prices up relative to the prices of the individual stock options.
- **There is a tradable strategy.** A **dispersion / correlation trade** sells index options and buys options on the index's members. It collects the correlation risk premium and earned high risk-adjusted returns in the sample. The catch is a large exposure to losses when correlations jump.

### Baseline strategy

The baseline for this project will be a simple **dispersion trade** based on the paper: short index volatility, long the volatility of the individual stocks, sized so the position is mainly exposed to the gap between implied and realised correlation.

#### How it makes money

Index variance is made up of the stocks' variances plus how much they move together:

  σ²_index ≈ Σ wᵢ² σᵢ² + Σᵢ≠ⱼ wᵢ wⱼ σᵢ σⱼ ρᵢⱼ

Investors pay a lot for index protection, which pushes index implied variance up. That is the same as the option market pricing in a correlation (ρ_implied) that is usually **higher** than the correlation that actually happens. The trade sells the overpriced index variance and buys stock variance. The stock variances roughly cancel out, which leaves a **short correlation** position. It makes a small profit in most months, when realised correlation comes in below implied. It loses heavily in crashes, when all stocks fall together and correlation jumps towards 1. In effect it is a strategy that sells insurance.

## Baseline implementation

### Specification

The baseline follows Driessen, Maenhout & Vilkov (2009), section IV ("Risk and Return of a Correlation Trading Strategy"), with their option filters from section II. It trades monthly. On the first trading day after each monthly expiry, at that day's closing quotes, the strategy does the following:

1. **Choose the options.** Take the options expiring at the **next monthly expiry**, about one month away. They are held to maturity, so each period runs from one expiration date to the next. That matches the paper's "monthly non-overlapping returns of holding options to their maturity date" and "monthly returns between option expiration dates" (section IV.B).
   - Apply the paper's quote filters (section II): drop quotes with a zero bid, missing implied vol or delta, or zero open interest, and calls with delta < 0.15 and puts with delta > −0.05.
   - On each underlying, take the straddle at the strike nearest to spot that has both a call and a put.
   - The paper's 14–60 day "most matched strikes" rule is how it picks maturities for its *daily implied-variance data*, not for the trading strategy. It is kept as `choose_expiry` for variants but not used here.
2. **Sell** N/I₀ OEX straddles, at the bid.
3. **Buy vega-matched straddles on each member** (equation 10), at the ask, with every stock equally weighted.
   - On stock *i*, buy just enough straddles to cancel the index straddle's exposure to that stock's variance:
     nᵢ = n_I · [vega_I/(2σ_I)] · (∂σ_I²/∂σᵢ²) / [vegaᵢ/(2σᵢ)], where ∂σ_I²/∂σᵢ² = wᵢ² + ρ wᵢ Σ_{j≠i} wⱼσⱼ / σᵢ.
   - ρ is the average pairwise correlation of the stocks' daily returns over the past month. The vegas are Black–Scholes at the straddles' implied vols.
   - In total this is about √ρ stock straddles per index straddle (the paper reports 0.58). What remains is exposure to correlation only.
4. **Delta-hedge the whole position with the index** (equation 11). The dollar deltas of the index and stock straddles are netted into one OEX position. It is set at entry and held, since the paper rebalances monthly.
5. **Hold to expiry**, where everything settles at intrinsic value. Then re-open the next day.

Details:

- **P&L per option** = quantity × (payoff − premium) − spread cost. The **hedge** earns Σₜ hₜ · Sₜ · rₜ₊₁, where rₜ₊₁ is the total return, so dividends count.
- **Costs:** `--fill 1` sells index options at the bid and buys stock options at the ask, as in the paper's section VI. `--fill 0` trades at mid, as in its main results. Hedge trades cost 0.5 bps of the traded value.
- **Returns** are reported in bps of index notional, and also per dollar of index straddle premium sold, which is the paper's unit (+10.37% a month at mid, +5.3% after spreads, 1996–2003).
- **Our own additions, not in the paper:** an underlying is skipped if its nearest strike is more than 5% from spot. `max_rel_spread` (a spread filter) is available but off by default.
- **Other options:**
  - `--stock-sizing replication` buys one stock straddle per index straddle (index replication).
  - `--hedge index` hedges only the index straddle; `--hedge none` hedges nothing.
  - `--hedge-frequency daily` or `weekly` resets the hedge more often.
- **Splits** during a holding period are handled with OptionMetrics' adjustment factor.

A delta-hedged straddle earns about ½ Σ Γₜ Sₜ² (rₜ² − σ²_imp Δt). So the short index leg makes money when index realised vol comes in below implied. Index vol depends on the stock vols and how correlated they are, which makes the trade mainly **short correlation**.

### Why straddles rather than variance swaps

The first version of the baseline used variance swaps, which settle exactly on realised variance (RV − K). Driessen, Maenhout & Vilkov use variance swaps (model-free implied variance) to *measure* the premia, but the trade itself is built from listed options. The straddle version differs in four ways:

- **Path dependence.** A hedged straddle weights each day's squared return by its dollar gamma. Most of its exposure is near the strike and close to expiry, and it loses vol exposure if spot drifts away.
- **Crash tails.** A short index variance swap is uncapped and convex in vol. The short straddle's gamma falls as the index moves away from the strike, so the tails are smaller.
- **Price.** A straddle trades at ATM implied vol, which is below the variance-swap rate (VIX-style), because the variance-swap rate includes the put skew.
- **Unhedged stock leg.** Without hedging, each stock straddle pays |S_T − K| − premium. That is a bet on the size of the move rather than on realised variance, and it picks up direction as soon as the stock moves, so the trade is no longer a pure correlation bet. The default hedge now covers the stock straddles too (`--hedge position`).

### Data (WRDS)

All data comes from Wharton Research Data Services:

| Data | Source |
|---|---|
| Index universe: the 100 largest S&P 500 members with listed options, by market cap at the month-end before each entry (stands in for the S&P 100) | CRSP `crsp.msf`, `crsp.stocknames` and `crsp.msp500list`, linked to OptionMetrics by historical CUSIP (`optionm.secnmd`) |
| Open interest (for the option filters) | OptionMetrics `optionm.opprcdYYYY` |
| Closes, total returns, split factors, shares outstanding | OptionMetrics `optionm.secprd` |
| Option quotes (bid, ask, implied vol, delta) | OptionMetrics `optionm.opprcdYYYY`, 1996–2025 |

The OEX index is OptionMetrics `secid` 109764. Every query result is cached as parquet in `data/cache/wrds/`, so WRDS is only queried the first time. `--refresh` re-runs the queries.

### Known limitations

- **American exercise** is ignored: OEX and single-stock options are American, but the straddles are assumed to be held to expiry.
- **Index hedge:** the index is hedged at the index level (as with futures), with no financing or basis costs.
- **Missing deltas** (daily or weekly hedging only): if OptionMetrics has no delta for an option on a day, the last quoted one is carried forward. If the option has no daily quotes at all, a Black–Scholes delta at the entry implied vol is used.
- **Universe instead of true S&P 100 membership.** S&P 100 membership history is not complete on WRDS: Compustat's has 26 members in 1998 and 89 in 2024, and CRSP covers only the S&P 500. So the universe is the 100 largest S&P 500 members (CRSP `msp500list`) with listed options, ranked by market cap at the previous month-end, which avoids look-ahead. The S&P 100 is drawn from the S&P 500's largest names, so the two overlap heavily but not exactly, because S&P also balances sectors. `--universe us_top100` ranks all US common stocks instead. `basket_index_corr` in the results is the daily correlation between the basket and OEX returns, which measures how closely the basket tracks the index.
- **Index hedge for stock deltas:** the paper's equation (11) hedges the stocks' deltas with an equally weighted index. Here they are hedged with OEX, which is value-weighted, so a little tracking error remains.
- **Coverage:** members with no usable straddle are left out, and the equal weights are spread over the rest. `coverage` in the results is the share of members actually traded.

### Baseline results

To be filled in from the first WRDS run. The earlier results, built from free-data proxies (VIX and trailing realised vol), turned out to depend almost entirely on the VIX proxy, so they have been withdrawn.

### Running it

Python 3.13+ on Windows: install the WRDS client with `--no-deps`. Its pandas<2.3 pin has no prebuilt wheels for new Python versions, and building pandas from source gets blocked by Smart App Control.

```bash
python -m venv .venv
.venv/Scripts/activate                              # Windows (source .venv/bin/activate on Linux/macOS)
pip install --only-binary=:all: numpy pandas matplotlib pyarrow psycopg2-binary sqlalchemy pytest
pip install --no-deps -e . wrds
pytest                                              # offline tests, no WRDS needed
```

One-time WRDS login. This saves your password to `%APPDATA%\postgresql\pgpass.conf`, outside the repo. The username must match the saved one exactly, in lowercase:

```bash
python -c "import wrds; db = wrds.Connection(wrds_username='yourname'); db.create_pgpass_file(); db.close()"
setx WRDS_USERNAME yourname                         # then restart the terminal
python scripts/check_wrds.py                        # checks access to every table the backtest uses
```

Run the backtest (approve the Duo push when WRDS asks):

```bash
python -m backtest.cli                            # the paper's setup (fill 1 = pay the bid/ask spread)
python -m backtest.cli --fill 0 --end 2003-12-31  # compare with the paper's Table II (+10.37% a month at mid)
python -m backtest.cli --end 2003-12-31           # compare with its section VI (+5.3% after spreads)
python -m backtest.cli --stock-sizing replication --hedge index   # the earlier index-replication version
python -m backtest.cli --universe us_top100       # rank all US stocks, not just S&P 500 members
```

### Code layout

```
src/
├── dispersion/          the baseline strategy
│   ├── strategy.py      DispersionStrategy: vega-matched sizing, prices paid, the hedge
│   ├── selection.py     entry dates, the paper's option filters and expiry choice, ATM straddles
│   └── config.py        DispersionConfig: sizing, hedging, option filters, fill, hedge costs
├── backtest/            the engine (knows nothing about dispersion or WRDS)
│   ├── engine.py        Backtester run loop, OptionPosition, HedgePolicy, Positions, the Strategy interface
│   ├── options.py       option payoffs, delta-hedge P&L on a rebalance schedule, Black–Scholes helpers
│   └── cli.py           command-line runner
├── data_loader/         builds the Market the engine and strategies read from
│   ├── wrds_loader.py   WRDS queries (parquet cache): universe, prices, and option quotes on request
│   ├── market.py        Market (raw data) and MarketView (what a strategy sees at date t)
│   ├── calendar.py      trading days and listed monthly expiries
│   └── config.py        DataConfig: dates, WRDS login, index ids, cache folder
└── metrics/
    ├── analytics.py     realised variance, implied/realised correlation
    ├── performance.py   Sharpe ratio, drawdown, skew, hit rate
    └── report.py        result plots
scripts/check_wrds.py    checks the WRDS login and access to each table
```

How a run fits together:

1. `data_loader.load_market` loads **market data only**: prices, returns, split factors, shares, the top-100 universe and the expiry calendar. It makes no trading decisions, and no option data is loaded up front.
2. The `Backtester` asks the strategy for its holding periods (`strategy.schedule(calendar)`). For each one, it hands the strategy a `MarketView`, the market as seen at the entry close, which refuses any later data.
3. The strategy asks the view for what it needs, e.g. `view.option_chain(secids, expiries=[...], max_moneyness=0.05)`. The data layer fetches those quotes from WRDS (cached after the first run). The strategy picks its contracts and returns `Positions`: individual options (`OptionPosition`) plus a `HedgePolicy` per underlying it wants hedged.
4. The engine settles each option: at intrinsic value if it has expired, otherwise at its quoted mid. It runs each hedge on its schedule (daily, weekly or once at entry), netted across all options on that underlying, and fetches daily quotes only when it needs them.

A new strategy, including one an AI proposes, only needs `schedule` and `positions` and its own config. It never queries WRDS itself. If it needs a new kind of data, that is added once as a new `MarketView` accessor.

## Project plan

1. **Literature search with AI:** use AI tools to find and summarise research papers on the correlation and variance risk premium, dispersion trading, and related ideas for improving the strategy (signals, timing, hedging, risk management).
2. **Baseline strategy:** implement the correlation risk premium (dispersion) strategy described above.
3. **Backtest engine:** build our own backtester to evaluate the baseline on historical options data. It will report returns, Sharpe ratio, drawdowns and tail risk.
4. **AI-driven improvement:** connect the AI to the research and backtesting pipeline. It will suggest changes based on what it finds in the literature, and each change will be backtested to see whether it beats the baseline.
