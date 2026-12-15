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
- **There is a tradable strategy.** A **dispersion / correlation trade** sells index options (for example, index straddles or index variance) and buys options on the index's members. It collects the correlation risk premium and earned high risk-adjusted returns in the sample. The catch is a large exposure to losses when correlations jump.

### Baseline strategy

The baseline for this project will be a simple **dispersion trade** based on the paper: short index volatility, long the volatility of the individual stocks, sized so the position is mainly exposed to the gap between implied and realised correlation.

## Project plan

1. **Literature search with AI:** use AI tools to find and summarise research papers on the correlation and variance risk premium, dispersion trading, and related ideas for improving the strategy (signals, timing, hedging, risk management).
2. **Baseline strategy:** implement the correlation risk premium (dispersion) strategy described above.
3. **Backtest engine:** build our own backtester to evaluate the baseline on historical options data. It will report returns, Sharpe ratio, drawdowns and tail risk.
4. **AI-driven improvement:** connect the AI to the research and backtesting pipeline. It will suggest changes based on what it finds in the literature, and each change will be backtested to see whether it beats the baseline.
