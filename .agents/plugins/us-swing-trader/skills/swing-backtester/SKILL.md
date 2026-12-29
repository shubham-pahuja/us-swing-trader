---
name: swing-backtester
description: >-
  Use this skill when the user wants to backtest US equity swing trading
  strategies (Trend Pullback EMA+Supertrend+ADX, Breakout Momentum
  Donchian+Vol+52W, Mean Reversion RSI+Bollinger Bands), compare equity curves
  and drawdowns, or test custom tickers, dates, or risk-per-trade settings.
---

# Swing Backtester

Runs lookahead-free bar-by-bar backtests across single US stocks or multi-stock
portfolios with ATR position sizing, trailing stops, slippage, and commissions.

## Steps

1. Run the backtester script:
   [run_backtest.sh](./scripts/run_backtest.sh)
   ```bash
   ./scripts/run_backtest.sh \
     --tickers AAPL MSFT NVDA AMZN META GOOGL JPM AVGO \
     --start 2022-01-01 --end 2026-12-29 \
     --capital 100000 --risk-pct 1.5 --max-positions 6
   ```
   Optional flags:
   - `--strategies trend_pullback breakout_momentum mean_reversion` (or `all`)
   - `--per-ticker` to include a per-stock performance breakdown
   - `--synthetic` for deterministic offline testing
   - `--output-dir <dir>` to customize report output folder

2. Verify outputs in the output directory (`reports/` by default):
   - `strategy_comparison.png` — equity curves, drawdowns, CAGR/Win Rate, Sharpe/PF
   - `strategy_comparison.csv` & `trades_<strategy>.csv`

3. Summarize CAGR, Sharpe, Max Drawdown, Win Rate, Profit Factor, and Expectancy (R).
