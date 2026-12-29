# US Equities Swing Trading Backtesting & Strategy Suite

A modular Python backtesting engine and multi-strategy suite for **US Equities (NYSE/NASDAQ)** featuring realistic next-bar open execution, ATR volatility position sizing, trailing stops, slippage/commission modeling, and publication-quality performance charts.

## Strategies Included

1. **Trend Pullback (`trend_pullback`)** — *EMA + Supertrend + ADX*
   - **Regime**: `Close > EMA(200)`, `EMA(50) > EMA(200)`, bullish `Supertrend(10, 3.0)`, `ADX(14) >= 18`, `+DI > -DI`.
   - **Entry**: Pullback to `EMA(20)` with a bullish reversal close back above `EMA(20)` and healthy `RSI(14)` reset (`38–68`).
   - **Exit**: Initial stop at `min(Supertrend, Close - 2.0 * ATR)`, trailing stop via Supertrend / `2.5 * ATR`, or exit on Supertrend flip / close below `EMA(50)`.

2. **Breakout Momentum (`breakout_momentum`)** — *Donchian + Volume Surge + 52W High*
   - **Regime**: Within 15% of 52-week high, `Close > EMA(200)` and `EMA(50) > EMA(200)`.
   - **Entry**: Close breaks above 20-day Donchian high with Relative Volume `>= 1.35x` 20-day average.
   - **Exit**: Initial stop at `Close - 2.0 * ATR`, trailing stop at 10-day Donchian low / `2.5 * ATR`.

3. **Mean Reversion (`mean_reversion`)** — *RSI + Bollinger Bands + Oversold Bounce*
   - **Regime**: `Close > SMA(200)` (only buys pullbacks in structurally healthy stocks).
   - **Entry**: `RSI(2) <= 15` (or `RSI(14) <= 35`) AND `Close <= Lower Bollinger Band(20, 2.0)`.
   - **Exit**: Target at `SMA(20)` (middle band) or `RSI(2) >= 75`, hard stop at `Close - 2.5 * ATR`, max 10 trading days time stop.

## Quickstart

```bash
# Activate virtual environment
source .venv/bin/activate

# Run full multi-strategy comparison on default US equities (live yfinance with cache)
python -m swing_trader.cli

# Custom universe, dates, and risk sizing
python -m swing_trader.cli \
  --tickers AAPL MSFT NVDA AMZN META GOOGL JPM AVGO \
  --start 2021-01-01 --end 2025-12-31 \
  --capital 100000 --risk-pct 1.0 --max-positions 5 \
  --per-ticker

# Offline deterministic synthetic test mode
python -m swing_trader.cli --synthetic

# Run unit tests
pytest
```

## Outputs (`reports/`)
- `strategy_comparison.png` — Equity curves vs. Buy & Hold benchmark, underwater drawdowns, CAGR/Win Rate, and Sharpe/Profit Factor comparison.
- `chart_<strategy>_<ticker>.png` — Price action, strategy overlays, entry/exit markers, and indicator sub-panel.
- `strategy_comparison.csv` & `trades_<strategy>.csv` — Full metrics summary and trade-by-trade blotters.
