---
name: swing-screening-agent
description: >-
  Use this skill when the user asks for top US equity swing trading picks,
  daily stock scans, or ranked recommendations across Uptrend, Mixed, and
  Downtrend market regimes using Trend Pullback, Breakout Momentum, and
  Mean Reversion strategies.
---

# Swing Screening Agent

Scans 80+ liquid US equities (plus any held INDmoney US positions) using live
`yfinance` OHLCV data, evaluates all three swing strategies, classifies stocks
into **Uptrend**, **Mixed**, and **Downtrend**, and outputs the Top 5–10 picks
per category with triggers, ATR/Supertrend stops, and risk %.

## Steps

1. Run the screening agent script:
   [run_agent.sh](./scripts/run_agent.sh)
   ```bash
   ./scripts/run_agent.sh --top-n 8 --capital 18500 --risk-pct 1.5
   ```
   Optional flags:
   - `--top-n <5..10>`: number of picks per category (default `8`).
   - `--tickers AAPL MSFT ...`: override the default 80-stock US universe.
   - `--holdings-csv <path>`: tag held INDmoney positions with `*` / `[HELD]`.

2. Inspect generated outputs in `/home/antigravity/swing_trader/reports/`:
   - `agent_daily_brief.md` — full Markdown daily briefing
   - `agent_top_picks.png` — 3-panel visual scorecard
   - `agent_picks.csv` & `agent_picks.json` — structured picks

3. Present the Top 5–10 picks grouped by **Uptrend**, **Mixed**, and
   **Downtrend**, highlighting held positions (`*`) and key diversification ideas.
