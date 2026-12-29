---
name: indmoney-portfolio-sync
description: >-
  Use this skill when the user asks to fetch their INDmoney US stocks portfolio
  and USD wallet balance, run a live swing health scan on their holdings, or
  check portfolio volatility, SPY/QQQ beta, theme concentration, and pairwise
  correlations.
---

# INDmoney Portfolio Sync & Risk Scanner

Reads active US equity holdings and USD wallet balances via the official
INDmoney Global Stocks API (`Authorization: Bearer <token>`), runs a live swing
technical scan, and computes portfolio concentration & correlation risk.

## Prerequisites

- Environment variable `INDMONEY_TOKEN` (or `INDMONEY_ACCESS_TOKEN`) generated
  from `https://indstocks.com/app/api-trading/access-tokens`.
- Tokens expire daily at **07:00 IST**. If a call returns HTTP 401, request a
  fresh token via a secure credential prompt (never ask for tokens in chat).

## Steps

1. Sync portfolio, run live swing scan, and compute correlation risk:
   [run_portfolio_scan.sh](./scripts/run_portfolio_scan.sh)
   ```bash
   # Use cached holdings CSV (fast, no API call)
   ./scripts/run_portfolio_scan.sh

   # Refresh live holdings from INDmoney API first
   ./scripts/run_portfolio_scan.sh --refresh
   ```

2. Inspect outputs in `/home/antigravity/swing_trader/reports/`:
   - `indmoney_us_holdings.csv` — active US holdings snapshot
   - `live_swing_scan.csv` & `live_swing_scan.png` — P&L, trend, trailing stops
   - `portfolio_correlation.csv` & `portfolio_risk_dashboard.png` — beta, vol, theme risk

3. Report unrealized P&L, holdings in `Uptrend` vs `Mixed` vs `Downtrend`,
   trailing stops, and any high-correlation (>0.80) duplicate clusters.
