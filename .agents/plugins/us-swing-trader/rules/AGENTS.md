# US Swing Trader Plugin Rules

Follow these rules whenever using the `us-swing-trader` plugin skills (`swing-screening-agent`, `swing-backtester`, `indmoney-portfolio-sync`):

1. **Zero Lookahead Bias in Backtests**: Signals evaluated on bar `t` close must always fill at bar `t+1` open. Never evaluate entries or exits using future bar data.
2. **Strict Position Sizing & Risk Management**: Always size long entries using fixed-fractional risk to the initial ATR/Supertrend stop-loss (default `1.0%–1.5%` equity risk per trade). Never size new long entries on stocks classified in `Downtrend`.
3. **INDmoney Security & Authentication**:
   - Never print, log, or ask the user to paste `INDMONEY_TOKEN` or `INDMONEY_ACCESS_TOKEN` in chat.
   - INDmoney Global Stocks endpoints (`api.indmoney.com/global/v1/*`) require `Authorization: Bearer <token>`.
   - Tokens expire daily at **07:00 IST**; if an API call returns HTTP 401, prompt the user to refresh their token at `https://indstocks.com/app/api-trading/access-tokens` via a secure credential prompt.
4. **Live Market Data Integrity**: Live portfolio scans and daily screening picks must use real market OHLCV data (`yfinance`) and must never silently substitute synthetic data for live actionable recommendations.
5. **Concentration Awareness**: When recommending new US equity setups for a portfolio with existing INDmoney holdings, flag held tickers (`[HELD]` / `*`) and note sector or pairwise correlation overlap (e.g., AI/Semis/Optics clusters).
