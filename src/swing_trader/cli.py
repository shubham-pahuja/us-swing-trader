"""Command-line interface for running US equity swing trading backtests."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from swing_trader.charts import plot_strategy_comparison, plot_ticker_trades
from swing_trader.data import DEFAULT_US_TICKERS, load_universe
from swing_trader.engine import BacktestConfig
from swing_trader.portfolio import (
    compare_strategies_by_ticker,
    compare_strategies_portfolio,
)
from swing_trader.strategies import STRATEGY_REGISTRY, get_all_strategies, get_strategy


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="US Equities Swing Trading Backtesting & Strategy Comparison Engine"
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=DEFAULT_US_TICKERS,
        help="US equity tickers to backtest (default: AAPL MSFT NVDA AMZN META GOOGL JPM AVGO)",
    )
    parser.add_argument("--start", default="2021-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default="2025-12-31", help="End date YYYY-MM-DD")
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["all"],
        help=f"Strategies to run: 'all' or subset of {list(STRATEGY_REGISTRY.keys())}",
    )
    parser.add_argument("--capital", type=float, default=100_000.0, help="Initial capital ($)")
    parser.add_argument(
        "--risk-pct",
        type=float,
        default=1.0,
        help="Risk per trade as %% of equity to initial stop (default: 1.0)",
    )
    parser.add_argument(
        "--max-positions",
        type=int,
        default=5,
        help="Maximum concurrent open positions in portfolio mode (default: 5)",
    )
    parser.add_argument(
        "--slippage-bps",
        type=float,
        default=5.0,
        help="One-way slippage in basis points (default: 5.0)",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use deterministic synthetic US equity data instead of yfinance",
    )
    parser.add_argument(
        "--per-ticker",
        action="store_true",
        help="Also print a per-ticker breakdown table for each strategy",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
        help="Directory for charts, summary CSV, and trade logs (default: reports/)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data_cache"),
        help="Directory for cached yfinance CSVs (default: data_cache/)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    if "all" in [s.lower() for s in args.strategies]:
        strategies = get_all_strategies()
    else:
        strategies = [get_strategy(s) for s in args.strategies]

    print(
        f"Loading {len(args.tickers)} US equities ({', '.join(args.tickers)}) "
        f"from {args.start} to {args.end}..."
    )
    data, sources = load_universe(
        args.tickers,
        start=args.start,
        end=args.end,
        cache_dir=args.cache_dir,
        use_synthetic=args.synthetic,
    )
    unique_sources = sorted(set(sources.values()))
    print(f"Data source(s): {', '.join(unique_sources)}\n")

    config = BacktestConfig(
        initial_capital=args.capital,
        risk_per_trade_pct=args.risk_pct / 100.0,
        max_open_positions=args.max_positions,
        slippage_bps=args.slippage_bps,
    )

    results, summary_df = compare_strategies_portfolio(data, strategies, config=config)

    print("=== Portfolio Strategy Comparison ===")
    print(summary_df.to_string(index=False))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = args.output_dir / "strategy_comparison.csv"
    summary_df.to_csv(summary_csv, index=False)

    comp_chart = plot_strategy_comparison(
        results, args.output_dir / "strategy_comparison.png"
    )

    # Export trade logs and sample trade charts for the first ticker
    lead_ticker = next(iter(data.keys()))
    for res in results:
        slug = next(
            (s.slug for s in strategies if s.name == res.strategy_name),
            res.strategy_name.lower().replace(" ", "_"),
        )
        res.trades_dataframe().to_csv(args.output_dir / f"trades_{slug}.csv", index=False)
        plot_ticker_trades(res, lead_ticker, args.output_dir / f"chart_{slug}_{lead_ticker}.png")

    if args.per_ticker:
        print("\n=== Per-Ticker Breakdown ===")
        per_ticker_df = compare_strategies_by_ticker(data, strategies, config=config)
        print(per_ticker_df.to_string(index=False))
        per_ticker_df.to_csv(args.output_dir / "per_ticker_comparison.csv", index=False)

    print(f"\nSaved reports & charts to: {args.output_dir.resolve()}")
    print(f"  - Comparison chart: {comp_chart.name}")
    print(f"  - Summary table:    {summary_csv.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
