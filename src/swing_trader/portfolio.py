"""Multi-strategy comparison runner and summary table builder."""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from swing_trader.engine import BacktestConfig, BacktestEngine, BacktestResult
from swing_trader.strategies.base import BaseStrategy


def compare_strategies_portfolio(
    data: Dict[str, pd.DataFrame],
    strategies: List[BaseStrategy],
    config: Optional[BacktestConfig] = None,
) -> tuple[List[BacktestResult], pd.DataFrame]:
    """Run all strategies over a shared US equity portfolio and return comparison table."""
    engine = BacktestEngine(config or BacktestConfig())
    results: List[BacktestResult] = []
    rows: List[dict] = []

    for strat in strategies:
        res = engine.run_portfolio(data, strat)
        results.append(res)
        rows.append(res.metrics.to_dict())

    summary_df = pd.DataFrame(rows).sort_values("Sharpe", ascending=False).reset_index(drop=True)
    return results, summary_df


def compare_strategies_by_ticker(
    data: Dict[str, pd.DataFrame],
    strategies: List[BaseStrategy],
    config: Optional[BacktestConfig] = None,
) -> pd.DataFrame:
    """Run each strategy independently on each ticker to inspect per-stock edge."""
    engine = BacktestEngine(config or BacktestConfig())
    rows: List[dict] = []

    for ticker, df in data.items():
        for strat in strategies:
            res = engine.run_single(ticker, df, strat)
            rows.append(res.metrics.to_dict())

    return pd.DataFrame(rows)
