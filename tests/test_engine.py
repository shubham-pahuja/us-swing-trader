"""Unit tests for indicators, backtesting engine, and swing trading strategies."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swing_trader.data import generate_synthetic_ohlcv
from swing_trader.engine import BacktestConfig, BacktestEngine
from swing_trader.indicators import (
    adx,
    atr,
    bollinger_bands,
    donchian_channel,
    ema,
    relative_volume,
    rsi,
    supertrend,
)
from swing_trader.portfolio import compare_strategies_portfolio
from swing_trader.strategies import (
    BaseStrategy,
    BreakoutMomentumStrategy,
    MeanReversionStrategy,
    TrendPullbackStrategy,
    get_all_strategies,
)


def test_indicators_shapes_and_ranges():
    df = generate_synthetic_ohlcv("AAPL", start="2022-01-01", end="2024-12-31", seed=42)

    ema20 = ema(df["Close"], 20)
    assert len(ema20) == len(df)
    assert ema20.iloc[:19].isna().all()
    assert ema20.iloc[19:].notna().all()

    atr14 = atr(df, 14)
    assert (atr14.dropna() > 0).all()

    rsi14 = rsi(df["Close"], 14).dropna()
    assert ((rsi14 >= 0) & (rsi14 <= 100)).all()

    bb = bollinger_bands(df["Close"], 20, 2.0).dropna()
    assert (bb["bb_upper"] >= bb["bb_mid"]).all()
    assert (bb["bb_mid"] >= bb["bb_lower"]).all()

    adx_df = adx(df, 14).dropna()
    assert ((adx_df["adx"] >= 0) & (adx_df["adx"] <= 100)).all()

    st_df = supertrend(df, 10, 3.0)
    assert set(st_df["st_direction"].unique()).issubset({-1, 0, 1})

    dc = donchian_channel(df, 20).dropna()
    assert (dc["dc_upper"] >= dc["dc_lower"]).all()

    rv = relative_volume(df, 20).dropna()
    assert (rv > 0).all()


class _OneShotStrategy(BaseStrategy):
    """Deterministic strategy that triggers a single entry on bar index 5."""

    name = "OneShot"
    slug = "oneshot"

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["atr"] = 2.0
        out["entry_signal"] = False
        out["exit_signal"] = False
        out["stop_price"] = out["Close"] - 5.0
        out["target_price"] = out["Close"] + 10.0
        out["trailing_stop_level"] = np.nan
        out["signal_score"] = 1.0
        out.iloc[5, out.columns.get_loc("entry_signal")] = True
        return out


def test_engine_no_lookahead_and_stop_execution():
    dates = pd.bdate_range("2024-01-01", periods=15)
    # Price is 100 through bar 5, opens at 102 on bar 6 (entry), then drops to 90 on bar 8 (stop)
    prices = [100.0] * 6 + [102.0, 103.0, 90.0] + [100.0] * 6
    df = pd.DataFrame(
        {
            "Open": prices,
            "High": [p + 1.0 for p in prices],
            "Low": [p - 1.0 for p in prices],
            "Close": prices,
            "Volume": [1_000_000] * 15,
        },
        index=dates,
    )

    cfg = BacktestConfig(
        initial_capital=100_000.0,
        risk_per_trade_pct=0.01,
        slippage_bps=0.0,
        commission_per_share=0.0,
        min_commission=0.0,
    )
    res = BacktestEngine(cfg).run_single("TEST", df, _OneShotStrategy())

    assert len(res.trades) == 1
    trade = res.trades[0]
    # Signal on bar 5 -> filled on bar 6 Open (102.0), NOT bar 5 Close (100.0)
    assert trade.entry_date == dates[6]
    assert trade.entry_price == pytest.approx(102.0)
    # Bar 8 opens at 90 <= stop (95) -> gap stop fill at 90.0
    assert trade.exit_date == dates[8]
    assert trade.exit_price == pytest.approx(90.0)
    assert trade.exit_reason == "stop_loss_gap"


@pytest.mark.parametrize(
    "strategy",
    [
        TrendPullbackStrategy(),
        BreakoutMomentumStrategy(),
        MeanReversionStrategy(),
    ],
)
def test_all_strategies_run_cleanly(strategy: BaseStrategy):
    data = {
        t: generate_synthetic_ohlcv(t, start="2021-01-01", end="2024-12-31")
        for t in ["AAPL", "MSFT", "NVDA"]
    }
    res = BacktestEngine().run_portfolio(data, strategy)
    assert len(res.equity_curve) > 200
    assert res.metrics.final_equity > 0
    assert res.metrics.max_drawdown_pct <= 0.0


def test_portfolio_comparison_table():
    data = {
        t: generate_synthetic_ohlcv(t, start="2021-01-01", end="2024-12-31")
        for t in ["AAPL", "MSFT", "NVDA", "META"]
    }
    results, summary = compare_strategies_portfolio(data, get_all_strategies())
    assert len(results) == 3
    assert len(summary) == 3
    assert "Sharpe" in summary.columns
    assert "Profit Factor" in summary.columns
