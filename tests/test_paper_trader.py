"""Unit tests for the $1,000 automated paper trading portfolio engine."""

from __future__ import annotations

import pandas as pd
import pytest

from swing_trader.paper_trader import (
    PaperPortfolio,
    deploy_new_positions,
    format_paper_markdown,
    update_open_positions,
)


def test_deploy_respects_guards_and_macro_budget():
    port = PaperPortfolio(started_at="2026-12-29", initial_capital=1000.0, cash=1000.0)
    picks_payload = {
        "macro_brief": {"regime": "CAUTIOUS", "sizing_multiplier": 0.65},
        "Uptrend": [
            {
                "symbol": "AMGN",
                "last_date": "2026-12-28",
                "close": 475.0,
                "best_strategy": "Trend Pullback",
                "signal_status": "Recent Pullback (3d)",
                "stop_or_invalidation": 455.0,
                "days_to_earnings": None,
                "weekly_trend": "BULL",
            },
            {
                "symbol": "EARN",
                "last_date": "2026-12-28",
                "close": 100.0,
                "best_strategy": "Breakout Momentum",
                "signal_status": "EARNINGS 2d! (LIVE)",
                "stop_or_invalidation": 95.0,
                "days_to_earnings": 2,
                "weekly_trend": "BULL",
            },
            {
                "symbol": "REGN",
                "last_date": "2026-12-28",
                "close": 1000.0,
                "best_strategy": "Breakout Momentum",
                "signal_status": "Strong Trend / Ready",
                "stop_or_invalidation": 950.0,
                "days_to_earnings": None,
                "weekly_trend": "BULL",
            },
        ],
        "Mixed": [
            {
                "symbol": "BEARWK",
                "last_date": "2026-12-28",
                "close": 500.0,
                "best_strategy": "Trend Pullback",
                "signal_status": "Recent Pullback",
                "stop_or_invalidation": 450.0,
                "weekly_trend": "BEAR",
            },
            {
                "symbol": "TSLA",
                "last_date": "2026-12-28",
                "close": 385.0,
                "best_strategy": "Mean Reversion",
                "signal_status": "Oversold Dip Watch",
                "stop_or_invalidation": 350.0,
                "weekly_trend": "BULL",
            },
        ],
    }

    opened = deploy_new_positions(port, picks_payload)
    syms = [p.symbol for p in opened]
    assert "AMGN" in syms
    assert "REGN" in syms
    assert "TSLA" in syms
    assert "EARN" not in syms  # Blocked by 7-day earnings guard
    assert "BEARWK" not in syms  # Blocked by Mixed Wk:BEAR filter
    # Respects CAUTIOUS 75% max deployment cap
    assert port.invested_value() <= 755.0
    assert port.cash >= 245.0


def test_partial_t1_profit_and_breakeven_stop():
    port = PaperPortfolio(started_at="2026-12-28", initial_capital=1000.0, cash=1000.0)
    picks_payload = {
        "macro_brief": {"regime": "RISK-ON", "sizing_multiplier": 1.0},
        "Uptrend": [
            {
                "symbol": "TEST",
                "last_date": "2026-12-28",
                "close": 100.0,
                "best_strategy": "Breakout Momentum",
                "signal_status": "LIVE",
                "stop_or_invalidation": 95.0,
                "weekly_trend": "BULL",
            }
        ],
        "Mixed": [],
    }
    opened = deploy_new_positions(port, picks_payload, slippage_bps=0.0)
    assert len(opened) == 1
    pos = opened[0]
    assert pos.target_2r == pytest.approx(110.0)

    # Bar 1: spikes to 112 (hits T1=110 -> sells 50%, moves stop to breakeven 100)
    # Bar 2: drops to 99 -> triggers breakeven stop at 100!
    dates = pd.bdate_range("2026-12-28", periods=3)
    df = pd.DataFrame(
        {
            "Open": [100.0, 102.0, 105.0],
            "High": [101.0, 112.0, 106.0],
            "Low": [99.0, 101.0, 99.0],
            "Close": [100.0, 108.0, 99.5],
            "Volume": [1_000_000] * 3,
        },
        index=dates,
    )
    # Pad earlier bars so indicators have enough history
    pad_dates = pd.bdate_range(end="2026-12-25", periods=30)
    pad = pd.DataFrame(
        {
            "Open": [100.0] * 30,
            "High": [101.0] * 30,
            "Low": [99.0] * 30,
            "Close": [100.0] * 30,
            "Volume": [1_000_000] * 30,
        },
        index=pad_dates,
    )
    full_df = pd.concat([pad, df])

    events = update_open_positions(port, {"TEST": full_df}, slippage_bps=0.0)
    assert len(events) == 2
    assert events[0]["action"] == "PARTIAL_50_T1"
    assert events[0]["pnl"] > 0
    assert events[1]["action"] == "CLOSE"
    assert events[1]["reason"] == "breakeven_stop"
    assert port.total_equity() > 1000.0
    md = format_paper_markdown(port, events)
    assert "Paper Trading Portfolio" in md
