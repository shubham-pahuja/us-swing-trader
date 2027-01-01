"""Unit tests for INDmoney US Stocks fee model and paper/backtest integration."""

from __future__ import annotations

import pandas as pd
import pytest

from swing_trader.engine import BacktestConfig, BacktestEngine
from swing_trader.fees import indmoney_us_fee
from swing_trader.paper_trader import PaperPortfolio, deploy_new_positions, update_open_positions


def test_plan_b_small_order_hits_min_brokerage():
    # $250 buy: brokerage = max($0.60, $0.25) = $0.60; GST = $0.108; IFSCA = $0.0125 -> $0.7205
    buy_fee = indmoney_us_fee(250.0, side="buy", plan="plan_b")
    assert buy_fee == pytest.approx(0.7205, abs=1e-4)

    # $250 sell adds SEC fee (0.00206% = $0.00515) -> $0.7257
    sell_fee = indmoney_us_fee(250.0, side="sell", plan="plan_b")
    assert sell_fee == pytest.approx(0.7257, abs=1e-4)
    assert sell_fee > buy_fee


def test_plan_b_mid_and_cap_orders():
    # $1,000 buy: brokerage = $1.00, GST = $0.18, IFSCA = $0.05 -> $1.23
    assert indmoney_us_fee(1000.0, side="buy", plan="plan_b") == pytest.approx(1.23, abs=1e-4)
    # $1,000 sell: + $0.0206 SEC -> $1.2506
    assert indmoney_us_fee(1000.0, side="sell", plan="plan_b") == pytest.approx(1.2506, abs=1e-4)
    # $20,000 buy: brokerage capped at $10.00, GST = $1.80, IFSCA = $1.00 -> $12.80
    assert indmoney_us_fee(20000.0, side="buy", plan="plan_b") == pytest.approx(12.80, abs=1e-4)


def test_plan_a_vs_plan_b_crossover_at_240():
    # Below $240, Plan A is cheaper; above $240, Plan B is strictly cheaper
    assert indmoney_us_fee(100.0, "buy", "plan_a") < indmoney_us_fee(100.0, "buy", "plan_b")
    assert indmoney_us_fee(500.0, "buy", "plan_b") < indmoney_us_fee(500.0, "buy", "plan_a")


def test_engine_default_fee_model_is_plan_b():
    engine = BacktestEngine(BacktestConfig())
    assert engine.config.fee_model == "indmoney_plan_b"
    assert engine._commission(10, 100.0, "buy") == pytest.approx(1.23, abs=1e-4)
    assert engine._commission(10, 100.0, "sell") == pytest.approx(1.2506, abs=1e-4)


def test_paper_trader_deducts_plan_b_entry_and_exit_fees():
    portfolio = PaperPortfolio(started_at="2027-01-01", initial_capital=1000.0, cash=1000.0, fee_plan="plan_b")
    picks = {
        "macro_brief": {"sizing_multiplier": 1.0},
        "Uptrend": [
            {
                "symbol": "TEST",
                "best_strategy": "Trend Pullback",
                "signal_status": "LIVE",
                "close": 100.0,
                "stop_or_invalidation": 95.0,
                "last_date": "2027-01-02",
            }
        ],
        "Mixed": [],
    }
    opened = deploy_new_positions(portfolio, picks, slippage_bps=0.0)
    assert len(opened) == 1
    pos = opened[0]
    assert pos.entry_fee == pytest.approx(0.7205, abs=1e-3)
    assert portfolio.total_fees_paid == pytest.approx(pos.entry_fee, abs=1e-4)
    assert portfolio.cash + pos.shares * pos.entry_price + portfolio.total_fees_paid == pytest.approx(1000.0, abs=0.02)

    # Trigger stop exit on next bar -> exit fee deducted and realized PnL is net of both fees
    hist = {
        "TEST": pd.DataFrame(
            {"Open": [99.0], "High": [99.5], "Low": [94.0], "Close": [94.5], "Volume": [1_000_000]},
            index=pd.DatetimeIndex(["2027-01-03"]),
        )
    }
    events = update_open_positions(portfolio, hist, slippage_bps=0.0)
    assert len(events) == 1
    assert events[0]["fee"] > 1.40  # ~$0.72 buy + ~$0.72 sell
    assert portfolio.total_fees_paid > 1.40
    # Equity equals initial capital + net realized PnL
    assert portfolio.cash == pytest.approx(1000.0 + portfolio.realized_pnl, abs=0.02)
