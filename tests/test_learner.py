"""Unit tests for the daily self-learning feedback loop."""

from __future__ import annotations

import pandas as pd

from swing_trader.learner import (
    load_weights,
    log_daily_picks,
    run_learning_cycle,
)


def _make_bars(start: str, closes: list[float], lows: list[float] | None = None) -> pd.DataFrame:
    dates = pd.bdate_range(start=start, periods=len(closes))
    lows = lows or [c * 0.99 for c in closes]
    return pd.DataFrame(
        {
            "Open": closes,
            "High": [c * 1.01 for c in closes],
            "Low": lows,
            "Close": closes,
            "Volume": [1_000_000] * len(closes),
        },
        index=dates,
    )


def test_learning_loop_grades_wins_and_diagnoses_mistakes(tmp_path):
    state_dir = tmp_path / "state"

    # Log 1 winning pullback pick and 1 overbought low-volume breakout stop-out mistake
    picks = {
        "Uptrend": [
            {
                "symbol": "WINR",
                "last_date": "2026-12-01",
                "close": 100.0,
                "best_strategy": "Trend Pullback",
                "signal_status": "LIVE PULLBACK",
                "score": 80.0,
                "stop_or_invalidation": 95.0,
                "rsi_14": 55.0,
                "adx_14": 25.0,
                "rel_vol": 1.4,
                "vs_52w_high_pct": -3.0,
            },
            {
                "symbol": "FAIL",
                "last_date": "2026-12-01",
                "close": 100.0,
                "best_strategy": "Breakout Momentum",
                "signal_status": "LIVE BREAKOUT",
                "score": 78.0,
                "stop_or_invalidation": 95.0,
                "rsi_14": 74.0,  # Overbought chase
                "adx_14": 15.0,  # Weak ADX chop
                "rel_vol": 0.9,  # Low volume breakout
                "vs_52w_high_pct": -1.0,
            },
        ],
        "Mixed": [],
        "Downtrend": [],
    }

    added = log_daily_picks(picks, state_dir=state_dir)
    assert added == 2
    # Deduplication check
    assert log_daily_picks(picks, state_dir=state_dir) == 0

    history = {
        # WINR rallies from 100 -> 112 over next 5 bars
        "WINR": _make_bars("2026-12-01", [100, 101, 104, 107, 110, 112]),
        # FAIL drops through stop (95) on day 3
        "FAIL": _make_bars(
            "2026-12-01",
            [100, 100, 97, 93, 92, 91],
            lows=[99, 98, 96, 92, 91, 90],
        ),
    }

    before = load_weights(state_dir)
    summary = run_learning_cycle(history, state_dir=state_dir, horizon_bars=5)
    after = summary["weights"]

    assert summary["newly_evaluated"] == 2
    assert after.total_evaluated == 2
    assert after.total_wins == 1
    assert after.total_mistakes == 1
    assert after.rolling_hit_rate_pct == 50.0

    # Winning strategy boosted, mistake strategy penalized
    assert after.strategy_multipliers["Trend Pullback"] > before.strategy_multipliers["Trend Pullback"]
    assert after.strategy_multipliers["Breakout Momentum"] < before.strategy_multipliers["Breakout Momentum"]

    # Root-cause mistake adjustments applied
    assert after.feature_weights["overbought_penalty"] > before.feature_weights["overbought_penalty"]
    assert after.feature_weights["adx_scale"] > before.feature_weights["adx_scale"]
    assert after.feature_weights["rel_vol_scale"] > before.feature_weights["rel_vol_scale"]
    assert after.ticker_adjustments["FAIL"] < 0
    assert len(after.recent_lessons) == 1
    assert "chased_overbought_rsi" in after.recent_lessons[0]


def test_walkforward_calibration_seeds_weights(tmp_path):
    from swing_trader.data import generate_synthetic_ohlcv
    from swing_trader.learner import calibrate_weights_walkforward

    history = {
        t: generate_synthetic_ohlcv(t, start="2023-01-01", end="2026-12-28")
        for t in ["AAPL", "MSFT", "NVDA", "META", "AMZN"]
    }
    res = calibrate_weights_walkforward(history, state_dir=tmp_path / "state")
    assert res["total_samples"] > 0
    w = load_weights(tmp_path / "state")
    assert (tmp_path / "state" / "weights.json").exists()
    assert any("Walk-forward 2Y calibration" in l for l in w.recent_lessons)

