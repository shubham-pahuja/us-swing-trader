"""Unit tests for the Swing Trading Screening Agent."""

from __future__ import annotations

from swing_trader.agent import evaluate_universe, select_top_picks, write_markdown_brief
from swing_trader.data import generate_synthetic_ohlcv


def test_agent_classifies_and_ranks_three_categories(tmp_path):
    tickers = ["AAPL", "MSFT", "NVDA", "META", "AMZN", "GOOGL", "JPM", "AVGO", "TSLA", "AMD"]
    history = {
        t: generate_synthetic_ohlcv(t, start="2023-01-01", end="2026-12-28")
        for t in tickers
    }

    buckets = evaluate_universe(history, held_symbols={"NVDA", "META"})
    assert set(buckets.keys()) == {"Uptrend", "Mixed", "Downtrend"}
    total = sum(len(v) for v in buckets.values())
    assert total == len(tickers)

    # Verify descending score order inside each category
    for items in buckets.values():
        scores = [c.score for c in items]
        assert scores == sorted(scores, reverse=True)

    picks = select_top_picks(buckets, top_n=5)
    for items in picks.values():
        assert len(items) <= 5

    brief = write_markdown_brief(picks, len(history), tmp_path / "brief.md")
    text = brief.read_text(encoding="utf-8")
    assert "Uptrend" in text
    assert "Mixed" in text
    assert "Downtrend" in text
