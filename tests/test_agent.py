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


def test_earnings_guard_penalizes_and_flags():
    from swing_trader.agent import apply_earnings_guard

    tickers = ["AAPL", "MSFT", "NVDA", "SPY"]
    history = {
        t: generate_synthetic_ohlcv(t, start="2023-01-01", end="2026-12-28")
        for t in tickers
    }
    buckets = evaluate_universe(history)
    long_items = buckets["Uptrend"] + buckets["Mixed"]
    assert len(long_items) > 0
    target = long_items[0]
    orig_score = target.score

    apply_earnings_guard(buckets, {target.symbol: 3}, blackout_days=7)
    assert target.days_to_earnings == 3
    assert target.score < orig_score
    assert "EARNINGS 3d!" in target.signal_status


def test_book_indicators_vcp_weekly_rs():
    from swing_trader.indicators import (
        relative_strength_vs_benchmark,
        vcp_contraction_ratio,
        weekly_trend_state,
    )

    spy = generate_synthetic_ohlcv("SPY", start="2024-01-01", end="2026-12-28", seed=1)
    nvda = generate_synthetic_ohlcv("NVDA", start="2024-01-01", end="2026-12-28", seed=2)

    vcp = vcp_contraction_ratio(nvda).dropna()
    assert len(vcp) > 50
    assert (vcp > 0).all()

    wk = weekly_trend_state(nvda)
    assert wk in {"BULL", "BEAR", "NEUTRAL"}

    rs = relative_strength_vs_benchmark(nvda["Close"], spy["Close"])
    assert isinstance(rs, float)


def test_correlation_cluster_cap_and_holdings_json(tmp_path):
    import json
    from swing_trader.agent import StockCandidate, load_held_symbols

    # 3 identical (corr=1.0) stocks + 1 independent stock
    base = generate_synthetic_ohlcv("CVX", start="2025-01-01", end="2026-12-28", seed=10)
    other = generate_synthetic_ohlcv("MSFT", start="2025-01-01", end="2026-12-28", seed=99)
    history = {"CLONE1": base, "CLONE2": base.copy(), "CLONE3": base.copy(), "INDEP": other}

    def _cand(sym: str, score: float) -> StockCandidate:
        return StockCandidate(
            symbol=sym, category="Uptrend", held=False, last_date="2026-12-28",
            close=100.0, score=score, best_strategy="Breakout Momentum",
            signal_status="LIVE", rsi_14=60.0, rsi_2=50.0, adx_14=25.0,
            vs_ema20_pct=2.0, vs_52w_high_pct=-1.0, rel_vol=1.5, atr_14=2.0,
            trigger_level=101.0, stop_or_invalidation=96.0, risk_pct=4.0,
            suggested_shares=50, rationale="test",
        )

    buckets = {
        "Uptrend": [_cand("CLONE1", 90), _cand("CLONE2", 89), _cand("CLONE3", 88), _cand("INDEP", 75)],
        "Mixed": [],
        "Downtrend": [],
    }
    picks = select_top_picks(buckets, top_n=3, history=history, corr_threshold=0.80, max_per_cluster=2)
    syms = [c.symbol for c in picks["Uptrend"]]
    assert syms == ["CLONE1", "CLONE2", "INDEP"]

    jpath = tmp_path / "holdings.json"
    jpath.write_text(json.dumps({"tickers": ["nvda", "meta"]}), encoding="utf-8")
    assert load_held_symbols(holdings_json=jpath) == {"NVDA", "META"}


def test_breadth_and_premarket_gap_guard():
    from swing_trader.agent import apply_premarket_gap_guard
    from swing_trader.breadth import (
        compute_market_breadth_and_sectors,
        format_breadth_markdown,
    )

    tickers = ["SPY", "XLK", "XLE", "XLF", "AAPL", "MSFT", "NVDA", "CVX"]
    history = {
        t: generate_synthetic_ohlcv(t, start="2024-01-01", end="2026-12-28")
        for t in tickers
    }
    breadth = compute_market_breadth_and_sectors(history)
    assert breadth.universe_size == 4
    assert len(breadth.sector_ranks) == 3
    md = format_breadth_markdown(breadth)
    assert "Market Breadth & Sector Rotation" in md

    buckets = evaluate_universe(history)
    picks = select_top_picks(buckets, top_n=4)
    longs = picks["Uptrend"] + picks["Mixed"]
    assert len(longs) > 0
    cand = longs[0]
    assert cand.target_2r > cand.trigger_level

    apply_premarket_gap_guard(picks, {cand.symbol: 6.5}, chase_threshold_pct=4.0)
    assert cand.premarket_gap_pct == 6.5
    assert "NO CHASE" in cand.signal_status


def test_held_advisory_suggestions_and_overlap():
    from swing_trader.agent import StockCandidate, format_held_advisory_markdown

    base = generate_synthetic_ohlcv("MU", start="2025-01-01", end="2026-12-28", seed=7)
    history = {"MU": base, "DRAM": base.copy(), "ANET": generate_synthetic_ohlcv("ANET", start="2025-01-01", end="2026-12-28", seed=8)}
    cands = [
        StockCandidate(
            symbol="ANET", category="Uptrend", held=True, last_date="2026-12-28",
            close=235.0, score=75.0, best_strategy="Breakout Momentum",
            signal_status="Strong Trend", rsi_14=70.0, rsi_2=85.0, adx_14=26.0,
            vs_ema20_pct=11.5, vs_52w_high_pct=-2.0, rel_vol=1.1, atr_14=6.0,
            trigger_level=240.0, stop_or_invalidation=214.0, risk_pct=8.9,
            suggested_shares=10, rationale="test", rs_vs_spy_pct=26.0, weekly_trend="BULL",
        ),
        StockCandidate(
            symbol="MU", category="Mixed", held=True, last_date="2026-12-28",
            close=746.0, score=66.0, best_strategy="Trend Pullback",
            signal_status="Recent Pullback", rsi_14=48.0, rsi_2=5.0, adx_14=16.0,
            vs_ema20_pct=-1.5, vs_52w_high_pct=-40.0, rel_vol=1.0, atr_14=20.0,
            trigger_level=876.0, stop_or_invalidation=608.0, risk_pct=18.0,
            suggested_shares=1, rationale="test", rs_vs_spy_pct=-30.0, weekly_trend="BEAR",
        ),
        StockCandidate(
            symbol="DRAM", category="Downtrend", held=True, last_date="2026-12-28",
            close=40.0, score=70.0, best_strategy="Avoid / Short Breakdown",
            signal_status="BEARISH TREND", rsi_14=47.0, rsi_2=30.0, adx_14=12.0,
            vs_ema20_pct=-2.4, vs_52w_high_pct=-35.0, rel_vol=1.0, atr_14=1.5,
            trigger_level=38.0, stop_or_invalidation=43.5, risk_pct=8.8,
            suggested_shares=0, rationale="test", rs_vs_spy_pct=-37.0, weekly_trend="BEAR",
        ),
    ]
    md = format_held_advisory_markdown(cands, history=history)
    assert "TAKE PARTIAL / TIGHTEN STOP" in md
    assert "TRIM / EXIT ON BOUNCE" in md
    assert "Duplicate Risk Overlap" in md
    assert "`MU`↔`DRAM`" in md or "`DRAM`↔`MU`" in md




