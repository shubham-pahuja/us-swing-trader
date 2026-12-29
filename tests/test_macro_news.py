"""Unit tests for pre-market geopolitical news & cross-asset macro regime analyzer."""

from __future__ import annotations

from swing_trader.macro_news import (
    NewsHeadline,
    build_macro_brief,
    format_macro_markdown,
    score_headline,
)


def test_headline_scoring_risk_off_and_risk_on():
    sent, score, tags = score_headline("US announces new China tariffs and semiconductor export controls")
    assert sent == "RISK-OFF"
    assert score > 0
    assert "Trade / Tariffs" in tags

    sent_on, score_on, _ = score_headline("Fed signals rate cut as ceasefire peace deal lifts Wall Street")
    assert sent_on == "RISK-ON"
    assert score_on < 0


def test_macro_brief_shifts_regime_and_sizing():
    # Calm risk-on environment
    calm = build_macro_brief(
        snapshot={"^VIX": {"last": 14.5, "change_pct": -2.0}, "CL=F": {"last": 70.0, "change_pct": 0.4}},
        spy_above_200=True,
        headlines=[],
    )
    assert calm.regime == "RISK-ON"
    assert calm.sizing_multiplier == 1.0

    # Geopolitical shock + VIX spike + SPY below 200 SMA
    shock_headlines = [
        NewsHeadline("Missile strike escalates conflict; oil spike rattles markets", "Feed", "", "RISK-OFF", 4.5, ["Geopolitical Conflict"]),
        NewsHeadline("New chip export ban and trade war tariffs announced", "Feed", "", "RISK-OFF", 4.0, ["Chip / Export Curbs"]),
    ]
    shock = build_macro_brief(
        snapshot={"^VIX": {"last": 29.5, "change_pct": 14.0}, "CL=F": {"last": 88.0, "change_pct": 5.2}},
        spy_above_200=False,
        headlines=shock_headlines,
    )
    assert shock.regime == "RISK-OFF"
    assert shock.sizing_multiplier == 0.40
    md = format_macro_markdown(shock)
    assert "RISK-OFF" in md
    assert "40%" in md


def test_word_boundary_no_false_war_match_and_futures_impact():
    # 'warns' must NOT trigger the 'war' geopolitical conflict keyword
    sent, score, tags = score_headline("Wall Street sees 2027 stock gains but warns of AI, rate risks")
    assert "Geopolitical Conflict" not in tags
    assert sent == "NEUTRAL"

    # Real-world military strike & attack headlines must be caught as RISK-OFF
    s1, sc1, t1 = score_headline("Wall Street ends lower as Cuba attack dampens risk appetite - Reuters")
    assert s1 == "RISK-OFF" and sc1 >= 2.0 and "Geopolitical Conflict" in t1

    s2, sc2, t2 = score_headline("Nasdaq Sent Lower By Cuba Strike, Chip Bill - WSJ")
    assert s2 == "RISK-OFF" and sc2 >= 3.0
    assert "Geopolitical Conflict" in t2 and "Chip / Export Curbs" in t2

    # Weak pre-market US futures (ES=F / NQ=F) should raise risk index & add tilt
    weak_fut = build_macro_brief(
        snapshot={"ES=F": {"last": 5800.0, "change_pct": -1.6}, "NQ=F": {"last": 20100.0, "change_pct": -2.1}},
        spy_above_200=True,
        headlines=[],
    )
    assert weak_fut.risk_index >= 38.0
    assert any("Futures" in t for t in weak_fut.sector_tilts)

