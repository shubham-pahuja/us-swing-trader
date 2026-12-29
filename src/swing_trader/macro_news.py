"""Pre-market geopolitical news & cross-asset macro regime analyzer.

Uses zero-key public RSS feeds (Google News Geopolitics/Macro/Markets, Yahoo
Finance, CNBC) plus cross-asset market gauges via yfinance (^VIX, SPY, QQQ,
CL=F Crude Oil, GC=F Gold, ^TNX 10Y Yield) to classify the daily trading
environment into RISK-ON, CAUTIOUS, or RISK-OFF and adjust position sizing.
"""

from __future__ import annotations

import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

RSS_FEEDS: List[Tuple[str, str]] = [
    (
        "Geopolitics & Markets",
        "https://news.google.com/rss/search?q=(geopolitics+OR+tariffs+OR+sanctions+OR+war+OR+strike+OR+attack+OR+oil+OR+Fed)+AND+(stock+market+OR+wall+street+OR+Nasdaq)+when:2d&hl=en-US&gl=US&ceid=US:en",
    ),
    (
        "Breaking World & Conflict",
        "https://news.google.com/rss/search?q=(airstrikes+OR+military+strike+OR+blockade+OR+retaliation+OR+Hormuz+OR+sanctions)+when:2d&hl=en-US&gl=US&ceid=US:en",
    ),
    (
        "Semis & Trade Policy",
        "https://news.google.com/rss/search?q=(semiconductors+OR+NVIDIA+OR+TSMC+OR+export+controls+OR+chip+bill+OR+China+tariffs)+when:3d&hl=en-US&gl=US&ceid=US:en",
    ),
    (
        "CNBC Top Markets",
        "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664",
    ),
]

RISK_OFF_KEYWORDS: Dict[str, Tuple[float, str]] = {
    "war": (2.5, "Geopolitical Conflict"),
    "missile": (2.5, "Geopolitical Conflict"),
    "airstrike": (2.5, "Geopolitical Conflict"),
    "airstrikes": (2.5, "Geopolitical Conflict"),
    "strike": (2.0, "Geopolitical Conflict"),
    "strikes": (2.2, "Geopolitical Conflict"),
    "attack": (2.2, "Geopolitical Conflict"),
    "attacks": (2.2, "Geopolitical Conflict"),
    "bombing": (2.5, "Geopolitical Conflict"),
    "blockade": (2.2, "Geopolitical Conflict"),
    "retaliation": (2.0, "Geopolitical Conflict"),
    "invasion": (3.0, "Geopolitical Conflict"),
    "escalation": (2.0, "Geopolitical Conflict"),
    "conflict": (1.5, "Geopolitical Conflict"),
    "sanctions": (1.8, "Trade / Sanctions"),
    "tariff": (1.8, "Trade / Tariffs"),
    "tariffs": (2.0, "Trade / Tariffs"),
    "trade war": (2.5, "Trade / Tariffs"),
    "export ban": (2.2, "Chip / Export Curbs"),
    "export control": (2.0, "Chip / Export Curbs"),
    "export controls": (2.0, "Chip / Export Curbs"),
    "chip curb": (2.0, "Chip / Export Curbs"),
    "chip curbs": (2.0, "Chip / Export Curbs"),
    "chip controls": (2.0, "Chip / Export Curbs"),
    "chip bill": (1.8, "Chip / Export Curbs"),
    "chip limits": (2.0, "Chip / Export Curbs"),
    "recession": (2.0, "Macro Growth"),
    "stagflation": (2.2, "Macro Inflation"),
    "rate hike": (2.0, "Central Bank / Fed"),
    "rate hikes": (2.0, "Central Bank / Fed"),
    "hawkish": (1.5, "Central Bank / Fed"),
    "inflation surge": (2.0, "Macro Inflation"),
    "oil spike": (1.8, "Energy Shock"),
    "shutdown": (1.5, "Fiscal / Policy"),
    "default": (2.0, "Credit / Sovereign"),
    "selloff": (1.5, "Market Stress"),
    "plunge": (1.5, "Market Stress"),
    "crash": (2.0, "Market Stress"),
}

RISK_ON_KEYWORDS: Dict[str, float] = {
    "ceasefire": 2.2,
    "peace deal": 2.2,
    "truce": 2.0,
    "tariff relief": 2.0,
    "trade deal": 2.0,
    "rate cut": 1.8,
    "dovish": 1.5,
    "stimulus": 1.5,
    "cooling inflation": 1.8,
    "soft landing": 1.5,
    "rally": 1.2,
    "record high": 1.2,
}

MACRO_TICKERS: Dict[str, str] = {
    "ES=F": "S&P 500 Futures",
    "NQ=F": "Nasdaq 100 Futures",
    "SPY": "S&P 500 (SPY)",
    "QQQ": "Nasdaq 100 (QQQ)",
    "^VIX": "Volatility (VIX)",
    "CL=F": "WTI Crude Oil",
    "GC=F": "Gold Futures",
    "^TNX": "US 10Y Yield (%)",
}


@dataclass
class NewsHeadline:
    title: str
    source: str
    published: str
    sentiment: str  # "RISK-OFF", "RISK-ON", "NEUTRAL"
    risk_score: float
    tags: List[str] = field(default_factory=list)


@dataclass
class MacroBrief:
    generated_at: str
    regime: str  # "RISK-ON", "CAUTIOUS", "RISK-OFF"
    sizing_multiplier: float  # 1.0, 0.65, or 0.40
    risk_index: float  # 0 (calm) to 100 (severe shock)
    spy_above_200sma: Optional[bool]
    vix_level: Optional[float]
    vix_change_pct: Optional[float]
    market_snapshot: Dict[str, Dict[str, float]] = field(default_factory=dict)
    sector_tilts: List[str] = field(default_factory=list)
    headlines: List[NewsHeadline] = field(default_factory=list)
    summary_note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _matches_phrase(text: str, phrase: str) -> bool:
    """Whole-word/phrase boundary match so 'warns' never matches 'war'."""
    return re.search(r"\b" + re.escape(phrase) + r"\b", text) is not None


def score_headline(title: str) -> Tuple[str, float, List[str]]:
    """Score a single news headline for geopolitical/macro risk impact."""
    low = title.lower()
    off_score = 0.0
    on_score = 0.0
    tags: List[str] = []

    for kw, (weight, tag) in RISK_OFF_KEYWORDS.items():
        if _matches_phrase(low, kw):
            off_score += weight
            if tag not in tags:
                tags.append(tag)

    for kw, weight in RISK_ON_KEYWORDS.items():
        if _matches_phrase(low, kw):
            on_score += weight

    net = off_score - on_score
    if net >= 1.2:
        return "RISK-OFF", round(net, 2), tags
    if net <= -1.0:
        return "RISK-ON", round(net, 2), tags
    return "NEUTRAL", round(net, 2), tags


def fetch_geopolitical_headlines(max_items: int = 8, timeout: int = 8) -> List[NewsHeadline]:
    """Fetch and score live pre-market geopolitical & macro headlines via public RSS."""
    collected: List[NewsHeadline] = []
    seen_titles: set[str] = set()

    for feed_name, url in RSS_FEEDS:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; swing-trader/0.1)"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                xml_bytes = resp.read()
            root = ET.fromstring(xml_bytes)
            for item in root.findall(".//item")[:8]:
                title_el = item.find("title")
                pub_el = item.find("pubDate")
                if title_el is None or not title_el.text:
                    continue
                title = title_el.text.strip()
                norm = title.lower()[:70]
                if norm in seen_titles:
                    continue
                seen_titles.add(norm)
                pub = pub_el.text.strip() if (pub_el is not None and pub_el.text) else ""
                sentiment, r_score, tags = score_headline(title)
                collected.append(
                    NewsHeadline(
                        title=title,
                        source=feed_name,
                        published=pub[:25],
                        sentiment=sentiment,
                        risk_score=r_score,
                        tags=tags,
                    )
                )
        except Exception:
            continue

    # Surface highest-impact geopolitical/macro headlines first
    collected.sort(key=lambda h: abs(h.risk_score), reverse=True)
    return collected[:max_items]


def fetch_cross_asset_snapshot() -> Tuple[Dict[str, Dict[str, float]], Optional[bool]]:
    """Fetch latest levels and 1-day % changes for VIX, SPY, QQQ, Oil, Gold, 10Y."""
    import yfinance as yf

    snapshot: Dict[str, Dict[str, float]] = {}
    spy_above_200: Optional[bool] = None

    try:
        raw = yf.download(
            list(MACRO_TICKERS.keys()),
            period="1y",
            auto_adjust=True,
            group_by="ticker",
            progress=False,
            threads=True,
        )
        if raw is None or raw.empty:
            return snapshot, spy_above_200

        top_cols = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()
        for sym in MACRO_TICKERS:
            if sym not in top_cols:
                continue
            closes = raw[sym]["Close"].dropna()
            if len(closes) < 2:
                continue
            last_px = float(closes.iloc[-1])
            prev_px = float(closes.iloc[-2])
            chg_pct = ((last_px / prev_px) - 1.0) * 100.0 if prev_px > 0 else 0.0
            snapshot[sym] = {
                "last": round(last_px, 2),
                "change_pct": round(chg_pct, 2),
            }
            if sym == "SPY" and len(closes) >= 200:
                sma200 = float(closes.rolling(200).mean().iloc[-1])
                spy_above_200 = last_px > sma200
    except Exception:
        pass

    return snapshot, spy_above_200


def build_macro_brief(
    snapshot: Optional[Dict[str, Dict[str, float]]] = None,
    spy_above_200: Optional[bool] = None,
    headlines: Optional[List[NewsHeadline]] = None,
) -> MacroBrief:
    """Combine cross-asset stress gauges and geopolitical news into a trading regime."""
    if snapshot is None:
        snapshot, spy_above_200 = fetch_cross_asset_snapshot()
    if headlines is None:
        headlines = fetch_geopolitical_headlines()

    risk_index = 20.0  # Baseline calm market
    tilts: List[str] = []

    vix_level = snapshot.get("^VIX", {}).get("last")
    vix_chg = snapshot.get("^VIX", {}).get("change_pct")
    es_chg = snapshot.get("ES=F", {}).get("change_pct", 0.0)
    nq_chg = snapshot.get("NQ=F", {}).get("change_pct", 0.0)
    oil_chg = snapshot.get("CL=F", {}).get("change_pct", 0.0)
    gold_chg = snapshot.get("GC=F", {}).get("change_pct", 0.0)
    tnx_chg = snapshot.get("^TNX", {}).get("change_pct", 0.0)

    if es_chg <= -1.2 or nq_chg <= -1.5:
        risk_index += 18.0
        tilts.append(f"US Pre-Market Futures weak (ES {es_chg:+.1f}%, NQ {nq_chg:+.1f}%) -> wait 15-30m after open before buying breakouts")
    elif es_chg <= -0.6 or nq_chg <= -0.8:
        risk_index += 8.0
        tilts.append(f"US Futures soft (ES {es_chg:+.1f}%, NQ {nq_chg:+.1f}%) -> avoid chasing gap-downs")
    elif es_chg >= 0.8 and nq_chg >= 1.0:
        risk_index -= 5.0
        tilts.append(f"US Futures bid (ES {es_chg:+.1f}%, NQ {nq_chg:+.1f}%) -> watch for opening-range breakout follow-through")

    if vix_level is not None:
        if vix_level >= 28.0:
            risk_index += 35.0
        elif vix_level >= 22.0:
            risk_index += 20.0
        elif vix_level >= 18.0:
            risk_index += 8.0
    if vix_chg is not None and vix_chg >= 10.0:
        risk_index += 15.0

    if spy_above_200 is False:
        risk_index += 22.0
        tilts.append("SPY below 200 SMA -> favor defense, cash, and mean-reversion over breakouts")

    if oil_chg >= 3.0:
        risk_index += 10.0
        tilts.append(f"Crude Oil surging ({oil_chg:+.1f}%) -> tailwind for Energy (XLE/CVX/XOM), headwind for airlines/consumers")
    if gold_chg >= 1.8:
        risk_index += 6.0
        tilts.append(f"Gold bid ({gold_chg:+.1f}%) -> safe-haven demand active")
    if tnx_chg >= 3.0:
        risk_index += 8.0
        tilts.append(f"10Y Yield jumping ({tnx_chg:+.1f}%) -> pressure on high-multiple AI/Tech")

    # Geopolitical headline stress
    risk_off_news = [h for h in headlines if h.sentiment == "RISK-OFF"]
    risk_on_news = [h for h in headlines if h.sentiment == "RISK-ON"]
    news_net = sum(h.risk_score for h in headlines)
    if news_net > 0:
        risk_index += min(news_net * 3.0, 25.0)
    elif news_net < 0:
        risk_index -= min(abs(news_net) * 2.0, 10.0)

    all_tags = {t for h in risk_off_news for t in h.tags}
    if "Chip / Export Curbs" in all_tags or "Trade / Tariffs" in all_tags:
        tilts.append("Trade/Tariff or Chip Curb headlines -> watch NVDA/TSM/AVGO/AMD for gap volatility")
    if "Geopolitical Conflict" in all_tags:
        tilts.append("Geopolitical conflict headlines -> Defense (LMT/RTX) & Energy (XLE/CVX) relative strength")

    risk_index = float(max(0.0, min(100.0, round(risk_index, 1))))

    if risk_index >= 65.0:
        regime = "RISK-OFF"
        sizing_mult = 0.40
        note = "High macro/geopolitical stress — cut new long sizes by 60%, avoid chasing breakouts, enforce tight stops."
    elif risk_index >= 42.0:
        regime = "CAUTIOUS"
        sizing_mult = 0.65
        note = "Elevated volatility or geopolitical headlines — trim new long position sizes by 35% and favor quality setups."
    else:
        regime = "RISK-ON"
        sizing_mult = 1.00
        note = "Constructive macro & calm volatility — standard position sizing active for Uptrend & Mean Reversion setups."

    if not tilts:
        tilts.append("No major cross-asset shock detected — follow technical leaders & learned strategy weights")

    return MacroBrief(
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        regime=regime,
        sizing_multiplier=sizing_mult,
        risk_index=risk_index,
        spy_above_200sma=spy_above_200,
        vix_level=vix_level,
        vix_change_pct=vix_chg,
        market_snapshot=snapshot,
        sector_tilts=tilts,
        headlines=headlines[:6],
        summary_note=note,
    )


def format_macro_markdown(brief: MacroBrief) -> str:
    """Render Pre-Market Geopolitical & Macro Regime Brief as Markdown."""
    badge = {"RISK-ON": "GREEN", "CAUTIOUS": "AMBER", "RISK-OFF": "RED"}.get(brief.regime, "INFO")
    lines = [
        f"## Pre-Market Geopolitical & Macro Regime: **{brief.regime}** ({badge} | Risk Index: {brief.risk_index:.0f}/100)",
        f"- **Position Sizing Adjustment:** `{brief.sizing_multiplier:.0%}` of base risk per trade — {brief.summary_note}",
    ]
    if brief.spy_above_200sma is not None:
        lines.append(
            f"- **Market Trend Filter:** SPY is **{'ABOVE' if brief.spy_above_200sma else 'BELOW'}** its 200-day SMA"
        )

    if brief.market_snapshot:
        snap_parts = []
        for sym, label in MACRO_TICKERS.items():
            if sym in brief.market_snapshot:
                d = brief.market_snapshot[sym]
                snap_parts.append(f"**{sym}**: {d['last']} ({d['change_pct']:+.1f}%)")
        if snap_parts:
            lines.append("- **Cross-Asset Pulse:** " + " | ".join(snap_parts))

    if brief.sector_tilts:
        lines.append("- **Key Regime Tilts:**")
        for t in brief.sector_tilts:
            lines.append(f"  - {t}")

    if brief.headlines:
        lines.append("\n### Top Pre-Market Geopolitical & Macro Headlines")
        for h in brief.headlines[:5]:
            tag_str = f" _[{', '.join(h.tags)}]_" if h.tags else ""
            lines.append(f"- **[{h.sentiment}]** {h.title}{tag_str}")
    lines.append("")
    return "\n".join(lines)
