"""Top-down US Sector Rotation & Market Breadth Internals.

Zero extra free parameters — uses 11 liquid SPDR/Semis Sector ETFs plus the
already-downloaded equity universe to measure:
  1. Which US sectors are leading/lagging SPY (3M/1M Relative Strength)
  2. Internal market breadth (% of stocks > 50 SMA, % > 200 SMA, 52W Highs vs Lows)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from swing_trader.indicators import ema, relative_strength_vs_benchmark, sma

SECTOR_ETFS: Dict[str, str] = {
    "XLK": "Technology",
    "SMH": "Semiconductors",
    "XLF": "Financials",
    "XLE": "Energy",
    "XLV": "Healthcare",
    "XLI": "Industrials",
    "XLY": "Consumer Discret.",
    "XLP": "Consumer Staples",
    "XLC": "Comm. Services",
    "XLB": "Materials",
    "XLU": "Utilities",
}


@dataclass
class SectorRank:
    etf: str
    name: str
    close: float
    rs_vs_spy_pct: float
    ret_1m_pct: float
    trend: str  # "LEADING", "IMPROVING", "LAGGING"


@dataclass
class MarketBreadth:
    universe_size: int
    pct_above_50sma: float
    pct_above_200sma: float
    near_52w_high_count: int  # within 5% of 52W high
    near_52w_low_count: int  # within 10% of 52W low
    breadth_regime: str  # "HEALTHY", "NARROW / MIXED", "WEAK / WASHED OUT"
    sector_ranks: List[SectorRank]

    def to_dict(self) -> dict:
        return asdict(self)


def compute_market_breadth_and_sectors(
    history: Dict[str, pd.DataFrame],
) -> MarketBreadth:
    """Compute universe breadth internals and rank the 11 US sector ETFs."""
    spy_close = history["SPY"]["Close"] if "SPY" in history else None

    # 1. Rank Sector ETFs
    sector_ranks: List[SectorRank] = []
    for etf, label in SECTOR_ETFS.items():
        df = history.get(etf)
        if df is None or len(df) < 65:
            continue
        close = df["Close"]
        last_px = float(close.iloc[-1])
        rs = relative_strength_vs_benchmark(close, spy_close)
        ret_1m = float(((last_px / close.iloc[-22]) - 1.0) * 100.0) if len(close) >= 22 else 0.0
        ema50_val = float(ema(close, 50).iloc[-1])
        if rs >= 2.0 and last_px > ema50_val:
            trend = "LEADING"
        elif last_px > ema50_val or rs > -2.0:
            trend = "IMPROVING"
        else:
            trend = "LAGGING"
        sector_ranks.append(
            SectorRank(
                etf=etf,
                name=label,
                close=round(last_px, 2),
                rs_vs_spy_pct=round(rs, 1),
                ret_1m_pct=round(ret_1m, 1),
                trend=trend,
            )
        )
    sector_ranks.sort(key=lambda s: s.rs_vs_spy_pct, reverse=True)

    # 2. Compute internal breadth across non-index stocks
    skip_etfs = set(SECTOR_ETFS.keys()) | {"SPY", "QQQ", "IYW", "CIBR"}
    above_50 = 0
    above_200 = 0
    near_hi = 0
    near_lo = 0
    counted_50 = 0
    counted_200 = 0

    for sym, df in history.items():
        if sym in skip_etfs or df is None or len(df) < 60:
            continue
        c = df["Close"]
        last_px = float(c.iloc[-1])
        s50 = sma(c, 50).iloc[-1]
        if pd.notna(s50):
            counted_50 += 1
            if last_px > float(s50):
                above_50 += 1

        if len(c) >= 200:
            s200 = sma(c, 200).iloc[-1]
            if pd.notna(s200):
                counted_200 += 1
                if last_px > float(s200):
                    above_200 += 1

        hi_252 = float(df["High"].tail(252).max())
        lo_252 = float(df["Low"].tail(252).min())
        if hi_252 > 0 and last_px >= hi_252 * 0.95:
            near_hi += 1
        if lo_252 > 0 and last_px <= lo_252 * 1.10:
            near_lo += 1

    pct_50 = round((above_50 / counted_50 * 100.0) if counted_50 > 0 else 50.0, 1)
    pct_200 = round((above_200 / counted_200 * 100.0) if counted_200 > 0 else 50.0, 1)

    if pct_50 >= 60.0 and pct_200 >= 60.0:
        b_regime = "HEALTHY"
    elif pct_50 <= 35.0:
        b_regime = "WEAK / WASHED OUT"
    else:
        b_regime = "NARROW / MIXED"

    return MarketBreadth(
        universe_size=counted_50,
        pct_above_50sma=pct_50,
        pct_above_200sma=pct_200,
        near_52w_high_count=near_hi,
        near_52w_low_count=near_lo,
        breadth_regime=b_regime,
        sector_ranks=sector_ranks,
    )


def format_breadth_markdown(breadth: MarketBreadth) -> str:
    """Render concise Sector Rotation & Market Breadth summary for the daily brief."""
    lines = [
        f"## Market Breadth & Sector Rotation: **{breadth.breadth_regime}**",
        f"- **Internal Breadth ({breadth.universe_size} US Stocks):** "
        f"`{breadth.pct_above_50sma:.1f}%` above 50 SMA | "
        f"`{breadth.pct_above_200sma:.1f}%` above 200 SMA | "
        f"Near 52W High: **{breadth.near_52w_high_count}** vs Near 52W Low: **{breadth.near_52w_low_count}**",
    ]
    if breadth.sector_ranks:
        leaders = breadth.sector_ranks[:3]
        laggards = breadth.sector_ranks[-3:][::-1]
        lines.append(
            "- **Top Leading Sectors (RS vs SPY):** "
            + " | ".join(
                f"**{s.etf}** ({s.name}, RS {s.rs_vs_spy_pct:+.1f}%, 1M {s.ret_1m_pct:+.1f}%)"
                for s in leaders
            )
        )
        lines.append(
            "- **Lagging Sectors:** "
            + " | ".join(
                f"**{s.etf}** ({s.name}, RS {s.rs_vs_spy_pct:+.1f}%, 1M {s.ret_1m_pct:+.1f}%)"
                for s in laggards
            )
        )
    lines.append("")
    return "\n".join(lines)
