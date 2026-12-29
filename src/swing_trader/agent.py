"""Autonomous US Equities Swing Trading Screening & Recommendation Agent.

Scans a diversified US equity universe (plus any INDmoney portfolio holdings),
evaluates all three strategies (Trend Pullback, Breakout Momentum, Mean Reversion),
classifies every stock into Uptrend, Mixed, or Downtrend, scores setups, and
outputs the Top 5-10 actionable picks per category with entry/trigger levels,
ATR/Supertrend stops, position sizing, Markdown brief, JSON/CSV, and charts.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swing_trader.indicators import (
    relative_strength_vs_benchmark,
    sma,
    vcp_contraction_ratio,
    weekly_trend_state,
)
from swing_trader.breadth import (
    SECTOR_ETFS,
    MarketBreadth,
    compute_market_breadth_and_sectors,
    format_breadth_markdown,
)
from swing_trader.learner import (
    DEFAULT_STATE_DIR,
    LearnedWeights,
    format_learning_markdown,
    load_weights,
    log_daily_picks,
)
from swing_trader.macro_news import (
    MacroBrief,
    build_macro_brief,
    format_macro_markdown,
)
from swing_trader.scanner import fetch_live_history
from swing_trader.strategies import (
    BreakoutMomentumStrategy,
    MeanReversionStrategy,
    TrendPullbackStrategy,
)

# Curated ~130 liquid high-ADR US equities across all 11 S&P sectors + Sector ETFs.
# Avoids flaky 500+ ticker scraping while covering every major institutional theme.
DEFAULT_AGENT_UNIVERSE: List[str] = [
    # Mega-Cap Tech, Comm & Internet
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NFLX", "TSLA", "RDDT", "UBER",
    "SPOT", "ABNB", "SHOP", "BKNG", "TMUS", "DIS",
    # Semiconductors & AI Hardware
    "NVDA", "AVGO", "AMD", "TSM", "MU", "QCOM", "ASML", "KLAC", "LRCX", "MRVL",
    "ARM", "AMAT", "TXN", "ADI", "NXPI", "MPWR", "ON",
    # AI Infra, Networking, Optics & Power
    "ANET", "VRT", "COHR", "LITE", "STRL", "NBIS", "SMCI", "ETN", "GEV", "CEG",
    "VST", "PWR", "DELL", "HPE", "ORCL",
    # Software & Cybersecurity
    "PLTR", "CRWD", "PANW", "NOW", "CRM", "SNOW", "DDOG", "NET", "APP",
    "FTNT", "ZS", "ADBE", "INTU", "SNPS", "CDNS", "WDAY", "MDB",
    # Financials & Fintech
    "JPM", "GS", "MS", "BAC", "WFC", "V", "MA", "AXP", "BLK", "SCHW",
    "SPGI", "ICE", "KKR", "APO", "COIN", "HOOD", "SOFI", "IBKR",
    # Healthcare, MedTech & Biotech
    "LLY", "UNH", "ISRG", "NVO", "ABBV", "TMO", "DHR", "SYK", "BSX",
    "VRTX", "REGN", "AMGN", "GILD", "MRK", "JNJ",
    # Industrials, Defense, Aerospace & Space
    "GE", "RTX", "LMT", "NOC", "GD", "HWM", "AXON", "CAT", "DE", "URI",
    "HON", "UNP", "FDX", "ASTS", "RKLB",
    # Energy & Materials
    "XOM", "CVX", "COP", "EOG", "SLB", "MPC", "VLO", "FCX", "NEM", "LIN", "SHW",
    # Consumer & Retail
    "COST", "WMT", "HD", "LOW", "TJX", "MCD", "CMG", "NKE", "SBUX", "PG", "KO",
    # Broad & All 11 Sector ETFs
    "SPY", "QQQ", "IWM", "SMH", "IYW", "CIBR",
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLC", "XLB", "XLU",
]


@dataclass
class StockCandidate:
    symbol: str
    category: str  # "Uptrend", "Mixed", "Downtrend"
    held: bool
    last_date: str
    close: float
    score: float
    best_strategy: str
    signal_status: str
    rsi_14: float
    rsi_2: float
    adx_14: float
    vs_ema20_pct: float
    vs_52w_high_pct: float
    rel_vol: float
    atr_14: float
    trigger_level: float
    stop_or_invalidation: float
    risk_pct: float
    suggested_shares: int
    rationale: str
    rs_vs_spy_pct: float = 0.0
    vcp_ratio: float = 1.0
    weekly_trend: str = "NEUTRAL"
    sma200_rising: bool = False
    days_to_earnings: Optional[int] = None
    target_2r: float = 0.0
    premarket_gap_pct: Optional[float] = None


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return float(max(lo, min(hi, val)))


def _single_earnings_days(symbol: str) -> Optional[int]:
    """Return calendar days until next earnings date for one symbol, or None."""
    try:
        import yfinance as yf

        cal = yf.Ticker(symbol).calendar
        if not cal:
            return None
        edates = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if not edates:
            return None
        if not isinstance(edates, (list, tuple)):
            edates = [edates]
        today = date.today()
        future_days: List[int] = []
        for d in edates:
            dt = d.date() if isinstance(d, datetime) else d
            if isinstance(dt, date):
                diff = (dt - today).days
                if diff >= 0:
                    future_days.append(diff)
        return min(future_days) if future_days else None
    except Exception:
        return None


def fetch_upcoming_earnings_days(symbols: List[str], max_workers: int = 8) -> Dict[str, Optional[int]]:
    """Concurrently check upcoming earnings dates for shortlisted symbols."""
    unique = sorted(set(s.upper().strip() for s in symbols))
    if not unique:
        return {}
    out: Dict[str, Optional[int]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for sym, days in zip(unique, pool.map(_single_earnings_days, unique)):
            out[sym] = days
    return out


def apply_earnings_guard(
    buckets: Dict[str, List[StockCandidate]],
    earnings_map: Dict[str, Optional[int]],
    blackout_days: int = 7,
) -> Dict[str, List[StockCandidate]]:
    """Flag & penalize Uptrend/Mixed long setups with earnings within blackout_days."""
    for cat, items in buckets.items():
        for c in items:
            days = earnings_map.get(c.symbol)
            c.days_to_earnings = days
            if days is not None and 0 <= days <= blackout_days and cat in ("Uptrend", "Mixed"):
                c.score = round(_clamp(c.score - 15.0), 1)
                c.signal_status = f"EARNINGS {days}d! ({c.signal_status})"
                c.rationale = f"[EARNINGS IN {days}d - GAP RISK] " + c.rationale
        items.sort(key=lambda x: x.score, reverse=True)
    return buckets


def _single_premarket_gap(symbol: str) -> Optional[float]:
    """Return live pre-market percentage gap computed strictly from price vs prior close."""
    try:
        import yfinance as yf

        info = yf.Ticker(symbol).info or {}
        pm_px = info.get("preMarketPrice")
        ref_px = (
            info.get("regularMarketPrice")
            or info.get("regularMarketPreviousClose")
            or info.get("previousClose")
        )
        if pm_px and ref_px and float(ref_px) > 0:
            gap = ((float(pm_px) / float(ref_px)) - 1.0) * 100.0
            if np.isfinite(gap) and abs(gap) <= 60.0:
                return round(gap, 2)
        return None
    except Exception:
        return None


def fetch_premarket_gaps(symbols: List[str], max_workers: int = 8) -> Dict[str, Optional[float]]:
    """Concurrently fetch live pre-market % gaps for the final shortlisted picks."""
    unique = sorted(set(s.upper().strip() for s in symbols))
    if not unique:
        return {}
    out: Dict[str, Optional[float]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for sym, gap in zip(unique, pool.map(_single_premarket_gap, unique)):
            out[sym] = gap
    return out


def apply_premarket_gap_guard(
    picks: Dict[str, List[StockCandidate]],
    gap_map: Dict[str, Optional[float]],
    chase_threshold_pct: float = 4.0,
) -> Dict[str, List[StockCandidate]]:
    """Annotate Top-N picks with large pre-market gaps so you never chase blow-off opens."""
    for cat in ("Uptrend", "Mixed"):
        for c in picks.get(cat, []):
            gap = gap_map.get(c.symbol)
            c.premarket_gap_pct = gap
            if gap is None:
                continue
            if gap >= chase_threshold_pct:
                c.signal_status = f"GAP {gap:+.1f}% NO CHASE"
                c.rationale = f"[PRE-MKT GAP {gap:+.1f}% - DO NOT CHASE] " + c.rationale
            elif gap <= -chase_threshold_pct:
                c.signal_status = f"GAP {gap:+.1f}% ALERT"
                c.rationale = f"[PRE-MKT GAP {gap:+.1f}% - CHECK NEWS] " + c.rationale
    return picks


def evaluate_universe(
    history: Dict[str, pd.DataFrame],
    held_symbols: Optional[Set[str]] = None,
    account_capital: float = 20_000.0,
    risk_per_trade_pct: float = 0.015,
    weights: Optional[LearnedWeights] = None,
) -> Dict[str, List[StockCandidate]]:
    """Score and classify all stocks into Uptrend, Mixed, and Downtrend."""
    held_set = {s.upper() for s in (held_symbols or set())}
    learned = weights or LearnedWeights()
    fw = learned.feature_weights
    sm = learned.strategy_multipliers
    ta = learned.ticker_adjustments

    tp_strat = TrendPullbackStrategy()
    bo_strat = BreakoutMomentumStrategy()
    mr_strat = MeanReversionStrategy()
    spy_close = history["SPY"]["Close"] if "SPY" in history else None

    buckets: Dict[str, List[StockCandidate]] = {
        "Uptrend": [],
        "Mixed": [],
        "Downtrend": [],
    }

    for sym, df in sorted(history.items()):
        if df is None or len(df) < 60:
            continue

        tp = tp_strat.generate_signals(df)
        bo = bo_strat.generate_signals(df)
        mr = mr_strat.generate_signals(df)

        last_dt = df.index[-1].strftime("%Y-%m-%d")
        close = float(df["Close"].iloc[-1])
        atr_val = float(tp["atr"].iloc[-1]) if pd.notna(tp["atr"].iloc[-1]) else close * 0.03
        ema20 = float(tp["ema_fast"].iloc[-1]) if pd.notna(tp["ema_fast"].iloc[-1]) else close
        ema50 = float(tp["ema_med"].iloc[-1]) if pd.notna(tp["ema_med"].iloc[-1]) else close
        ema200 = float(tp["ema_slow"].iloc[-1]) if pd.notna(tp["ema_slow"].iloc[-1]) else np.nan
        sma200_s = sma(df["Close"], 200)
        sma200_rising = bool(
            len(sma200_s.dropna()) >= 21
            and float(sma200_s.iloc[-1]) > float(sma200_s.iloc[-21])
        )
        vcp_s = vcp_contraction_ratio(df, short_atr=10, long_atr=50)
        vcp_val = float(vcp_s.iloc[-1]) if pd.notna(vcp_s.iloc[-1]) else 1.0
        wk_trend = weekly_trend_state(df)
        rs_vs_spy = relative_strength_vs_benchmark(df["Close"], spy_close)

        st_dir = int(tp["st_direction"].iloc[-1])
        st_line = float(tp["supertrend"].iloc[-1]) if pd.notna(tp["supertrend"].iloc[-1]) else close * 0.92
        adx_val = float(tp["adx"].iloc[-1]) if pd.notna(tp["adx"].iloc[-1]) else 15.0
        plus_di = float(tp["plus_di"].iloc[-1]) if pd.notna(tp["plus_di"].iloc[-1]) else 20.0
        minus_di = float(tp["minus_di"].iloc[-1]) if pd.notna(tp["minus_di"].iloc[-1]) else 20.0
        rsi14 = float(tp["rsi_14"].iloc[-1]) if pd.notna(tp["rsi_14"].iloc[-1]) else 50.0
        rsi2 = float(mr["rsi_2"].iloc[-1]) if pd.notna(mr["rsi_2"].iloc[-1]) else 50.0
        bb_mid = float(mr["bb_mid"].iloc[-1]) if pd.notna(mr["bb_mid"].iloc[-1]) else ema20
        bb_low = float(mr["bb_lower"].iloc[-1]) if pd.notna(mr["bb_lower"].iloc[-1]) else close * 0.95
        dc20_hi = float(bo["dc_upper"].iloc[-1]) if pd.notna(bo["dc_upper"].iloc[-1]) else close * 1.03
        dc10_lo = float(bo["dc_exit_lower"].iloc[-1]) if pd.notna(bo["dc_exit_lower"].iloc[-1]) else close * 0.94
        pct_52w = (
            float(bo["pct_from_52w_high"].iloc[-1]) * 100.0
            if pd.notna(bo["pct_from_52w_high"].iloc[-1])
            else -15.0
        )
        rel_vol = float(bo["rel_vol"].iloc[-1]) if pd.notna(bo["rel_vol"].iloc[-1]) else 1.0
        vs_ema20 = ((close / ema20) - 1.0) * 100.0 if ema20 > 0 else 0.0

        # Active & recent (3-bar) strategy triggers
        tp_now = bool(tp["entry_signal"].iloc[-1])
        tp_rec = bool(tp["entry_signal"].tail(3).any())
        bo_now = bool(bo["entry_signal"].iloc[-1])
        bo_rec = bool(bo["entry_signal"].tail(3).any())
        mr_now = bool(mr["entry_signal"].iloc[-1])
        mr_rec = bool(mr["entry_signal"].tail(3).any())

        # Classify into the 3 categories
        if st_dir == 1 and close >= ema50 and (pd.isna(ema200) or close > ema200):
            category = "Uptrend"
        elif st_dir == -1 and close < ema50:
            category = "Downtrend"
        else:
            category = "Mixed"

        # Category-specific scoring & trade blueprint
        if category == "Uptrend":
            score = 35.0
            if bo_now:
                score += 24.0
                best_strat = "Breakout Momentum"
                sig_status = "LIVE BREAKOUT"
            elif tp_now:
                score += 23.0
                best_strat = "Trend Pullback"
                sig_status = "LIVE PULLBACK"
            elif bo_rec:
                score += 16.0
                best_strat = "Breakout Momentum"
                sig_status = "Recent Breakout (3d)"
            elif tp_rec:
                score += 15.0
                best_strat = "Trend Pullback"
                sig_status = "Recent Pullback (3d)"
            else:
                best_strat = (
                    "Breakout Momentum" if pct_52w >= -8.0 else "Trend Pullback"
                )
                sig_status = "Strong Trend / Ready"

            # Learned feature weights + classic book filters (RS, Stage 2, VCP, Weekly MTF)
            score += min(adx_val, 35.0) * float(fw.get("adx_scale", 0.45))
            if plus_di > minus_di:
                score += 5.0
            score += max(0.0, 15.0 + pct_52w) * float(fw.get("proximity_52w_scale", 0.60))
            score += min(max(rel_vol - 1.0, 0.0), 1.5) * float(fw.get("rel_vol_scale", 6.0))
            if 48.0 <= rsi14 <= 68.0:
                score += 6.0
            elif rsi14 > 76.0:
                score -= float(fw.get("overbought_penalty", 10.0))

            # Book upgrade 1: Relative Strength vs SPY & Stage 2 rising 200 SMA
            if rs_vs_spy > 0:
                score += min(rs_vs_spy * 0.25, 8.0)
            elif rs_vs_spy < -8.0:
                score -= 4.0
            if sma200_rising:
                score += 4.0
            # Book upgrade 2: VCP volatility contraction tightness
            if vcp_val < 0.85:
                score += min((0.85 - vcp_val) * 28.0, 7.0)
            # Book upgrade 3: Weekly multi-timeframe confirmation
            if wk_trend == "BULL":
                score += 5.0
            elif wk_trend == "BEAR":
                score -= 6.0

            stop_px = max(close - 2.0 * atr_val, min(st_line, close * 0.97))
            if stop_px >= close:
                stop_px = close - 2.0 * atr_val
            trigger_px = dc20_hi if best_strat == "Breakout Momentum" and close < dc20_hi else close
            risk_pct = max((close - stop_px) / close * 100.0, 0.5)
            shares = int((account_capital * risk_per_trade_pct) // max(close - stop_px, 0.01))
            rationale = (
                f"Wk:{wk_trend}, RS {rs_vs_spy:+.1f}% vs SPY, VCP {vcp_val:.2f}, "
                f"{'Stage2 ' if sma200_rising else ''}ADX {adx_val:.0f}, {pct_52w:+.1f}% vs 52W."
            )

        elif category == "Mixed":
            score = 32.0
            above_200 = pd.notna(ema200) and close > ema200
            if mr_now:
                score += 28.0
                best_strat = "Mean Reversion"
                sig_status = "LIVE MEAN REV"
            elif tp_now:
                score += 22.0
                best_strat = "Trend Pullback"
                sig_status = "LIVE PULLBACK"
            elif mr_rec:
                score += 18.0
                best_strat = "Mean Reversion"
                sig_status = "Recent MeanRev (3d)"
            elif tp_rec:
                score += 15.0
                best_strat = "Trend Pullback"
                sig_status = "Recent Pullback (3d)"
            else:
                best_strat = "Mean Reversion" if rsi2 < 35.0 or rsi14 < 45.0 else "Breakout Watch"
                sig_status = "Oversold Dip Watch" if best_strat == "Mean Reversion" else "Coiling Near Trigger"

            if above_200:
                score += float(fw.get("above_200_bonus", 12.0))
            if rsi2 <= 25.0:
                score += (25.0 - rsi2) * 0.6
            if close <= bb_low * 1.02:
                score += 10.0
            if abs(vs_ema20) <= 3.5:
                score += 5.0
            if vcp_val < 0.85:
                score += min((0.85 - vcp_val) * 24.0, 6.0)
            if wk_trend == "BULL":
                score += 4.0

            trigger_px = bb_low if best_strat == "Mean Reversion" and close > bb_low else dc20_hi
            anchor_px = min(close, trigger_px) if best_strat == "Mean Reversion" else close
            stop_px = anchor_px - 2.5 * atr_val
            risk_pct = max((anchor_px - stop_px) / anchor_px * 100.0, 0.5)
            shares = int((account_capital * risk_per_trade_pct) // max(anchor_px - stop_px, 0.01))
            rationale = (
                f"Wk:{wk_trend}, VCP {vcp_val:.2f}, RS {rs_vs_spy:+.1f}%; "
                f"RSI(2) {rsi2:.0f}, target 20 SMA (${bb_mid:.2f}) / DC20 (${dc20_hi:.2f})."
            )

        else:  # Downtrend
            score = 32.0
            below_dc10 = close < dc10_lo
            if below_dc10:
                score += 17.0
                sig_status = "BREAKDOWN (<DC10)"
            elif rsi14 <= 32.0:
                score += 15.0
                sig_status = "DEEP OVERSOLD"
            else:
                sig_status = "BEARISH TREND"

            best_strat = (
                "Avoid / Short Breakdown" if rsi14 > 34.0 else "Deep Oversold Bounce Watch"
            )
            score += min(adx_val, 40.0) * 0.50
            if minus_di > plus_di:
                score += 7.0
            score += min(abs(min(pct_52w, 0.0)), 45.0) * 0.30
            score += min(max(rel_vol - 1.0, 0.0), 1.5) * float(fw.get("rel_vol_scale", 6.0))
            if wk_trend == "BEAR":
                score += 5.0
            if rs_vs_spy < -10.0:
                score += min(abs(rs_vs_spy) * 0.15, 5.0)
            if sym in held_set:
                score += 8.0

            invalidation = min(st_line, ema50) if min(st_line, ema50) > close else close + 2.0 * atr_val
            trigger_px = dc10_lo
            risk_pct = max((invalidation - close) / close * 100.0, 0.5)
            shares = 0
            rationale = (
                f"Wk:{wk_trend}, RS {rs_vs_spy:+.1f}%; ADX {adx_val:.0f}, "
                f"RSI {rsi14:.0f}, {pct_52w:.1f}% off 52W; reclaim >${invalidation:.2f}."
            )

        # Apply learned strategy multiplier and per-ticker cooldown adjustment
        strat_mult = float(sm.get(best_strat, 1.0))
        ticker_adj = float(ta.get(sym, 0.0)) if category != "Downtrend" else 0.0
        final_score = _clamp(score * strat_mult + ticker_adj)

        # Partial scale-out target T1 (+2R: sell 50%, move stop to breakeven)
        stop_out = stop_px if category != "Downtrend" else invalidation
        if category != "Downtrend":
            unit_risk = max(trigger_px - stop_px, atr_val)
            target_2r = trigger_px + 2.0 * unit_risk
        else:
            target_2r = 0.0

        buckets[category].append(
            StockCandidate(
                symbol=sym,
                category=category,
                held=sym in held_set,
                last_date=last_dt,
                close=round(close, 2),
                score=round(final_score, 1),
                best_strategy=best_strat,
                signal_status=sig_status,
                rsi_14=round(rsi14, 1),
                rsi_2=round(rsi2, 1),
                adx_14=round(adx_val, 1),
                vs_ema20_pct=round(vs_ema20, 1),
                vs_52w_high_pct=round(pct_52w, 1),
                rel_vol=round(rel_vol, 2),
                atr_14=round(atr_val, 2),
                trigger_level=round(trigger_px, 2),
                stop_or_invalidation=round(stop_out, 2),
                risk_pct=round(risk_pct, 1),
                suggested_shares=max(0, shares),
                rationale=rationale,
                rs_vs_spy_pct=round(rs_vs_spy, 1),
                vcp_ratio=round(vcp_val, 2),
                weekly_trend=wk_trend,
                sma200_rising=sma200_rising,
                target_2r=round(target_2r, 2),
            )
        )

    for cat in buckets:
        buckets[cat].sort(key=lambda c: c.score, reverse=True)
    return buckets


def _build_return_corr(
    history: Dict[str, pd.DataFrame],
    symbols: List[str],
    lookback_bars: int = 120,
) -> pd.DataFrame:
    """Compute trailing daily return correlation matrix for a candidate list."""
    cols: Dict[str, pd.Series] = {}
    for sym in symbols:
        df = history.get(sym)
        if df is not None and len(df) >= 30:
            cols[sym] = df["Close"].tail(lookback_bars).pct_change()
    if len(cols) < 2:
        return pd.DataFrame()
    return pd.DataFrame(cols).corr()


def select_top_picks(
    buckets: Dict[str, List[StockCandidate]],
    top_n: int = 8,
    history: Optional[Dict[str, pd.DataFrame]] = None,
    corr_threshold: float = 0.80,
    max_per_cluster: int = 2,
) -> Dict[str, List[StockCandidate]]:
    """Select top N stocks per category with correlation-cluster capping on long buckets.

    For Uptrend and Mixed, caps highly correlated clusters (pairwise 120d corr >= 0.80)
    at `max_per_cluster` picks so duplicate trades (e.g., XLE/CVX/XOM or MU/DRAM/SNDK)
    don't crowd out independent setups.
    """
    result: Dict[str, List[StockCandidate]] = {}
    for cat, items in buckets.items():
        if history is None or cat == "Downtrend" or len(items) <= max_per_cluster:
            result[cat] = items[:top_n]
            continue

        pool = items[: max(top_n * 3, 24)]
        corr = _build_return_corr(history, [c.symbol for c in pool])
        if corr.empty:
            result[cat] = items[:top_n]
            continue

        selected: List[StockCandidate] = []
        skipped: List[StockCandidate] = []
        for cand in pool:
            if len(selected) >= top_n:
                break
            high_corr_peers = 0
            if cand.symbol in corr.columns:
                for chosen in selected:
                    if chosen.symbol in corr.columns:
                        val = corr.loc[cand.symbol, chosen.symbol]
                        if pd.notna(val) and float(val) >= corr_threshold:
                            high_corr_peers += 1
            if high_corr_peers >= max_per_cluster:
                skipped.append(cand)
                continue
            selected.append(cand)

        # Backfill only if universe is very small and couldn't reach top_n
        if len(selected) < top_n:
            selected.extend(skipped[: top_n - len(selected)])
        result[cat] = selected

    return result


def load_held_symbols(
    holdings_csv: Optional[Path] = None,
    holdings_json: Optional[Path] = None,
) -> Set[str]:
    """Load held ticker symbols from local CSV and/or privacy-safe ticker JSON."""
    held: Set[str] = set()
    if holdings_csv and holdings_csv.exists():
        try:
            h_df = pd.read_csv(holdings_csv)
            if "symbol" in h_df.columns:
                held.update(str(s).upper().strip() for s in h_df["symbol"].dropna())
        except Exception:
            pass
    if holdings_json and holdings_json.exists():
        try:
            raw = json.loads(holdings_json.read_text(encoding="utf-8"))
            tickers = raw.get("tickers", []) if isinstance(raw, dict) else raw
            held.update(str(s).upper().strip() for s in tickers if s)
        except Exception:
            pass
    return held


def _held_stock_advice(c: StockCandidate) -> tuple[str, str]:
    """Return (action_label, concrete_suggestion) for one held portfolio stock."""
    earn_warn = (
        f" [EARNINGS IN {c.days_to_earnings}d - AVOID ADDING]"
        if c.days_to_earnings is not None and 0 <= c.days_to_earnings <= 7
        else ""
    )

    if c.category == "Downtrend":
        action = "TRIM / EXIT ON BOUNCE"
        note = (
            f"Bearish ({c.weekly_trend}, RS {c.rs_vs_spy_pct:+.1f}%); avoid averaging down — "
            f"trim on bounces unless it reclaims >${c.stop_or_invalidation:.2f}.{earn_warn}"
        )
        return action, note

    if c.category == "Uptrend":
        if c.rsi_14 >= 68.0 or c.vs_ema20_pct >= 10.0:
            action = "TAKE PARTIAL / TIGHTEN STOP"
            note = (
                f"Extended (RSI {c.rsi_14:.0f}, {c.vs_ema20_pct:+.1f}% vs EMA20); "
                f"consider booking 25-30% gain & raising stop to ${c.stop_or_invalidation:.2f}.{earn_warn}"
            )
            return action, note
        if (
            any(k in c.signal_status for k in ("LIVE", "Recent"))
            and "EARNINGS" not in c.signal_status
            and not earn_warn
        ):
            action = "ADD / BUY TRIGGER"
            note = (
                f"Active {c.best_strategy}; add only >${c.trigger_level:.2f}, "
                f"stop ${c.stop_or_invalidation:.2f}, T1 ${c.target_2r:.2f}."
            )
            return action, note
        action = "HOLD / TRAIL STOP"
        note = (
            f"Healthy uptrend (RS {c.rs_vs_spy_pct:+.1f}%, Wk:{c.weekly_trend}); "
            f"hold & trail stop at ${c.stop_or_invalidation:.2f}.{earn_warn}"
        )
        return action, note

    # Mixed / Consolidation
    if c.weekly_trend == "BULL" and c.rsi_2 <= 20.0 and not earn_warn:
        action = "DIP WATCH (MEAN REV)"
        note = (
            f"Weekly BULL short-term dip (RSI2 {c.rsi_2:.0f}); watch bounce near "
            f"${c.trigger_level:.2f} (stop ${c.stop_or_invalidation:.2f})."
        )
        return action, note

    action = "HOLD / DO NOT ADD"
    note = (
        f"Choppy/Mixed (Wk:{c.weekly_trend}, RS {c.rs_vs_spy_pct:+.1f}%); wait for breakout "
        f">${c.trigger_level:.2f} or protect below ${c.stop_or_invalidation:.2f}.{earn_warn}"
    )
    return action, note


def format_held_advisory_markdown(
    held_candidates: List[StockCandidate],
    history: Optional[Dict[str, pd.DataFrame]] = None,
) -> str:
    """Build actionable daily suggestions for every stock in the user's INDmoney portfolio."""
    priority = {
        "TRIM / EXIT ON BOUNCE": 0,
        "TAKE PARTIAL / TIGHTEN STOP": 1,
        "ADD / BUY TRIGGER": 2,
        "DIP WATCH (MEAN REV)": 3,
        "HOLD / DO NOT ADD": 4,
        "HOLD / TRAIL STOP": 5,
    }
    enriched = [(c, *_held_stock_advice(c)) for c in held_candidates]
    enriched.sort(key=lambda item: (priority.get(item[1], 9), -item[0].score))

    trim_syms = [c.symbol for c, act, _ in enriched if act == "TRIM / EXIT ON BOUNCE"]
    partial_syms = [c.symbol for c, act, _ in enriched if act == "TAKE PARTIAL / TIGHTEN STOP"]
    add_syms = [c.symbol for c, act, _ in enriched if act in ("ADD / BUY TRIGGER", "DIP WATCH (MEAN REV)")]
    hold_syms = [c.symbol for c, act, _ in enriched if act == "HOLD / TRAIL STOP"]

    lines = [
        f"## Your Current Portfolio — Daily Action Suggestions ({len(enriched)} Held Stocks)",
        f"- **Trim / Risk Alerts ({len(trim_syms)}):** {', '.join(f'`{s}`' for s in trim_syms) or 'None'}",
        f"- **Tighten Stop / Partial Profit ({len(partial_syms)}):** {', '.join(f'`{s}`' for s in partial_syms) or 'None'}",
        f"- **Add / Dip-Watch Setups ({len(add_syms)}):** {', '.join(f'`{s}`' for s in add_syms) or 'None'}",
        f"- **Healthy Holds ({len(hold_syms)}):** {', '.join(f'`{s}`' for s in hold_syms) or 'None'}",
    ]

    # Flag high-correlation duplicate pairs (>= 0.80) so user can consolidate overlapping risk
    if history:
        corr = _build_return_corr(history, [c.symbol for c in held_candidates], lookback_bars=120)
        if not corr.empty:
            rs_map = {c.symbol: c.rs_vs_spy_pct for c in held_candidates}
            overlap_notes: List[str] = []
            syms = list(corr.columns)
            for i in range(len(syms)):
                for j in range(i + 1, len(syms)):
                    val = corr.iloc[i, j]
                    if pd.notna(val) and float(val) >= 0.80:
                        a, b = syms[i], syms[j]
                        better = a if rs_map.get(a, -999) >= rs_map.get(b, -999) else b
                        overlap_notes.append(f"`{a}`↔`{b}` ({val:.2f} corr — stronger RS: **{better}**)")
            if overlap_notes:
                lines.append(
                    "- **Duplicate Risk Overlap (Consolidate Candidates):** "
                    + " | ".join(overlap_notes[:5])
                )

    lines.append("")
    lines.append("| Symbol | Action | Regime (Wk) | Close | RS vs SPY | Stop / Reclaim | Suggestion |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | :--- |")
    for c, act, note in enriched:
        lines.append(
            f"| **{c.symbol}** | **{act}** | {c.category} ({c.weekly_trend}) | ${c.close:.2f} | "
            f"{c.rs_vs_spy_pct:+.1f}% | ${c.stop_or_invalidation:.2f} | {note} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_markdown_brief(
    picks: Dict[str, List[StockCandidate]],
    total_scanned: int,
    output_path: Path,
    weights: Optional[LearnedWeights] = None,
    macro_brief: Optional[MacroBrief] = None,
    held_candidates: Optional[List[StockCandidate]] = None,
    breadth: Optional[MarketBreadth] = None,
    history: Optional[Dict[str, pd.DataFrame]] = None,
) -> Path:
    """Write a structured Markdown daily briefing report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# US Equities Swing Trading Agent — Pre-Market Top Picks Brief",
        f"*Generated: {ts} | Universe Scanned: {total_scanned} US Equities*",
        "",
    ]

    if macro_brief is not None:
        lines.append(format_macro_markdown(macro_brief))

    if breadth is not None:
        lines.append(format_breadth_markdown(breadth))

    meta = {
        "Uptrend": ("1. Uptrend — Top Breakout & Pullback Leaders", "Stop-Loss"),
        "Mixed": ("2. Mixed / Consolidation — Top Mean Reversion & Coiling Setups", "Stop-Loss"),
        "Downtrend": ("3. Downtrend — Risk Alerts, Avoid Longs & Breakdowns", "Reclaim / Inval."),
    }

    for cat in ("Uptrend", "Mixed", "Downtrend"):
        heading, stop_col = meta[cat]
        items = picks.get(cat, [])
        lines.append(f"## {heading} (Top {len(items)})")
        if not items:
            lines.append("_No stocks currently in this category._\n")
            continue
        if cat != "Downtrend":
            lines.append(
                f"| Rank | Symbol | Score | Close | Best Strategy | Signal | Trigger | "
                f"{stop_col} | T1 (+2R) | Qty | Risk % | Notes |"
            )
            lines.append("| ---: | :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |")
            for idx, c in enumerate(items, 1):
                sym_lbl = f"**{c.symbol}** `[HELD]`" if c.held else f"**{c.symbol}**"
                t1_str = f"${c.target_2r:.2f}" if c.target_2r > 0 else "-"
                lines.append(
                    f"| {idx} | {sym_lbl} | {c.score:.1f} | ${c.close:.2f} | {c.best_strategy} | "
                    f"{c.signal_status} | ${c.trigger_level:.2f} | ${c.stop_or_invalidation:.2f} | "
                    f"{t1_str} | {c.suggested_shares} | {c.risk_pct:.1f}% | {c.rationale} |"
                )
        else:
            lines.append(
                f"| Rank | Symbol | Score | Close | Best Strategy | Signal | RSI(14) | ADX | "
                f"vs 52W Hi | Breakdown | {stop_col} | Notes |"
            )
            lines.append("| ---: | :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |")
            for idx, c in enumerate(items, 1):
                sym_lbl = f"**{c.symbol}** `[HELD]`" if c.held else f"**{c.symbol}**"
                lines.append(
                    f"| {idx} | {sym_lbl} | {c.score:.1f} | ${c.close:.2f} | {c.best_strategy} | "
                    f"{c.signal_status} | {c.rsi_14:.1f} | {c.adx_14:.1f} | {c.vs_52w_high_pct:+.1f}% | "
                    f"${c.trigger_level:.2f} | ${c.stop_or_invalidation:.2f} | {c.rationale} |"
                )
        lines.append("")
        if cat == "Uptrend":
            lines.append(
                "_Execution Rule: Enter above Trigger; sell 50% at **T1 (+2R)** and raise stop to breakeven; trail remaining 50% with Supertrend / 10-day Donchian._\n"
            )

    if held_candidates:
        lines.append(format_held_advisory_markdown(held_candidates, history=history))

    if weights is not None:
        lines.append(format_learning_markdown(weights))

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def plot_top_picks_chart(
    picks: Dict[str, List[StockCandidate]],
    output_path: Path,
) -> Path:
    """Plot a 3-panel visual scorecard of Top Picks across Uptrend, Mixed, and Downtrend."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.2), dpi=140)
    styles = [
        ("Uptrend", "#10B981", "Uptrend — Top Long Setups"),
        ("Mixed", "#F59E0B", "Mixed — Mean Rev / Coiling"),
        ("Downtrend", "#EF4444", "Downtrend — Risk / Breakdowns"),
    ]

    for ax, (cat, color, title) in zip(axes, styles):
        items = picks.get(cat, [])[::-1]
        if not items:
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.text(0.5, 0.5, "No candidates", ha="center", va="center")
            continue

        labels = [f"{c.symbol}{'*' if c.held else ''}" for c in items]
        scores = [c.score for c in items]
        bars = ax.barh(labels, scores, color=color, alpha=0.86)
        ax.set_xlim(0, 118)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlabel("Agent Score (0-100)")
        ax.grid(True, axis="x", linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for bar, c in zip(bars, items):
            ax.text(
                c.score + 1.5,
                bar.get_y() + bar.get_height() / 2,
                f"{c.score:.0f} | {c.signal_status[:14]}",
                va="center",
                fontsize=7.8,
            )

    fig.suptitle(
        "Swing Trading Agent — Top Picks by Market Regime (* = Held in INDmoney)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Swing Trading Screening Agent — Top 5-10 stocks for Uptrend, Mixed, and Downtrend."
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=8,
        help="Number of top stocks per category (recommended 5-10, default: 8)",
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Optional custom ticker list (defaults to 75+ liquid US equities + INDmoney holdings)",
    )
    parser.add_argument(
        "--holdings-csv",
        type=Path,
        default=Path("reports/indmoney_us_holdings.csv"),
        help="INDmoney holdings CSV to merge into universe and tag with [HELD]",
    )
    parser.add_argument(
        "--holdings-json",
        type=Path,
        default=Path("config/holdings_tickers.json"),
        help="Privacy-safe ticker-only holdings JSON (default: config/holdings_tickers.json)",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=18_500.0,
        help="Account capital ($) for suggested share sizing (default: 18500)",
    )
    parser.add_argument(
        "--risk-pct",
        type=float,
        default=1.5,
        help="Risk per trade (%%) for suggested share sizing (default: 1.5)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
        help="Directory to write agent_daily_brief.md, JSON/CSV, and chart",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=DEFAULT_STATE_DIR,
        help="Directory holding adaptive learning state (weights.json, predictions_log.jsonl)",
    )
    parser.add_argument(
        "--no-log-picks",
        action="store_true",
        help="Skip appending today's picks to predictions_log.jsonl",
    )
    parser.add_argument(
        "--no-macro",
        action="store_true",
        help="Skip pre-market geopolitical news and cross-asset macro check",
    )
    parser.add_argument(
        "--no-earnings-guard",
        action="store_true",
        help="Skip checking upcoming earnings dates on shortlisted picks",
    )
    args = parser.parse_args(argv)

    held_symbols = load_held_symbols(args.holdings_csv, args.holdings_json)

    universe = list(args.tickers) if args.tickers else list(DEFAULT_AGENT_UNIVERSE)
    universe = sorted(
        set([t.upper().strip() for t in universe] + list(held_symbols) + list(SECTOR_ETFS.keys()) + ["SPY"])
    )

    macro_brief: Optional[MacroBrief] = None
    effective_risk_pct = args.risk_pct / 100.0
    if not args.no_macro:
        print("Analyzing pre-market geopolitical news & cross-asset macro regime...")
        macro_brief = build_macro_brief()
        effective_risk_pct *= macro_brief.sizing_multiplier
        print(
            f"Macro Regime: {macro_brief.regime} (Risk Index {macro_brief.risk_index:.0f}/100 | "
            f"Sizing Multiplier: {macro_brief.sizing_multiplier:.0%} -> "
            f"Effective Risk/Trade: {effective_risk_pct * 100:.2f}%)"
        )

    weights = load_weights(args.state_dir)
    print(
        f"Swing Agent scanning {len(universe)} US equities ({len(held_symbols)} held in INDmoney) "
        f"[learned picks evaluated: {weights.total_evaluated}]..."
    )
    history = fetch_live_history(universe, lookback_days=420)
    print(f"Loaded live OHLCV for {len(history)}/{len(universe)} stocks.\n")

    breadth = compute_market_breadth_and_sectors(history)
    print(
        f"Market Breadth: {breadth.breadth_regime} "
        f"({breadth.pct_above_50sma:.1f}% > 50 SMA, {breadth.pct_above_200sma:.1f}% > 200 SMA)"
    )

    buckets = evaluate_universe(
        history,
        held_symbols=held_symbols,
        account_capital=args.capital,
        risk_per_trade_pct=effective_risk_pct,
        weights=weights,
    )

    if not args.no_earnings_guard:
        shortlist = [
            c.symbol
            for cat in ("Uptrend", "Mixed")
            for c in buckets[cat][: max(args.top_n + 8, 16)]
        ] + list(held_symbols)
        if shortlist:
            print(f"Checking upcoming earnings dates for {len(set(shortlist))} shortlisted/held tickers...")
            earnings_map = fetch_upcoming_earnings_days(shortlist)
            buckets = apply_earnings_guard(buckets, earnings_map, blackout_days=7)

    picks = select_top_picks(
        buckets,
        top_n=args.top_n,
        history=history,
        corr_threshold=0.80,
        max_per_cluster=2,
    )

    if not args.no_macro:
        top_long_syms = [c.symbol for cat in ("Uptrend", "Mixed") for c in picks[cat]]
        if top_long_syms:
            print(f"Checking live pre-market gaps for {len(set(top_long_syms))} Top-N long picks...")
            gap_map = fetch_premarket_gaps(top_long_syms)
            picks = apply_premarket_gap_guard(picks, gap_map, chase_threshold_pct=4.0)

    held_candidates = [
        c for items in buckets.values() for c in items if c.held
    ]

    for cat in ("Uptrend", "Mixed", "Downtrend"):
        items = picks[cat]
        print(f"=== {cat.upper()} — Top {len(items)} (of {len(buckets[cat])} in category) ===")
        if not items:
            print("  (none)\n")
            continue
        df_cat = pd.DataFrame([asdict(c) for c in items])
        df_cat["Symbol"] = df_cat.apply(
            lambda r: f"{r['symbol']}*" if r["held"] else r["symbol"], axis=1
        )
        cols = [
            "Symbol",
            "score",
            "close",
            "best_strategy",
            "signal_status",
            "trigger_level",
            "stop_or_invalidation",
            "target_2r",
            "suggested_shares",
            "risk_pct",
        ]
        print(df_cat[cols].to_string(index=False))
        print()

    if not args.no_log_picks:
        logged = log_daily_picks(picks, state_dir=args.state_dir)
        print(f"Logged {logged} new pick(s) to {args.state_dir / 'predictions_log.jsonl'}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    brief_path = write_markdown_brief(
        picks,
        len(history),
        args.output_dir / "agent_daily_brief.md",
        weights=weights,
        macro_brief=macro_brief,
        held_candidates=held_candidates,
        breadth=breadth,
        history=history,
    )
    chart_path = plot_top_picks_chart(picks, args.output_dir / "agent_top_picks.png")

    all_rows = [asdict(c) for cat in ("Uptrend", "Mixed", "Downtrend") for c in picks[cat]]
    pd.DataFrame(all_rows).to_csv(args.output_dir / "agent_picks.csv", index=False)
    payload: dict = {
        cat: [asdict(c) for c in items] for cat, items in picks.items()
    }
    payload["breadth"] = breadth.to_dict()
    if macro_brief is not None:
        payload["macro_brief"] = macro_brief.to_dict()
    (args.output_dir / "agent_picks.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    print(f"Saved agent outputs to: {args.output_dir.resolve()}")
    print(f"  - Markdown brief: {brief_path.name}")
    print(f"  - Scorecard chart:{chart_path.name}")
    print("  - Structured data: agent_picks.csv, agent_picks.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
