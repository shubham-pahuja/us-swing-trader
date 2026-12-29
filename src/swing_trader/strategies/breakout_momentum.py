"""Breakout & Momentum Strategy (Donchian Channel + Volume Surge + 52W High)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from swing_trader.indicators import (
    atr,
    donchian_channel,
    ema,
    pct_from_rolling_high,
    relative_volume,
)
from swing_trader.strategies.base import BaseStrategy


@dataclass
class BreakoutMomentumStrategy(BaseStrategy):
    """Capture institutional breakouts near 52-week highs backed by volume expansion.

    Entry logic (evaluated on bar close, filled next bar open):
      1. Leadership filter: Close within 15% of 52-week high AND EMA(50) > EMA(200)
      2. Breakout trigger: Close breaks above the prior 20-day Donchian high
      3. Volume confirmation: Relative Volume >= 1.35x 20-day average volume

    Exit / Risk logic:
      - Initial stop: Close - 2.0 * ATR(14)
      - Trailing stop: max of 10-day Donchian low and (Highest Close - 2.5 * ATR)
      - Signal exit: Close breaks below the 10-day Donchian low
    """

    entry_donchian: int = 20
    exit_donchian: int = 10
    vol_period: int = 20
    min_rel_vol: float = 1.35
    max_pct_below_52w_high: float = -0.15  # Within 15% of 52-week high
    atr_period: int = 14
    stop_atr_mult: float = 2.0
    trailing_atr_mult: Optional[float] = 2.5
    max_holding_days: Optional[int] = 60

    name: str = "Breakout Momentum (Donchian+Vol+52W)"
    slug: str = "breakout_momentum"
    description: str = (
        "Buys 20-day Donchian breakouts near 52-week highs with relative volume surges."
    )

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["ema_50"] = ema(out["Close"], 50)
        out["ema_200"] = ema(out["Close"], 200)
        out["atr"] = atr(out, self.atr_period)

        dc_entry = donchian_channel(out, self.entry_donchian)
        dc_exit = donchian_channel(out, self.exit_donchian)
        out["dc_upper"] = dc_entry["dc_upper"]
        out["dc_lower"] = dc_entry["dc_lower"]
        out["dc_exit_lower"] = dc_exit["dc_lower"]

        out["rel_vol"] = relative_volume(out, self.vol_period)
        out["pct_from_52w_high"] = pct_from_rolling_high(out["High"], period=252)

        near_highs = out["pct_from_52w_high"] >= self.max_pct_below_52w_high
        trend_ok = (out["Close"] > out["ema_200"]) & (out["ema_50"] > out["ema_200"])
        breakout = out["Close"] > out["dc_upper"]
        vol_surge = out["rel_vol"] >= self.min_rel_vol

        out["entry_signal"] = (near_highs & trend_ok & breakout & vol_surge).fillna(False)
        out["exit_signal"] = (out["Close"] < out["dc_exit_lower"]).fillna(False)

        out["stop_price"] = out["Close"] - self.stop_atr_mult * out["atr"]
        out["target_price"] = np.nan
        out["trailing_stop_level"] = out["dc_exit_lower"]

        # Rank setups by relative volume surge * proximity to 52W high
        proximity = (1.0 + out["pct_from_52w_high"]).clip(lower=0.0)
        out["signal_score"] = (out["rel_vol"] * proximity).fillna(0.0)
        return out
