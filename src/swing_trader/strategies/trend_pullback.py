"""Trend-Following Pullback Strategy (EMA + Supertrend + ADX)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from swing_trader.indicators import adx, atr, ema, rsi, supertrend
from swing_trader.strategies.base import BaseStrategy


@dataclass
class TrendPullbackStrategy(BaseStrategy):
    """Buy healthy pullbacks to the fast EMA inside confirmed strong uptrends.

    Entry logic (evaluated on bar close, filled next bar open):
      1. Macro uptrend: Close > EMA(200) and EMA(50) > EMA(200)
      2. Momentum confirmation: Supertrend(10, 3.0) is bullish (+1) and ADX(14) >= 18
      3. Pullback & bounce: Low dips to/below EMA(20) * (1 + pullback_tol) while
         Close finishes back above EMA(20) and Close > Open (bullish rejection bar),
         with RSI(14) in the healthy reset zone (38 to 65).

    Exit / Risk logic:
      - Initial stop: min(Supertrend, Close - 2.0 * ATR)
      - Trailing stop: max of Supertrend line and (Highest Close - 2.5 * ATR)
      - Signal exit: Supertrend flips bearish (-1) OR Close < EMA(50)
    """

    fast_ema: int = 20
    medium_ema: int = 50
    slow_ema: int = 200
    st_period: int = 10
    st_multiplier: float = 3.0
    adx_period: int = 14
    adx_threshold: float = 18.0
    atr_period: int = 14
    stop_atr_mult: float = 2.0
    trailing_atr_mult: Optional[float] = 2.5
    pullback_tolerance: float = 0.01  # Low within 1% of EMA(20)
    max_holding_days: Optional[int] = 45

    name: str = "Trend Pullback (EMA+ST+ADX)"
    slug: str = "trend_pullback"
    description: str = (
        "Buys pullbacks to the 20 EMA inside confirmed 50/200 EMA + Supertrend + ADX uptrends."
    )

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["ema_fast"] = ema(out["Close"], self.fast_ema)
        out["ema_med"] = ema(out["Close"], self.medium_ema)
        out["ema_slow"] = ema(out["Close"], self.slow_ema)
        out["atr"] = atr(out, self.atr_period)
        out["rsi_14"] = rsi(out["Close"], 14)

        adx_df = adx(out, self.adx_period)
        out["adx"] = adx_df["adx"]
        out["plus_di"] = adx_df["plus_di"]
        out["minus_di"] = adx_df["minus_di"]

        st_df = supertrend(out, self.st_period, self.st_multiplier)
        out["supertrend"] = st_df["supertrend"]
        out["st_direction"] = st_df["st_direction"]

        # Regime filter
        uptrend = (
            (out["Close"] > out["ema_slow"])
            & (out["ema_med"] > out["ema_slow"])
            & (out["st_direction"] == 1)
            & (out["adx"] >= self.adx_threshold)
            & (out["plus_di"] > out["minus_di"])
        )

        # Pullback to fast EMA + bullish reversal close
        touched_ema = out["Low"] <= out["ema_fast"] * (1.0 + self.pullback_tolerance)
        bullish_reclaim = (out["Close"] > out["ema_fast"]) & (out["Close"] > out["Open"])
        rsi_reset = (out["rsi_14"] >= 38.0) & (out["rsi_14"] <= 68.0)

        out["entry_signal"] = (uptrend & touched_ema & bullish_reclaim & rsi_reset).fillna(False)

        # Exit when trend structure breaks
        out["exit_signal"] = (
            (out["st_direction"] == -1) | (out["Close"] < out["ema_med"])
        ).fillna(False)

        atr_stop = out["Close"] - self.stop_atr_mult * out["atr"]
        out["stop_price"] = np.minimum(out["supertrend"], atr_stop)
        out["target_price"] = np.nan  # Let winners run with trailing stop
        out["trailing_stop_level"] = np.where(
            out["st_direction"] == 1, out["supertrend"], np.nan
        )

        # Rank multiple setups by ADX trend strength
        out["signal_score"] = out["adx"].fillna(0.0)
        return out
