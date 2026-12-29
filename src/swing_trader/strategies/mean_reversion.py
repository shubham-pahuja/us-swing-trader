"""Mean Reversion Strategy (RSI + Bollinger Bands + Oversold Bounce)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from swing_trader.indicators import atr, bollinger_bands, rsi, sma
from swing_trader.strategies.base import BaseStrategy


@dataclass
class MeanReversionStrategy(BaseStrategy):
    """Buy short-term oversold panics in stocks that remain in long-term uptrends.

    Entry logic (evaluated on bar close, filled next bar open):
      1. Structural uptrend filter: Close > SMA(200) (avoids catching falling knives)
      2. Oversold extreme:
         - RSI(2) <= 15 OR RSI(14) <= 35
         - AND Close <= Lower Bollinger Band(20, 2.0) (or BB %B <= 0.05)

    Exit / Risk logic:
      - Mean-reversion exit: Close >= SMA(20) (middle Bollinger Band) OR RSI(2) >= 75
      - Protective stop: Close - 2.5 * ATR(14)
      - Time stop: Max 10 trading days (if bounce fails to materialize, exit)
    """

    bb_period: int = 20
    bb_std: float = 2.0
    rsi_fast_period: int = 2
    rsi_fast_entry: float = 15.0
    rsi_fast_exit: float = 75.0
    rsi_slow_period: int = 14
    rsi_slow_entry: float = 35.0
    trend_sma_period: int = 200
    atr_period: int = 14
    stop_atr_mult: float = 2.5
    trailing_atr_mult: Optional[float] = None
    max_holding_days: Optional[int] = 10

    name: str = "Mean Reversion (RSI+BB)"
    slug: str = "mean_reversion"
    description: str = (
        "Buys oversold RSI + lower Bollinger Band extremes in stocks above their 200 SMA."
    )

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["sma_200"] = sma(out["Close"], self.trend_sma_period)
        out["atr"] = atr(out, self.atr_period)
        out["rsi_2"] = rsi(out["Close"], self.rsi_fast_period)
        out["rsi_14"] = rsi(out["Close"], self.rsi_slow_period)

        bb = bollinger_bands(out["Close"], self.bb_period, self.bb_std)
        out["bb_mid"] = bb["bb_mid"]
        out["bb_upper"] = bb["bb_upper"]
        out["bb_lower"] = bb["bb_lower"]
        out["bb_pct_b"] = bb["bb_pct_b"]

        uptrend = out["Close"] > out["sma_200"]
        oversold_rsi = (out["rsi_2"] <= self.rsi_fast_entry) | (
            out["rsi_14"] <= self.rsi_slow_entry
        )
        at_lower_band = (out["Close"] <= out["bb_lower"]) | (out["bb_pct_b"] <= 0.05)

        out["entry_signal"] = (uptrend & oversold_rsi & at_lower_band).fillna(False)
        out["exit_signal"] = (
            (out["Close"] >= out["bb_mid"]) | (out["rsi_2"] >= self.rsi_fast_exit)
        ).fillna(False)

        out["stop_price"] = out["Close"] - self.stop_atr_mult * out["atr"]
        out["target_price"] = out["bb_mid"]
        out["trailing_stop_level"] = np.nan

        # Rank deepest oversold dips highest
        out["signal_score"] = (100.0 - out["rsi_2"]).fillna(0.0)
        return out
