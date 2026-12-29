"""Base interface for swing trading strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import pandas as pd


class BaseStrategy(ABC):
    """Abstract base class for swing trading strategies.

    Subclasses must implement `generate_signals(df)` which returns a DataFrame
    containing the original OHLCV columns plus:
      - `atr`: Average True Range
      - `entry_signal`: bool
      - `exit_signal`: bool
      - `stop_price`: float (initial protective stop level for entry bars)
      - `target_price`: float or NaN (optional fixed take-profit target)
      - `trailing_stop_level`: float or NaN (optional indicator-based trailing stop)
      - `signal_score`: float (ranking score when multiple tickers trigger on the same day)
    """

    name: str = "BaseStrategy"
    slug: str = "base"
    description: str = ""
    trailing_atr_mult: Optional[float] = None
    max_holding_days: Optional[int] = None

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute indicators and entry/exit signals on OHLCV DataFrame."""
        raise NotImplementedError
