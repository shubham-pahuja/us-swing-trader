"""Strategy registry for the swing trading suite."""

from __future__ import annotations

from typing import Dict, List

from swing_trader.strategies.base import BaseStrategy
from swing_trader.strategies.breakout_momentum import BreakoutMomentumStrategy
from swing_trader.strategies.mean_reversion import MeanReversionStrategy
from swing_trader.strategies.trend_pullback import TrendPullbackStrategy

STRATEGY_REGISTRY: Dict[str, type[BaseStrategy]] = {
    "trend_pullback": TrendPullbackStrategy,
    "breakout_momentum": BreakoutMomentumStrategy,
    "mean_reversion": MeanReversionStrategy,
}


def get_strategy(slug: str) -> BaseStrategy:
    """Instantiate a strategy by its slug name."""
    key = slug.strip().lower()
    if key not in STRATEGY_REGISTRY:
        valid = ", ".join(STRATEGY_REGISTRY.keys())
        raise ValueError(f"Unknown strategy '{slug}'. Valid options: {valid}")
    return STRATEGY_REGISTRY[key]()


def get_all_strategies() -> List[BaseStrategy]:
    """Return fresh instances of all registered swing trading strategies."""
    return [cls() for cls in STRATEGY_REGISTRY.values()]


__all__ = [
    "BaseStrategy",
    "TrendPullbackStrategy",
    "BreakoutMomentumStrategy",
    "MeanReversionStrategy",
    "STRATEGY_REGISTRY",
    "get_strategy",
    "get_all_strategies",
]
