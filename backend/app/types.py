"""Shared value types passed between engines."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Bias(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"


class Regime(str, Enum):
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING = "RANGING"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"
    BREAKOUT = "BREAKOUT"


@dataclass
class EngineResult:
    """One analysis engine's opinion. score is 0-100 confidence in `bias`."""

    name: str
    score: float  # 0-100
    bias: Bias
    details: dict = field(default_factory=dict)


class SignalTier(str, Enum):
    A_PLUS = "A+"
    B = "B"
    NO_TRADE = "NO_TRADE"


class Action(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    WAIT = "WAIT"
    NO_TRADE = "NO_TRADE"
