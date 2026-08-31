"""Central tunables: ensemble weights, thresholds, risk parameters.
Keeping these in one place makes the "why did it decide that" question
answerable, and makes future re-weighting (e.g. from backtest results) a
one-file change.
"""
from __future__ import annotations

# Weighted ensemble of the deterministic quant engines. Must sum to 1.0.
QUANT_ENGINE_WEIGHTS = {
    "trend": 0.25,
    "structure": 0.20,
    "volume": 0.15,
    "momentum": 0.15,
    "smart_money": 0.15,
    "regime": 0.10,
}

# How much the ML confirmation layer can move the final blended confidence.
ML_AGREEMENT_WEIGHT = 0.35  # blended_confidence = (1-w)*quant + w*ml, only when ML agrees with the quant bias
ML_DISAGREEMENT_PENALTY = 15  # points subtracted from quant confidence when ML disagrees

SENTIMENT_MAX_ADJUSTMENT = 5  # max +/- points sentiment can move final confidence

# Hard filters
LOW_VOLUME_REL_THRESHOLD = 0.6
LOW_VOLUME_PENALTY = 15
RANGING_TREND_PENALTY_MULT = 0.75  # confidence multiplier when regime is RANGING
COUNTER_REGIME_PENALTY_MULT = 0.6  # confidence multiplier when a strong regime opposes the signal
NEAR_STRUCTURE_PROXIMITY_PCT = 0.3  # % distance to a swing level counted as "too close"
NEAR_STRUCTURE_PENALTY = 10

# Signal tiers
NO_TRADE_CONFIDENCE = 70
A_PLUS_CONFIDENCE = 85
A_PLUS_MIN_RR = 2.0

# Risk engine
ATR_SL_MULTIPLIER = 1.5
RISK_REWARD_TARGETS = (1.0, 2.0, 3.0)  # multiples of R for T1/T2/T3
BREAKEVEN_AT_R = 1.0
TRAIL_START_AT_R = 1.5
DEFAULT_RISK_PER_TRADE_PCT = 1.0  # % of account equity risked per trade
