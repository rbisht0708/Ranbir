"""AI Confidence / Ensemble Engine.

Combines the deterministic quant engines into one directional score, blends
in the ML confirmation layer, then applies hard filters (regime mismatch,
thin volume, price sitting on top of a structure level) that can veto or
discount an otherwise strong score. This is the "reject bad trades, don't
always emit a signal" layer the strategy calls for.
"""
from __future__ import annotations

import pandas as pd

from app import config
from app.data.sentiment import SentimentProvider
from app.engines.ml_engine import MLEngine
from app.engines.momentum import analyze_momentum
from app.engines.regime import detect_regime
from app.engines.smart_money import analyze_smart_money
from app.engines.structure import analyze_structure
from app.engines.trend import analyze_trend
from app.engines.volume import analyze_volume
from app.types import Bias, EngineResult, Regime

_sentiment_provider = SentimentProvider()
_ml_engine = MLEngine()


def _regime_to_engine_result(regime_info: dict) -> EngineResult:
    regime = regime_info["regime"]
    if regime == Regime.TRENDING_UP:
        bias, score = Bias.BULLISH, min(100.0, regime_info["adx"] / 40 * 100)
    elif regime == Regime.TRENDING_DOWN:
        bias, score = Bias.BEARISH, min(100.0, regime_info["adx"] / 40 * 100)
    elif regime == Regime.BREAKOUT:
        bias = Bias.BULLISH if regime_info["ema_slope_pct"] >= 0 else Bias.BEARISH
        score = 75.0
    else:  # RANGING or HIGH_VOLATILITY carry no directional edge
        bias, score = Bias.NEUTRAL, 30.0
    return EngineResult(name="regime", score=round(score, 1), bias=bias, details=regime_info)


def _directional(result: EngineResult) -> float:
    if result.bias == Bias.BULLISH:
        return result.score
    if result.bias == Bias.BEARISH:
        return -result.score
    return 0.0


def run_ensemble(df: pd.DataFrame, symbol: str) -> dict:
    engine_results = {
        "trend": analyze_trend(df),
        "structure": analyze_structure(df),
        "volume": analyze_volume(df),
        "momentum": analyze_momentum(df),
        "smart_money": analyze_smart_money(df),
    }
    regime_info = detect_regime(df)
    engine_results["regime"] = _regime_to_engine_result(regime_info)

    net = sum(config.QUANT_ENGINE_WEIGHTS[name] * _directional(r) for name, r in engine_results.items())
    quant_bias = Bias.BULLISH if net > 2 else Bias.BEARISH if net < -2 else Bias.NEUTRAL
    quant_confidence = min(100.0, abs(net))

    # --- ML confirmation layer ---
    ml_result = _ml_engine.predict(df)
    if ml_result.bias == quant_bias and quant_bias != Bias.NEUTRAL:
        blended_confidence = (1 - config.ML_AGREEMENT_WEIGHT) * quant_confidence + config.ML_AGREEMENT_WEIGHT * ml_result.score
    elif ml_result.details.get("trained") is False:
        blended_confidence = quant_confidence  # no model yet: fall back to pure quant
    else:
        blended_confidence = max(0.0, quant_confidence - config.ML_DISAGREEMENT_PENALTY)
    final_bias = quant_bias

    # --- Hard filters (can only reduce confidence, never invent a bias) ---
    filters_applied = []
    confidence = blended_confidence

    regime = regime_info["regime"]
    if regime == Regime.RANGING and final_bias != Bias.NEUTRAL:
        confidence *= config.RANGING_TREND_PENALTY_MULT
        filters_applied.append("ranging_market_discount")
    counter_regime = (regime == Regime.TRENDING_UP and final_bias == Bias.BEARISH) or (
        regime == Regime.TRENDING_DOWN and final_bias == Bias.BULLISH
    )
    if counter_regime:
        confidence *= config.COUNTER_REGIME_PENALTY_MULT
        filters_applied.append("counter_regime_penalty")

    volume_result = engine_results["volume"]
    if volume_result.details["relative_volume"] < config.LOW_VOLUME_REL_THRESHOLD:
        confidence -= config.LOW_VOLUME_PENALTY
        filters_applied.append("low_volume_penalty")

    structure = engine_results["structure"].details
    price = float(df["close"].iloc[-1])
    nearest_high = max(structure["recent_swing_highs"], default=None)
    nearest_low = min(structure["recent_swing_lows"], default=None)
    if final_bias == Bias.BULLISH and nearest_high:
        dist_pct = (nearest_high - price) / price * 100
        if 0 <= dist_pct <= config.NEAR_STRUCTURE_PROXIMITY_PCT:
            confidence -= config.NEAR_STRUCTURE_PENALTY
            filters_applied.append("near_resistance_penalty")
    if final_bias == Bias.BEARISH and nearest_low:
        dist_pct = (price - nearest_low) / price * 100
        if 0 <= dist_pct <= config.NEAR_STRUCTURE_PROXIMITY_PCT:
            confidence -= config.NEAR_STRUCTURE_PENALTY
            filters_applied.append("near_support_penalty")

    # --- Sentiment nudge (small, capped) ---
    base_symbol = symbol.replace("USDT", "").replace("USD", "")
    sentiment_score = _sentiment_provider.latest_sentiment(base_symbol)
    sentiment_adjustment = 0.0
    if final_bias == Bias.BULLISH:
        sentiment_adjustment = sentiment_score * config.SENTIMENT_MAX_ADJUSTMENT
    elif final_bias == Bias.BEARISH:
        sentiment_adjustment = -sentiment_score * config.SENTIMENT_MAX_ADJUSTMENT
    confidence += sentiment_adjustment

    confidence = round(max(0.0, min(100.0, confidence)), 1)

    return {
        "symbol": symbol,
        "bias": final_bias,
        "confidence": confidence,
        "quant_confidence": round(quant_confidence, 1),
        "net_directional_score": round(net, 2),
        "engines": engine_results,
        "ml": ml_result,
        "regime": regime_info,
        "filters_applied": filters_applied,
        "sentiment_score": sentiment_score,
        "sentiment_adjustment": round(sentiment_adjustment, 2),
    }
