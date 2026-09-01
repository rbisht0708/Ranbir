"""Decision Engine — the final BUY / SELL / WAIT / NO_TRADE call with a
signal tier (A+ / B / NO_TRADE), combining ensemble confidence with the risk
engine's realised risk:reward. This is deliberately the last, thin layer:
all the judgment happens upstream in ensemble.py and risk.py.
"""
from __future__ import annotations

import pandas as pd

from app import config
from app.engines.ensemble import run_ensemble
from app.engines.risk import compute_trade_plan
from app.types import Action, Bias, SignalTier


def decide(df: pd.DataFrame, symbol: str, account_equity: float = 100_000.0) -> dict:
    ensemble = run_ensemble(df, symbol)
    bias = ensemble["bias"]
    confidence = ensemble["confidence"]

    structure_details = ensemble["engines"]["structure"].details
    trade_plan = compute_trade_plan(df, bias, structure_details, account_equity)

    if bias == Bias.NEUTRAL or confidence < config.NO_TRADE_CONFIDENCE:
        tier, action = SignalTier.NO_TRADE, Action.NO_TRADE
    else:
        rr = trade_plan["risk_reward_t1"] or 0
        directional_agreement = sum(
            1
            for name in ("trend", "structure", "volume")
            if ensemble["engines"][name].bias == bias
        )
        if confidence >= config.A_PLUS_CONFIDENCE and rr >= config.A_PLUS_MIN_RR and directional_agreement == 3:
            tier = SignalTier.A_PLUS
            action = Action.BUY if bias == Bias.BULLISH else Action.SELL
        elif confidence >= config.NO_TRADE_CONFIDENCE:
            tier = SignalTier.B
            action = (Action.BUY if bias == Bias.BULLISH else Action.SELL) if rr >= 1.0 else Action.WAIT
        else:
            tier, action = SignalTier.NO_TRADE, Action.NO_TRADE

    return {
        "symbol": symbol,
        "action": action,
        "tier": tier,
        "bias": bias,
        "confidence": confidence,
        "regime": ensemble["regime"]["regime"],
        "trade_plan": trade_plan,
        "engine_breakdown": {
            name: {"score": r.score, "bias": r.bias, "details": r.details}
            for name, r in ensemble["engines"].items()
        },
        "ml_confirmation": {
            "trained": ensemble["ml"].details.get("trained", False),
            "bias": ensemble["ml"].bias,
            "score": ensemble["ml"].score,
            "details": ensemble["ml"].details,
        },
        "filters_applied": ensemble["filters_applied"],
        "sentiment_score": ensemble["sentiment_score"],
    }
