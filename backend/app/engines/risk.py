"""Risk Engine — ATR + structure based stop loss, multi-target take profit,
position sizing, and the trade-management state machine (breakeven / trail /
exit) described in the strategy doc.
"""
from __future__ import annotations

import pandas as pd

from app import config
from app.types import Bias
from app.utils.indicators import atr


def compute_trade_plan(df: pd.DataFrame, bias: Bias, structure_details: dict, account_equity: float = 100_000.0) -> dict:
    price = float(df["close"].iloc[-1])
    atr_val = float(atr(df, 14).iloc[-1])

    if bias == Bias.BULLISH:
        atr_sl = price - config.ATR_SL_MULTIPLIER * atr_val
        swing_lows = structure_details.get("recent_swing_lows", [])
        structure_sl = min(swing_lows) if swing_lows else atr_sl
        # Wider of the two: gives the trade room past the last swing so a
        # normal wick doesn't stop it out prematurely (per the doc's example).
        stop_loss = min(atr_sl, structure_sl)
        r = price - stop_loss
        targets = [round(price + mult * r, 4) for mult in config.RISK_REWARD_TARGETS]
    elif bias == Bias.BEARISH:
        atr_sl = price + config.ATR_SL_MULTIPLIER * atr_val
        swing_highs = structure_details.get("recent_swing_highs", [])
        structure_sl = max(swing_highs) if swing_highs else atr_sl
        stop_loss = max(atr_sl, structure_sl)
        r = stop_loss - price
        targets = [round(price - mult * r, 4) for mult in config.RISK_REWARD_TARGETS]
    else:
        return {
            "entry": price, "stop_loss": None, "targets": [], "risk_per_unit": None,
            "risk_reward_t1": None, "position_size": 0.0, "risk_amount": 0.0,
        }

    r = max(r, 1e-9)
    risk_amount = account_equity * (config.DEFAULT_RISK_PER_TRADE_PCT / 100)
    position_size = round(risk_amount / r, 6)
    risk_reward_t1 = round(abs(targets[0] - price) / r, 2)

    return {
        "entry": round(price, 4),
        "stop_loss": round(stop_loss, 4),
        "targets": targets,
        "risk_per_unit": round(r, 4),
        "risk_reward_t1": risk_reward_t1,
        "position_size": position_size,
        "risk_amount": round(risk_amount, 2),
    }


def manage_open_trade(entry: float, stop_loss: float, current_price: float, bias: Bias, atr_val: float) -> dict:
    """Continuous trade-management decision: HOLD / breakeven / trail / EXIT,
    called on each new bar for a position that is already open.
    """
    r = abs(entry - stop_loss)
    if r <= 0:
        return {"action": "HOLD", "new_stop_loss": stop_loss, "reason": "invalid_risk_unit"}

    profit_r = (current_price - entry) / r if bias == Bias.BULLISH else (entry - current_price) / r

    if profit_r < 0:
        return {"action": "HOLD", "new_stop_loss": stop_loss, "reason": "trade_in_drawdown_within_risk"}

    new_stop = stop_loss
    reason = "hold_below_breakeven_threshold"

    if profit_r >= config.TRAIL_START_AT_R:
        trail_distance = config.ATR_SL_MULTIPLIER * atr_val
        candidate = current_price - trail_distance if bias == Bias.BULLISH else current_price + trail_distance
        if bias == Bias.BULLISH:
            new_stop = max(stop_loss, candidate)
        else:
            new_stop = min(stop_loss, candidate)
        reason = "trailing_stop_atr"
    elif profit_r >= config.BREAKEVEN_AT_R:
        new_stop = max(stop_loss, entry) if bias == Bias.BULLISH else min(stop_loss, entry)
        reason = "moved_to_breakeven"

    action = "PARTIAL_BOOK" if profit_r >= config.RISK_REWARD_TARGETS[0] else "HOLD"

    return {"action": action, "new_stop_loss": round(new_stop, 4), "profit_r": round(profit_r, 2), "reason": reason}
