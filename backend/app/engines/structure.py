"""Market Structure Engine — swing HH/HL/LH/LL sequencing plus
Break-of-Structure (BOS) / Change-of-Character (CHoCH) detection.
"""
from __future__ import annotations

import pandas as pd

from app.types import Bias, EngineResult
from app.utils.indicators import swing_points


def analyze_structure(df: pd.DataFrame, lookback: int = 3) -> EngineResult:
    swings = swing_points(df, lookback)
    highs = df.loc[swings["swing_high"], "high"]
    lows = df.loc[swings["swing_low"], "low"]

    recent_highs = highs.tail(3).tolist()
    recent_lows = lows.tail(3).tolist()

    making_hh_hl = len(recent_highs) >= 2 and recent_highs[-1] > recent_highs[-2] and (
        len(recent_lows) >= 2 and recent_lows[-1] > recent_lows[-2]
    )
    making_lh_ll = len(recent_highs) >= 2 and recent_highs[-1] < recent_highs[-2] and (
        len(recent_lows) >= 2 and recent_lows[-1] < recent_lows[-2]
    )

    price = float(df["close"].iloc[-1])
    bos_up = len(recent_highs) >= 1 and price > recent_highs[-1]
    bos_down = len(recent_lows) >= 1 and price < recent_lows[-1]

    # CHoCH: last confirmed sequence was bearish (LH/LL) but price just broke
    # the most recent swing high (or the reverse) -- first sign of a flip.
    choch_bull = making_lh_ll and bos_up
    choch_bear = making_hh_hl and bos_down

    if choch_bull or (making_hh_hl and bos_up):
        bias, base_score = Bias.BULLISH, 85 if choch_bull else 70
    elif choch_bear or (making_lh_ll and bos_down):
        bias, base_score = Bias.BEARISH, 85 if choch_bear else 70
    elif making_hh_hl:
        bias, base_score = Bias.BULLISH, 60
    elif making_lh_ll:
        bias, base_score = Bias.BEARISH, 60
    else:
        bias, base_score = Bias.NEUTRAL, 35

    return EngineResult(
        name="structure",
        score=float(base_score),
        bias=bias,
        details={
            "recent_swing_highs": recent_highs,
            "recent_swing_lows": recent_lows,
            "making_hh_hl": making_hh_hl,
            "making_lh_ll": making_lh_ll,
            "bos_up": bos_up,
            "bos_down": bos_down,
            "choch_bull": choch_bull,
            "choch_bear": choch_bear,
        },
    )
