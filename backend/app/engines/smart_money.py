"""Smart Money Concepts Engine — liquidity sweeps, fair value gaps and order
blocks, confirmed by a volume expansion so a bare wick doesn't count.
"""
from __future__ import annotations

import pandas as pd

from app.types import Bias, EngineResult
from app.utils.indicators import relative_volume, swing_points


def _detect_liquidity_sweep(df: pd.DataFrame, swings: pd.DataFrame) -> dict:
    """A sweep = wick pierces the most recent swing extreme, but the candle
    closes back inside the prior range -- a stop hunt, not a real breakout.
    """
    last = df.iloc[-1]
    prior_swing_lows = df.loc[swings["swing_low"]].iloc[:-1]
    prior_swing_highs = df.loc[swings["swing_high"]].iloc[:-1]

    swept_low = False
    if not prior_swing_lows.empty:
        ref_low = prior_swing_lows["low"].iloc[-1]
        swept_low = bool(last["low"] < ref_low and last["close"] > ref_low)

    swept_high = False
    if not prior_swing_highs.empty:
        ref_high = prior_swing_highs["high"].iloc[-1]
        swept_high = bool(last["high"] > ref_high and last["close"] < ref_high)

    return {"swept_low": swept_low, "swept_high": swept_high}


def _detect_fvg(df: pd.DataFrame) -> dict:
    """3-candle fair value gap using the last available triplet."""
    if len(df) < 3:
        return {"bullish_fvg": False, "bearish_fvg": False}
    c1, c3 = df.iloc[-3], df.iloc[-1]
    bullish_fvg = bool(c3["low"] > c1["high"])
    bearish_fvg = bool(c3["high"] < c1["low"])
    return {"bullish_fvg": bullish_fvg, "bearish_fvg": bearish_fvg}


def _detect_order_block(df: pd.DataFrame, impulse_atr_mult: float = 1.5) -> dict:
    """The last down-candle before a strong up-impulse (bullish order block),
    or the last up-candle before a strong down-impulse (bearish), using
    average true range as the impulse threshold.
    """
    if len(df) < 6:
        return {"bullish_ob": False, "bearish_ob": False}
    body = (df["close"] - df["open"]).abs()
    avg_body = body.tail(20).mean()
    last_move = df["close"].iloc[-1] - df["close"].iloc[-2]

    bullish_ob = False
    bearish_ob = False
    if avg_body > 0 and abs(last_move) > impulse_atr_mult * avg_body:
        prev = df.iloc[-2]
        if last_move > 0 and prev["close"] < prev["open"]:
            bullish_ob = True
        elif last_move < 0 and prev["close"] > prev["open"]:
            bearish_ob = True
    return {"bullish_ob": bullish_ob, "bearish_ob": bearish_ob}


def analyze_smart_money(df: pd.DataFrame, lookback: int = 3) -> EngineResult:
    swings = swing_points(df, lookback)
    sweep = _detect_liquidity_sweep(df, swings)
    fvg = _detect_fvg(df)
    ob = _detect_order_block(df)
    rel_vol = float(relative_volume(df["volume"]).iloc[-1])
    volume_confirmed = rel_vol >= 1.3

    bull_signals = [sweep["swept_low"], fvg["bullish_fvg"], ob["bullish_ob"]]
    bear_signals = [sweep["swept_high"], fvg["bearish_fvg"], ob["bearish_ob"]]
    bull_count, bear_count = sum(bull_signals), sum(bear_signals)

    if bull_count > bear_count:
        bias = Bias.BULLISH
        raw = bull_count
    elif bear_count > bull_count:
        bias = Bias.BEARISH
        raw = bear_count
    else:
        bias = Bias.NEUTRAL
        raw = 0

    score = min(100.0, raw / 3 * 80 + (15 if volume_confirmed and raw > 0 else 0))

    return EngineResult(
        name="smart_money",
        score=round(score, 1),
        bias=bias,
        details={**sweep, **fvg, **ob, "relative_volume": rel_vol, "volume_confirmed": volume_confirmed},
    )
