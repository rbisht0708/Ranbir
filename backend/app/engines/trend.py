"""Trend Engine — EMA stack, VWAP position and ADX strength."""
from __future__ import annotations

import pandas as pd

from app.types import Bias, EngineResult
from app.utils.indicators import adx, ema, vwap


def analyze_trend(df: pd.DataFrame) -> EngineResult:
    close = df["close"]
    ema20, ema50, ema200 = ema(close, 20), ema(close, 50), ema(close, min(200, len(close)))
    vwap_series = vwap(df)
    adx_val = float(adx(df, 14)["adx"].iloc[-1])

    price = float(close.iloc[-1])
    e20, e50, e200 = float(ema20.iloc[-1]), float(ema50.iloc[-1]), float(ema200.iloc[-1])
    vw = float(vwap_series.iloc[-1])

    bull_votes = sum([price > e20, e20 > e50, e50 > e200, price > vw])
    bear_votes = sum([price < e20, e20 < e50, e50 < e200, price < vw])

    bias = Bias.BULLISH if bull_votes > bear_votes else Bias.BEARISH if bear_votes > bull_votes else Bias.NEUTRAL
    alignment_votes = max(bull_votes, bear_votes)  # 0-4

    # Score blends stack alignment (how many of the 4 checks agree) with ADX strength.
    alignment_score = (alignment_votes / 4) * 100
    strength_score = min(100, adx_val / 40 * 100)
    score = round(0.6 * alignment_score + 0.4 * strength_score, 1)

    return EngineResult(
        name="trend",
        score=score,
        bias=bias,
        details={
            "ema20": e20,
            "ema50": e50,
            "ema200": e200,
            "vwap": vw,
            "adx": adx_val,
            "aligned_votes": alignment_votes,
        },
    )
