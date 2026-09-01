"""Momentum Engine — RSI, MACD histogram and rate-of-change."""
from __future__ import annotations

import pandas as pd

from app.types import Bias, EngineResult
from app.utils.indicators import macd, rsi, roc


def analyze_momentum(df: pd.DataFrame) -> EngineResult:
    close = df["close"]
    rsi_val = float(rsi(close, 14).iloc[-1])
    macd_df = macd(close)
    macd_hist = float(macd_df["hist"].iloc[-1])
    macd_hist_prev = float(macd_df["hist"].iloc[-2]) if len(macd_df) > 1 else macd_hist
    roc_val = float(roc(close, 10).iloc[-1])

    bull_votes = sum([rsi_val > 55, macd_hist > 0, macd_hist > macd_hist_prev, roc_val > 0])
    bear_votes = sum([rsi_val < 45, macd_hist < 0, macd_hist < macd_hist_prev, roc_val < 0])

    bias = Bias.BULLISH if bull_votes > bear_votes else Bias.BEARISH if bear_votes > bull_votes else Bias.NEUTRAL
    score = round(max(bull_votes, bear_votes) / 4 * 100, 1)

    return EngineResult(
        name="momentum",
        score=score,
        bias=bias,
        details={
            "rsi": rsi_val,
            "macd_hist": macd_hist,
            "macd_hist_rising": macd_hist > macd_hist_prev,
            "roc": roc_val,
        },
    )
