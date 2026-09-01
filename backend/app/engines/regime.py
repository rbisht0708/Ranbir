"""Market Regime Engine — classifies the current market condition so that
downstream engines can be weighted/filtered appropriately (a trend engine's
signal means little in a chopping range, and vice versa).
"""
from __future__ import annotations

import pandas as pd

from app.types import Regime
from app.utils.indicators import adx, atr, ema


def detect_regime(df: pd.DataFrame) -> dict:
    close = df["close"]
    ema20, ema50 = ema(close, 20), ema(close, 50)
    adx_df = adx(df, 14)
    atr_series = atr(df, 14)

    last_adx = float(adx_df["adx"].iloc[-1])
    atr_pct = float((atr_series / close).iloc[-1] * 100)
    atr_pct_history = (atr_series / close * 100).tail(50)
    atr_percentile = float((atr_pct_history < atr_pct).mean() * 100)

    ema_slope = float((ema20.iloc[-1] - ema20.iloc[-10]) / close.iloc[-1] * 100) if len(close) > 10 else 0.0
    trending = last_adx >= 22
    ema_bullish = ema20.iloc[-1] > ema50.iloc[-1]

    recent_range_pct = float((df["high"].tail(20).max() - df["low"].tail(20).min()) / close.iloc[-1] * 100)
    breakout = recent_range_pct > 0 and float(close.iloc[-1]) >= float(df["high"].tail(20).max()) * 0.999

    if atr_percentile >= 85 and not trending:
        regime = Regime.HIGH_VOLATILITY
    elif breakout:
        regime = Regime.BREAKOUT
    elif trending and ema_bullish:
        regime = Regime.TRENDING_UP
    elif trending and not ema_bullish:
        regime = Regime.TRENDING_DOWN
    else:
        regime = Regime.RANGING

    return {
        "regime": regime,
        "adx": last_adx,
        "atr_pct": atr_pct,
        "atr_percentile": atr_percentile,
        "ema_slope_pct": ema_slope,
    }
