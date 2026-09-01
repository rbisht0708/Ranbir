"""Volume Intelligence Engine — relative volume, spikes and buy/sell pressure."""
from __future__ import annotations

import pandas as pd

from app.types import Bias, EngineResult
from app.utils.indicators import relative_volume


def analyze_volume(df: pd.DataFrame, window: int = 20) -> EngineResult:
    rel_vol = relative_volume(df["volume"], window)
    last_rel_vol = float(rel_vol.iloc[-1])

    recent = df.tail(window)
    up_vol = recent.loc[recent["close"] >= recent["open"], "volume"].sum()
    down_vol = recent.loc[recent["close"] < recent["open"], "volume"].sum()
    total_vol = up_vol + down_vol
    buy_pressure = float(up_vol / total_vol) if total_vol > 0 else 0.5

    is_spike = last_rel_vol >= 2.0
    is_abnormal = last_rel_vol >= 3.5

    if buy_pressure > 0.58:
        bias = Bias.BULLISH
    elif buy_pressure < 0.42:
        bias = Bias.BEARISH
    else:
        bias = Bias.NEUTRAL

    # Confidence rewards both a clear pressure skew and above-average participation.
    pressure_score = abs(buy_pressure - 0.5) * 2 * 100  # 0-100
    participation_score = min(100, last_rel_vol / 3 * 100)
    score = round(0.65 * pressure_score + 0.35 * participation_score, 1)

    return EngineResult(
        name="volume",
        score=score,
        bias=bias,
        details={
            "relative_volume": last_rel_vol,
            "buy_pressure": buy_pressure,
            "is_spike": is_spike,
            "is_abnormal": is_abnormal,
        },
    )
