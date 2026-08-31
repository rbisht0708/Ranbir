"""Feature/label construction shared by training and live inference.

Feature engineering must be IDENTICAL between training and the live
ml_engine.predict() path -- this module is the single source of truth for
both so they can never drift apart.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.utils.indicators import adx, atr, ema, macd, relative_volume, rsi, roc, vwap

FEATURE_COLUMNS = [
    "ret_1", "ret_3", "ret_5",
    "ema20_slope", "ema50_slope", "price_vs_ema20", "price_vs_ema50",
    "price_vs_vwap",
    "rsi", "macd_hist", "roc10",
    "adx", "plus_di_minus_di",
    "atr_pct",
    "rel_volume",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-aligned feature matrix; row i uses only data available up to and
    including bar i (no look-ahead)."""
    close = df["close"]
    ema20, ema50 = ema(close, 20), ema(close, 50)
    adx_df = adx(df, 14)
    atr_series = atr(df, 14)
    macd_df = macd(close)
    vwap_series = vwap(df)

    feats = pd.DataFrame(index=df.index)
    feats["ret_1"] = close.pct_change(1)
    feats["ret_3"] = close.pct_change(3)
    feats["ret_5"] = close.pct_change(5)
    feats["ema20_slope"] = ema20.pct_change(5)
    feats["ema50_slope"] = ema50.pct_change(5)
    feats["price_vs_ema20"] = close / ema20 - 1
    feats["price_vs_ema50"] = close / ema50 - 1
    feats["price_vs_vwap"] = close / vwap_series - 1
    feats["rsi"] = rsi(close, 14)
    feats["macd_hist"] = macd_df["hist"]
    feats["roc10"] = roc(close, 10)
    feats["adx"] = adx_df["adx"]
    feats["plus_di_minus_di"] = adx_df["plus_di"] - adx_df["minus_di"]
    feats["atr_pct"] = atr_series / close * 100
    feats["rel_volume"] = relative_volume(df["volume"], 20)

    return feats[FEATURE_COLUMNS]


def build_labels(df: pd.DataFrame, horizon: int = 6, threshold: float = 0.0015) -> pd.Series:
    """Forward-looking label: 1 (up) / -1 (down) / 0 (neutral) based on the
    forward return `horizon` bars ahead versus a deadzone `threshold`. Uses
    future data by design -- must never be included in FEATURE_COLUMNS.
    """
    fwd_return = df["close"].shift(-horizon) / df["close"] - 1
    labels = pd.Series(0, index=df.index)
    labels[fwd_return > threshold] = 1
    labels[fwd_return < -threshold] = -1
    return labels


def build_training_frame(df: pd.DataFrame, horizon: int = 6, threshold: float = 0.0015) -> pd.DataFrame:
    features = build_features(df)
    labels = build_labels(df, horizon, threshold)
    frame = features.copy()
    frame["label"] = labels
    frame = frame.iloc[:-horizon]  # drop rows whose label needs future data past the end
    return frame.replace([np.inf, -np.inf], np.nan).dropna()
