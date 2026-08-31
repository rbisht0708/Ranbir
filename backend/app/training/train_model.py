"""Offline training entry point for the ML Confidence Engine.

    python -m app.training.train_model --symbols BTCUSDT ETHUSDT --bars 6000

Uses a time-ordered split (train on the earlier segment, validate on the
later one) -- never a random shuffle -- so the reported metrics approximate
walk-forward performance instead of leaking future bars into training, per
the project's "no naive random split" testing rule.

Swap SyntheticMarketDataProvider for a CSVMarketDataProvider (or a real
exchange feed) once historical OHLCV is available; the feature/label/model
code does not change.
"""
from __future__ import annotations

import argparse
import os

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report

from app.data.market_data import SyntheticMarketDataProvider
from app.engines.ml_engine import DEFAULT_MODEL_PATH
from app.training.dataset import FEATURE_COLUMNS, build_training_frame


def load_training_data(symbols: list[str], bars: int, horizon: int, threshold: float) -> pd.DataFrame:
    provider = SyntheticMarketDataProvider()
    frames = []
    for symbol in symbols:
        df = provider.get_ohlcv(symbol, bars=bars, timeframe="5m")
        frame = build_training_frame(df, horizon=horizon, threshold=threshold)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def train(symbols: list[str], bars: int, horizon: int, threshold: float, out_path: str) -> dict:
    data = load_training_data(symbols, bars, horizon, threshold)
    if len(data) < 200:
        raise ValueError(f"Not enough training rows ({len(data)}); increase --bars.")

    split_idx = int(len(data) * 0.75)
    train_df, val_df = data.iloc[:split_idx], data.iloc[split_idx:]

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df["label"]
    X_val, y_val = val_df[FEATURE_COLUMNS], val_df["label"]

    model = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42,
    )
    model.fit(X_train, y_train)

    report = classification_report(y_val, model.predict(X_val), output_dict=True, zero_division=0)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURE_COLUMNS,
            "horizon": horizon,
            "threshold": threshold,
            "trained_on_symbols": symbols,
        },
        out_path,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description="Train the RANBIR ML Confidence Engine.")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "NIFTY50"])
    parser.add_argument("--bars", type=int, default=4000)
    parser.add_argument("--horizon", type=int, default=6, help="Bars ahead used to build the label.")
    parser.add_argument("--threshold", type=float, default=0.0015, help="Forward-return deadzone for the neutral class.")
    parser.add_argument("--out", default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    report = train(args.symbols, args.bars, args.horizon, args.threshold, args.out)
    print(f"Model saved to {args.out}")
    print(pd.DataFrame(report).T)


if __name__ == "__main__":
    main()
