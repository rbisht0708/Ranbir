"""News Sentiment engine's data source: reads a CSV of per-timestamp sentiment
scores in the repo's BTC_ETH_SENTIMENT.csv schema:

    timestamp,BTC_sentiment,ETH_sentiment

Scores are expected in [-1, 1] (bearish -> bullish). Missing/absent data
degrades gracefully to neutral (0.0) rather than raising, since sentiment is
one input among many, not a required one.
"""
from __future__ import annotations

import io
import os

import pandas as pd

_DEFAULT_CSV = os.path.join(os.path.dirname(__file__), "..", "..", "..", "BTC_ETH_SENTIMENT.csv")


class SentimentProvider:
    def __init__(self, csv_path: str | None = None):
        self.csv_path = csv_path or _DEFAULT_CSV
        self._df: pd.DataFrame | None = None

    def _load(self) -> pd.DataFrame:
        if self._df is not None:
            return self._df
        if not os.path.exists(self.csv_path):
            self._df = pd.DataFrame(columns=["timestamp", "BTC_sentiment", "ETH_sentiment"])
            return self._df
        # Source files in this repo wrap each whole line in one extra pair of
        # double quotes (e.g. `"timestamp,BTC_sentiment,ETH_sentiment"`), which
        # makes a naive read_csv treat the entire line as a single column.
        # Strip a fully-wrapping quote pair per line before parsing.
        with open(self.csv_path, encoding="utf-8-sig") as f:
            lines = [line.strip() for line in f if line.strip()]
        cleaned = "\n".join(
            line[1:-1] if line.startswith('"') and line.endswith('"') else line for line in lines
        )
        df = pd.read_csv(io.StringIO(cleaned))
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        self._df = df.sort_values("timestamp").reset_index(drop=True)
        return self._df

    def latest_sentiment(self, symbol: str) -> float:
        """Best-effort latest sentiment score in [-1, 1] for a symbol (e.g. 'BTC', 'BTCUSDT').
        Returns 0.0 (neutral) when no matching column/data exists.
        """
        df = self._load()
        if df.empty:
            return 0.0
        col = next((c for c in df.columns if c.upper().startswith(symbol.upper()[:3]) and "sentiment" in c.lower()), None)
        if col is None:
            return 0.0
        value = df[col].iloc[-1]
        return float(max(-1.0, min(1.0, value)))
