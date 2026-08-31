"""Data Engine: OHLCV ingestion.

Exposes a small provider interface so a real broker/exchange feed can be
plugged in later without touching any engine downstream. Two providers ship
out of the box:

- ``CSVMarketDataProvider``  — loads OHLCV from a local CSV (backtests, replay).
- ``SyntheticMarketDataProvider`` — regime-switching random walk, used when no
  real feed is configured (dev, demos, unit tests).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


class MarketDataProvider(ABC):
    @abstractmethod
    def get_ohlcv(self, symbol: str, bars: int = 500, timeframe: str = "5m") -> pd.DataFrame:
        """Return a DataFrame with REQUIRED_COLUMNS, oldest row first."""
        raise NotImplementedError


class CSVMarketDataProvider(MarketDataProvider):
    def __init__(self, path: str):
        self.path = path

    def get_ohlcv(self, symbol: str, bars: int = 500, timeframe: str = "5m") -> pd.DataFrame:
        df = pd.read_csv(self.path)
        missing = set(REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"CSV at {self.path} is missing columns: {sorted(missing)}")
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df.tail(bars).reset_index(drop=True)


class SyntheticMarketDataProvider(MarketDataProvider):
    """Regime-switching random walk so every engine has realistic data to
    react to (trend legs, ranges, volatility expansions) without a live feed.
    Deterministic per symbol via a seeded RNG so /analyze calls are stable.
    """

    _REGIME_DRIFT = {"trend_up": 0.0009, "trend_down": -0.0009, "range": 0.0, "volatile": 0.0}
    _REGIME_VOL = {"trend_up": 0.004, "trend_down": 0.004, "range": 0.002, "volatile": 0.012}

    def __init__(self, base_price: float | None = None):
        self.base_price = base_price

    def get_ohlcv(self, symbol: str, bars: int = 500, timeframe: str = "5m") -> pd.DataFrame:
        rng = np.random.default_rng(abs(hash(symbol)) % (2**32))
        price = self.base_price or float(50 + (abs(hash(symbol)) % 500))

        regimes = list(self._REGIME_DRIFT.keys())
        regime_len = max(20, bars // 8)

        closes = []
        vols = []
        regime = rng.choice(regimes)
        steps_left = regime_len
        for _ in range(bars):
            if steps_left <= 0:
                regime = rng.choice(regimes)
                steps_left = regime_len
            drift = self._REGIME_DRIFT[regime]
            vol = self._REGIME_VOL[regime]
            price *= 1 + rng.normal(drift, vol)
            price = max(price, 0.01)
            closes.append(price)
            base_vol = 1_000 * (2.5 if regime == "volatile" else 1.0)
            vols.append(max(1.0, rng.normal(base_vol, base_vol * 0.4)))
            steps_left -= 1

        closes = np.array(closes)
        opens = np.roll(closes, 1)
        opens[0] = closes[0]
        highs = np.maximum(opens, closes) * (1 + np.abs(rng.normal(0, 0.0015, bars)))
        lows = np.minimum(opens, closes) * (1 - np.abs(rng.normal(0, 0.0015, bars)))

        freq = _timeframe_to_pandas_freq(timeframe)
        end = pd.Timestamp.utcnow().floor(freq)
        timestamps = pd.date_range(end=end, periods=bars, freq=freq)

        return pd.DataFrame(
            {
                "timestamp": timestamps,
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": vols,
            }
        )


def _timeframe_to_pandas_freq(timeframe: str) -> str:
    mapping = {"1m": "1min", "3m": "3min", "5m": "5min", "15m": "15min", "1h": "1h", "1d": "1D"}
    return mapping.get(timeframe, "5min")


def get_default_provider() -> MarketDataProvider:
    """Swap this out for a real exchange/broker provider when credentials exist."""
    return SyntheticMarketDataProvider()
