"""RanbirCopilot — the single named entrypoint for the whole system.

Everything under `engines/` (trend, structure, volume, momentum, smart
money, regime, ML confirmation, ensemble, risk, decision) is a piece of the
copilot's brain; this class is where they get wired together and handed a
data provider, so callers (the API layer, a backtest script, a future CLI)
never need to know that wiring themselves.

    from app.copilot import RanbirCopilot

    copilot = RanbirCopilot()
    result = copilot.analyze("BTCUSDT")        # -> BUY/SELL/WAIT/NO_TRADE + trade plan
    regime = copilot.market_regime("BTCUSDT")  # -> just the regime read
    report = copilot.backtest("BTCUSDT")       # -> walk-forward stats
"""
from __future__ import annotations

from app.backtest.backtester import run_backtest
from app.data.market_data import MarketDataProvider, get_default_provider
from app.engines.decision import decide
from app.engines.ml_engine import MLEngine
from app.engines.regime import detect_regime
from app.training.train_model import train as train_ml_model


class RanbirCopilot:
    def __init__(self, data_provider: MarketDataProvider | None = None):
        self.data_provider = data_provider or get_default_provider()
        self.ml_engine = MLEngine()

    def is_ml_ready(self) -> bool:
        return self.ml_engine.is_trained()

    def analyze(
        self,
        symbol: str,
        timeframe: str = "5m",
        bars: int = 300,
        account_equity: float = 100_000.0,
    ) -> dict:
        """Run the full pipeline and return the final BUY/SELL/WAIT/NO_TRADE
        decision, its A+/B/NO_TRADE tier, per-engine breakdown, ML
        confirmation, and the risk-engine trade plan (entry/SL/targets/size).
        """
        df = self.data_provider.get_ohlcv(symbol, bars=bars, timeframe=timeframe)
        return decide(df, symbol, account_equity)

    def ohlcv(self, symbol: str, timeframe: str = "5m", bars: int = 300) -> list[dict]:
        """Raw candles for charting — the frontend's live-mode data source."""
        df = self.data_provider.get_ohlcv(symbol, bars=bars, timeframe=timeframe)
        df = df.copy()
        df["timestamp"] = df["timestamp"].astype("int64") // 10**9  # unix seconds for chart libs
        return df[["timestamp", "open", "high", "low", "close", "volume"]].to_dict("records")

    def market_regime(self, symbol: str, timeframe: str = "5m", bars: int = 300) -> dict:
        df = self.data_provider.get_ohlcv(symbol, bars=bars, timeframe=timeframe)
        info = detect_regime(df)
        info["regime"] = info["regime"].value
        return info

    def train(self, symbols: list[str], bars: int = 4000, horizon: int = 6, threshold: float = 0.0015) -> dict:
        """(Re)train the ML confirmation model and hot-swap it into this copilot."""
        report = train_ml_model(symbols, bars, horizon, threshold, out_path=self.ml_engine.model_path)
        self.ml_engine.reset()
        return report

    def backtest(
        self,
        symbol: str,
        timeframe: str = "5m",
        bars: int = 1500,
        tiers_traded: tuple[str, ...] = ("A+",),
        max_hold_bars: int = 30,
        account_equity: float = 100_000.0,
    ) -> dict:
        df = self.data_provider.get_ohlcv(symbol, bars=bars, timeframe=timeframe)
        return run_backtest(df, symbol, tiers_traded=tiers_traded, max_hold_bars=max_hold_bars, account_equity=account_equity)
