"""Lightweight sanity tests (stdlib unittest, no extra test-runner dependency).

    python -m unittest discover -s backend/tests
"""
import unittest

from app.data.market_data import SyntheticMarketDataProvider
from app.engines.decision import decide
from app.engines.momentum import analyze_momentum
from app.engines.regime import detect_regime
from app.engines.smart_money import analyze_smart_money
from app.engines.structure import analyze_structure
from app.engines.trend import analyze_trend
from app.engines.volume import analyze_volume
from app.types import Action, Bias, Regime, SignalTier


class EngineOutputShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = SyntheticMarketDataProvider().get_ohlcv("TESTUSD", bars=300, timeframe="5m")

    def test_trend_engine(self):
        result = analyze_trend(self.df)
        self.assertIn(result.bias, (Bias.BULLISH, Bias.BEARISH, Bias.NEUTRAL))
        self.assertTrue(0 <= result.score <= 100)

    def test_structure_engine(self):
        result = analyze_structure(self.df)
        self.assertTrue(0 <= result.score <= 100)

    def test_volume_engine(self):
        result = analyze_volume(self.df)
        self.assertTrue(0 <= result.score <= 100)

    def test_momentum_engine(self):
        result = analyze_momentum(self.df)
        self.assertTrue(0 <= result.score <= 100)

    def test_smart_money_engine(self):
        result = analyze_smart_money(self.df)
        self.assertTrue(0 <= result.score <= 100)

    def test_regime_engine(self):
        info = detect_regime(self.df)
        self.assertIn(info["regime"], list(Regime))

    def test_decision_engine_end_to_end(self):
        result = decide(self.df, "TESTUSD")
        self.assertIn(result["action"], list(Action))
        self.assertIn(result["tier"], list(SignalTier))
        self.assertTrue(0 <= result["confidence"] <= 100)
        if result["tier"] != SignalTier.NO_TRADE:
            self.assertIsNotNone(result["trade_plan"]["stop_loss"])
            self.assertGreater(len(result["trade_plan"]["targets"]), 0)


if __name__ == "__main__":
    unittest.main()
