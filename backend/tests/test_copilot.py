import unittest

from app.copilot import RanbirCopilot
from app.data.market_data import SyntheticMarketDataProvider
from app.types import Action, Regime, SignalTier


class RanbirCopilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.copilot = RanbirCopilot(data_provider=SyntheticMarketDataProvider())

    def test_analyze_returns_full_decision(self):
        result = self.copilot.analyze("BTCUSDT", bars=300)
        self.assertIn(result["action"], list(Action))
        self.assertIn(result["tier"], list(SignalTier))

    def test_market_regime_returns_plain_string(self):
        info = self.copilot.market_regime("ETHUSDT", bars=300)
        self.assertIn(info["regime"], [r.value for r in Regime])

    def test_backtest_runs_without_error(self):
        report = self.copilot.backtest("BTCUSDT", bars=400, max_hold_bars=15)
        self.assertIn("trade_count", report)


if __name__ == "__main__":
    unittest.main()
