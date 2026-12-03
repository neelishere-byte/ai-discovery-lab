import unittest
from unittest.mock import patch

import pandas as pd

from app.main import detect_events, max_drawdown_r, simulate_event


class ResearchReplayTests(unittest.TestCase):
    def make_ohlc(self, n=5):
        return pd.DataFrame({
            "open": [100.0] * n,
            "high": [103.0] * n,
            "low": [98.0] * n,
            "close": [101.0] * n,
            "atr": [2.0] * n,
        })

    def test_entry_uses_next_candle_open(self):
        frame = self.make_ohlc(4)
        frame.loc[2, ["open", "high", "low", "close"]] = [101, 105, 100, 104]
        frame.loc[3, ["open", "high", "low", "close"]] = [104, 106, 102, 105]
        result = simulate_event(frame, {"index": 1, "pattern": "test", "side": "LONG"}, 0)
        self.assertEqual(result["entry"], 101.0)
        self.assertEqual(result["entry_index"], 2)

    def test_entry_candle_stop_is_checked(self):
        frame = self.make_ohlc(4)
        frame.loc[2, ["open", "high", "low", "close"]] = [101, 103, 98, 100]
        result = simulate_event(frame, {"index": 1, "pattern": "test", "side": "LONG"}, 0)
        self.assertEqual(result["result"], "STOP")
        self.assertEqual(result["gross_r"], -1.0)

    def test_entry_candle_target_is_checked(self):
        frame = self.make_ohlc(4)
        frame.loc[2, ["open", "high", "low", "close"]] = [101, 110, 100, 108]
        result = simulate_event(frame, {"index": 1, "pattern": "test", "side": "LONG"}, 0)
        self.assertEqual(result["result"], "TARGET")
        self.assertEqual(result["gross_r"], 4.0)

    def test_rsi_recovery_and_rejection_are_directionally_correct(self):
        frame = pd.DataFrame({
            "open": [10.0] * 65, "high": [11.0] * 65,
            "low": [9.0] * 65, "close": [10.0] * 65,
            "ma20": [10.0] * 65, "ma50": [10.0] * 65,
            "rsi": [50.0] * 65,
        })
        frame.loc[49, "rsi"] = 25.0
        frame.loc[50, "rsi"] = 31.0
        frame.loc[51, "rsi"] = 75.0
        frame.loc[52, "rsi"] = 69.0
        with patch("app.main.enrich", return_value=frame):
            events = detect_events(frame)
        self.assertIn({"index": 50, "pattern": "RSI Oversold Recovery", "side": "LONG"}, events)
        self.assertIn({"index": 52, "pattern": "RSI Overbought Rejection", "side": "SHORT"}, events)
        self.assertFalse(any(e["index"] == 50 and e["pattern"] == "RSI Oversold Recovery" and e["side"] == "SHORT" for e in events))

    def test_drawdown_uses_chronological_order(self):
        rows = [
            {"index": 2, "net_r": 3.0},
            {"index": 1, "net_r": -2.0},
            {"index": 3, "net_r": -4.0},
        ]
        self.assertEqual(max_drawdown_r(rows), 4.0)


if __name__ == "__main__":
    unittest.main()
