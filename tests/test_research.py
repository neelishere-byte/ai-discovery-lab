import unittest
from unittest.mock import patch

import pandas as pd

from app.main import detect_events, max_drawdown_r, simulate_event, stats, qualifies, split_walk_forward, signal_group_counts, normalize_data, inspect_data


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

    def test_walk_forward_partitions_oos_by_signal_date_and_reconciles(self):
        # The event at index 4 belongs to fold 1 even though its 10-candle
        # outcome may mature after the fold boundary at index 5.
        oos_rows = [
            {"index": 2, "result": "TARGET", "net_r": 4.0, "gross_r": 4.0},
            {"index": 4, "result": "STOP", "net_r": -1.0, "gross_r": -1.0},
            {"index": 5, "result": "TIMEOUT", "net_r": 0.5, "gross_r": 0.5},
            {"index": 8, "result": "TARGET", "net_r": 4.0, "gross_r": 4.0},
        ]
        folds = split_walk_forward(oos_rows, [0, 5, 8, 10])
        flattened = [row for fold in folds for row in fold]
        self.assertEqual([len(fold) for fold in folds], [2, 1, 1])
        self.assertEqual(sorted(r["index"] for r in flattened), [2, 4, 5, 8])
        self.assertEqual(len(flattened), len(oos_rows))
        self.assertEqual(sum(stats(f)["resolved_trades"] for f in folds),
                         stats(oos_rows)["resolved_trades"])

    def test_signal_group_counts_separate_strategy_duplicates_from_patterns(self):
        rows = [
            {"index": 10, "pattern": "Hammer", "side": "LONG"},
            {"index": 10, "pattern": "Hammer", "side": "LONG"},  # same event, second strategy
            {"index": 10, "pattern": "Bullish Engulfing", "side": "LONG"},
            {"index": 10, "pattern": "Doji", "side": "LONG"},  # third pattern, still one group
            {"index": 11, "pattern": "Hammer", "side": "LONG"},
            {"index": 10, "pattern": "Shooting Star", "side": "SHORT"},
        ]
        result = signal_group_counts(rows)
        self.assertEqual(result["unique_candle_direction_groups"], 3)
        self.assertEqual(result["unique_pattern_events"], 5)
        self.assertEqual(result["duplicate_strategy_records"], 1)
        self.assertEqual(result["same_candle_multi_pattern_groups"], 1)

    def test_4h_csv_columns_and_optional_volume_are_accepted(self):
        dates = pd.date_range("2010-01-01", periods=60, freq="4h", tz="UTC")
        frame = pd.DataFrame({
            "Date": dates, "Open": [100.0] * 60, "High": [103.0] * 60,
            "Low": [98.0] * 60, "Close": [101.0] * 60, "Volume": [0.0] * 60,
        })
        normalized = normalize_data(frame, "4h")
        quality = inspect_data(normalized, "4h")
        self.assertEqual(len(normalized), 60)
        self.assertEqual(str(normalized.timestamp.dt.tz), "UTC")
        self.assertEqual(quality["interval"], "4h")
        self.assertEqual(quality["duplicate_timestamps"], 0)

    def test_daily_data_cannot_be_mislabeled_as_4h(self):
        dates = pd.date_range("2010-01-01", periods=60, freq="1D", tz="UTC")
        frame = pd.DataFrame({
            "Date": dates, "Open": [100.0] * 60, "High": [103.0] * 60,
            "Low": [98.0] * 60, "Close": [101.0] * 60,
        })
        with self.assertRaisesRegex(ValueError, "median timestamp spacing"):
            normalize_data(frame, "4h")

    def test_csv_without_date_is_rejected_instead_of_fabricating_daily_times(self):
        frame = pd.DataFrame({
            "Open": [100.0] * 60, "High": [103.0] * 60,
            "Low": [98.0] * 60, "Close": [101.0] * 60,
        })
        with self.assertRaisesRegex(ValueError, "Date/Datetime"):
            normalize_data(frame, "4h")

    def test_missing_ohlc_values_are_rejected(self):
        dates = pd.date_range("2010-01-01", periods=60, freq="4h", tz="UTC")
        frame = pd.DataFrame({
            "Date": dates, "Open": [100.0] * 60, "High": [103.0] * 60,
            "Low": [98.0] * 60, "Close": [101.0] * 60,
        })
        frame.loc[10, "Close"] = None
        with self.assertRaisesRegex(ValueError, "missing or non-numeric OHLC"):
            normalize_data(frame, "4h")

    def test_duplicate_timestamps_are_rejected_and_reported(self):
        dates = list(pd.date_range("2010-01-01", periods=60, freq="4h", tz="UTC"))
        dates[-1] = dates[-2]
        frame = pd.DataFrame({
            "Date": dates, "Open": [100.0] * 60, "High": [103.0] * 60,
            "Low": [98.0] * 60, "Close": [101.0] * 60,
        })
        with self.assertRaisesRegex(ValueError, "Duplicate timestamps"):
            normalize_data(frame, "4h")

    def test_impossible_ohlc_is_rejected(self):
        dates = pd.date_range("2010-01-01", periods=60, freq="4h", tz="UTC")
        frame = pd.DataFrame({
            "Date": dates, "Open": [100.0] * 60, "High": [99.0] + [103.0] * 59,
            "Low": [98.0] * 60, "Close": [101.0] * 60,
        })
        with self.assertRaisesRegex(ValueError, "impossible OHLC"):
            normalize_data(frame, "4h")

    def test_4h_gap_audit_reports_long_intervals(self):
        dates = list(pd.date_range("2010-01-01", periods=60, freq="4h", tz="UTC"))
        dates[30:] = list(pd.date_range(dates[29] + pd.Timedelta(hours=8), periods=30, freq="4h", tz="UTC"))
        frame = pd.DataFrame({
            "timestamp": dates, "open": [100.0] * 60, "high": [103.0] * 60,
            "low": [98.0] * 60, "close": [101.0] * 60,
        })
        quality = inspect_data(normalize_data(frame, "4h"), "4h")
        self.assertGreaterEqual(quality["large_interval_gaps"], 1)
        self.assertGreaterEqual(len(quality["gap_examples"]), 1)
        self.assertEqual(quality["gap_examples"][0]["gap_hours"], 8.0)

    def test_drawdown_uses_chronological_order(self):
        rows = [
            {"index": 2, "net_r": 3.0},
            {"index": 1, "net_r": -2.0},
            {"index": 3, "net_r": -4.0},
        ]
        self.assertEqual(max_drawdown_r(rows), 4.0)


    def test_timeout_profit_cannot_offset_resolved_losses_in_qualification(self):
        rows = [
            {"result": "TARGET", "net_r": 4.0, "gross_r": 4.0, "index": 1},
            {"result": "STOP", "net_r": -1.0, "gross_r": -1.0, "index": 2},
            {"result": "TIMEOUT", "net_r": 8.0, "gross_r": 8.0, "index": 3},
        ]
        result = stats(rows)
        self.assertEqual(result["net_total_r"], 11.0)
        self.assertEqual(result["resolved_net_r"], 3.0)
        self.assertEqual(result["timeout_net_r"], 8.0)
        self.assertEqual(result["resolved_average_r"], 1.5)
        self.assertEqual(result["resolved_trades"], 2)
        self.assertIn("timeout_net_r", result)

    def test_qualification_rejects_positive_combined_net_with_negative_resolved_net(self):
        oos = {
            "resolved_trades": 120, "win_rate_pct": 65.0,
            "net_total_r": 40.0, "average_r": 0.33,
            "resolved_net_r": -12.0, "resolved_average_r": -0.1,
            "max_drawdown_r": 10.0,
        }
        passed, checks = qualifies(oos, positive_folds=2)
        self.assertFalse(passed)
        self.assertFalse(checks["positive_resolved_net_r"])
        self.assertFalse(checks["positive_resolved_average_r"])

    def test_qualification_does_not_require_60_percent_win_rate(self):
        oos = {
            "resolved_trades": 120, "win_rate_pct": 42.0,
            "net_total_r": 40.0, "average_r": 0.33,
            "resolved_net_r": 25.0, "resolved_average_r": 0.2,
            "max_drawdown_r": 10.0,
        }
        passed, checks = qualifies(oos, positive_folds=2)
        self.assertTrue(passed)
        self.assertTrue(checks["positive_combined_average_r"])
        self.assertNotIn("win_rate_at_least_60_percent", checks)

    def test_qualification_requires_positive_combined_average_r(self):
        oos = {
            "resolved_trades": 120, "win_rate_pct": 75.0,
            "net_total_r": -1.0, "average_r": 0.0,
            "resolved_net_r": 25.0, "resolved_average_r": 0.2,
            "max_drawdown_r": 10.0,
        }
        passed, checks = qualifies(oos, positive_folds=2)
        self.assertFalse(passed)
        self.assertFalse(checks["positive_combined_average_r"])

    def test_qualification_accepts_resolved_performance_when_all_rules_pass(self):
        oos = {
            "resolved_trades": 120, "win_rate_pct": 65.0,
            "net_total_r": 40.0, "average_r": 0.33,
            "resolved_net_r": 25.0, "resolved_average_r": 0.2,
            "max_drawdown_r": 10.0,
        }
        passed, checks = qualifies(oos, positive_folds=2)
        self.assertTrue(passed)
        self.assertTrue(all(checks.values()))


if __name__ == "__main__":
    unittest.main()
