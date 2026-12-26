import unittest
import pandas as pd

from app.main import SUPPORTED_INTERVALS, normalize_data, inspect_data


class AllTimeframeValidationTests(unittest.TestCase):
    def make_frame(self, interval):
        seconds = {
            "1min": 60, "5min": 300, "15min": 900, "30min": 1800,
            "45min": 2700, "1h": 3600, "2h": 7200, "4h": 14400,
            "8h": 28800, "1day": 86400, "1week": 604800,
        }
        step = seconds.get(interval, 30 * 86400)
        start = pd.Timestamp("2026-01-01T00:00:00Z")
        stamps = [start + pd.Timedelta(seconds=step * i) for i in range(60)]
        return pd.DataFrame({
            "Date": stamps, "Open": [100 + i for i in range(60)],
            "High": [102 + i for i in range(60)], "Low": [99 + i for i in range(60)],
            "Close": [101 + i for i in range(60)], "Volume": [1] * 60,
        })

    def test_provider_supported_interval_catalog(self):
        self.assertEqual(len(SUPPORTED_INTERVALS), 12)
        self.assertIn("45min", SUPPORTED_INTERVALS)
        self.assertIn("1month", SUPPORTED_INTERVALS)
        self.assertNotIn("12h", SUPPORTED_INTERVALS)

    def test_all_supported_intervals_normalize(self):
        for interval in SUPPORTED_INTERVALS:
            with self.subTest(interval=interval):
                result = normalize_data(self.make_frame(interval), interval)
                self.assertEqual(len(result), 60)
                self.assertTrue(result.timestamp.dt.tz is not None)
                self.assertEqual(inspect_data(result, interval)["rows"], 60)

    def test_daily_cannot_be_mislabeled_as_four_hour(self):
        with self.assertRaisesRegex(ValueError, "Selected interval"):
            normalize_data(self.make_frame("1day"), "4h")


if __name__ == "__main__":
    unittest.main()
