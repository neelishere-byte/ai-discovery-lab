import json
import sqlite3

import pandas as pd

from app import main


def test_market_data_round_trips_through_sqlite(tmp_path, monkeypatch):
    db_path = tmp_path / "market.db"
    monkeypatch.setattr(main, "DB_PATH", str(db_path))
    with sqlite3.connect(db_path) as conn:
        conn.execute("""CREATE TABLE market_dataset(
            id INTEGER PRIMARY KEY, symbol TEXT, info_json TEXT,
            quality_json TEXT, candles_json TEXT, saved_at TEXT)""")

    frame = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=120, freq="D", tz="UTC"),
        "open": [100.0] * 120, "high": [102.0] * 120,
        "low": [98.0] * 120, "close": [101.0] * 120,
    })
    monkeypatch.setattr(main, "DATA", frame)
    monkeypatch.setattr(main, "DATA_INFO", {"symbol": "XAU/USD", "provider": "test"})
    monkeypatch.setattr(main, "DATA_QUALITY", {"status": "BASIC_CHECK_PASSED"})
    main.persist_market_data()

    monkeypatch.setattr(main, "DATA", pd.DataFrame())
    monkeypatch.setattr(main, "DATA_INFO", {})
    monkeypatch.setattr(main, "DATA_QUALITY", {})
    assert main.ensure_market_data() is True
    assert len(main.DATA) == 120
    assert main.DATA_INFO["symbol"] == "XAU/USD"
    assert main.DATA_QUALITY["status"] == "BASIC_CHECK_PASSED"
