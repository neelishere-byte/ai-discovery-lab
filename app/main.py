import os
import io
import csv
import math
import sqlite3
from datetime import datetime, timezone
from typing import Optional, Any

import httpx
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# ============================================================
# AI HUNTER LAB v5.1.0
# Historical research + data-quality analysis + educational
# paper simulation only. No live signals or broker execution.
# ============================================================

app = FastAPI(title="AI HUNTER LAB", version="5.1.0")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
DB_PATH = os.getenv("PAPER_DB_PATH", os.path.join(BASE_DIR, "paper_trades.db"))

DATA: Optional[pd.DataFrame] = None
REPORT: dict[str, Any] = {}
DATA_INFO: dict[str, Any] = {}
DATA_QUALITY: Optional[dict[str, Any]] = None

MIN_TRADES = 20
MIN_ACCURACY = 30.0
MIN_OOS_TRADES = 10
MIN_OOS_ACCURACY = 30.0
RR = 4.0
HORIZON = 10
OOS_FRACTION = 0.30

TWELVE_DATA_KEY = os.getenv("TWELVE_DATA_API_KEY", "").strip()
TWELVE_DATA_URL = "https://api.twelvedata.com"


# ----------------------------- Models -----------------------------

class LoadRequest(BaseModel):
    symbol: str = "XAU/USD"
    interval: str = "1day"
    # Daily five-year history is approximately 1,250-1,300 candles.
    outputsize: int = Field(default=1500, ge=60, le=5000)


class PaperTradeRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=40)
    side: str
    entry: float = Field(gt=0)
    stop_loss: float = Field(gt=0)
    target: float = Field(gt=0)
    quantity: float = Field(default=1.0, gt=0)
    notes: str = Field(default="", max_length=500)


class PaperTradeCloseRequest(BaseModel):
    exit_price: float = Field(gt=0)
    notes: str = Field(default="", max_length=500)


# ----------------------------- Database -----------------------------

def get_db():
    folder = os.path.dirname(DB_PATH)
    if folder:
        os.makedirs(folder, exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    return db


def init_database():
    with get_db() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL, side TEXT NOT NULL,
                entry REAL NOT NULL, stop_loss REAL NOT NULL,
                target REAL NOT NULL, quantity REAL NOT NULL,
                exit_price REAL, pnl REAL,
                status TEXT NOT NULL DEFAULT 'OPEN',
                notes TEXT DEFAULT '', close_notes TEXT DEFAULT '',
                created_at TEXT NOT NULL, closed_at TEXT
            )
        """)
        db.commit()


init_database()


def trade_to_dict(row):
    return dict(row)


# ----------------------------- Data quality -----------------------------

def _clean_symbol(symbol: str) -> str:
    symbol = (symbol or "").strip().upper()
    if not symbol or len(symbol) > 40:
        raise HTTPException(400, "Invalid symbol.")
    return symbol


def _inspect_raw_data(frame: pd.DataFrame, interval: str) -> dict[str, Any]:
    """Measure raw issues before cleaning; weekends/holidays are not counted as missing bars."""
    raw = frame.copy()
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    raw = raw.rename(columns={
        "datetime": "date", "timestamp": "date", "time": "date"
    })
    required = ["open", "high", "low", "close"]
    missing_columns = [c for c in required if c not in raw.columns]

    if missing_columns:
        raise ValueError(
            "Required columns missing: " + ", ".join(missing_columns)
        )

    row_count = len(raw)
    date_series = (
        pd.to_datetime(raw["date"], errors="coerce", utc=True)
        if "date" in raw.columns else pd.Series(range(row_count))
    )
    duplicate_count = int(date_series.duplicated(keep="first").sum())

    numeric = raw[required].apply(pd.to_numeric, errors="coerce")
    missing_or_non_numeric_rows = int(numeric.isna().any(axis=1).sum())
    valid_numeric = numeric.notna().all(axis=1)
    values = numeric[valid_numeric]

    invalid_ohlc_mask = pd.Series(False, index=values.index)
    if len(values):
        invalid_ohlc_mask = (
            (values["high"] < values["low"])
            | (values["high"] < values["open"])
            | (values["high"] < values["close"])
            | (values["low"] > values["open"])
            | (values["low"] > values["close"])
        )
    invalid_ohlc_rows = int(invalid_ohlc_mask.sum())

    valid_dates = date_series.dropna()
    start = str(valid_dates.min()) if len(valid_dates) else None
    end = str(valid_dates.max()) if len(valid_dates) else None

    # Calendar gaps are only a warning for daily bars. Weekends/holidays
    # are normal, so only gaps longer than four calendar days are listed.
    large_date_gaps = 0
    if interval == "1day" and len(valid_dates) > 1:
        ordered = pd.Series(valid_dates.unique()).sort_values()
        differences = pd.to_datetime(ordered, utc=True).diff().dropna()
        large_date_gaps = int((differences.dt.total_seconds() > 4 * 86400).sum())

    cleaned_estimate = max(
        0, row_count - missing_or_non_numeric_rows
        - invalid_ohlc_rows - duplicate_count
    )
    issue_count = (
        missing_or_non_numeric_rows + invalid_ohlc_rows + duplicate_count
    )

    if row_count == 0:
        status = "NO DATA"
    elif issue_count == 0:
        status = "GOOD"
    elif issue_count / max(row_count, 1) <= 0.02:
        status = "REVIEW"
    else:
        status = "POOR"

    return {
        "status": status,
        "raw_rows": row_count,
        "missing_or_non_numeric_ohlc_rows": missing_or_non_numeric_rows,
        "duplicate_timestamp_rows": duplicate_count,
        "invalid_ohlc_rows": invalid_ohlc_rows,
        "large_date_gaps_over_4_days": large_date_gaps,
        "large_gap_check": (
            "Daily interval only; weekends and market holidays are normal."
            if interval == "1day"
            else "Not assessed for this interval."
        ),
        "cleaned_candles": cleaned_estimate,
        "start": start,
        "end": end,
        "note": "Quality status checks data structure only, not strategy performance."
    }


def _normalize_ohlc(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    frame = frame.rename(columns={
        "datetime": "date", "timestamp": "date", "time": "date"
    })
    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError("CSV/API data must contain Open, High, Low and Close.")

    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce", utc=True)
    else:
        frame["date"] = range(len(frame))

    for col in required:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if "volume" in frame.columns:
        frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce")

    frame = frame.dropna(subset=required + ["date"])
    frame = frame.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if len(frame) < 60:
        raise ValueError("At least 60 valid candles are required.")

    invalid = (
        (frame["high"] < frame["low"])
        | (frame["high"] < frame["open"])
        | (frame["high"] < frame["close"])
        | (frame["low"] > frame["open"])
        | (frame["low"] > frame["close"])
    )
    if invalid.any():
        raise ValueError(
            f"{int(invalid.sum())} invalid OHLC row(s) found. Clean the source CSV/data and upload again."
        )
    return frame


def _set_loaded_data(raw_frame: pd.DataFrame, symbol: str, interval: str,
                     source: str) -> pd.DataFrame:
    global DATA, REPORT, DATA_INFO, DATA_QUALITY
    quality = _inspect_raw_data(raw_frame, interval)
    cleaned = _normalize_ohlc(raw_frame)
    DATA = cleaned
    REPORT = {}
    DATA_QUALITY = quality
    start = cleaned.iloc[0]["date"]
    end = cleaned.iloc[-1]["date"]
    span_days = max(0, (end - start).total_seconds() / 86400)
    DATA_INFO = {
        "symbol": symbol,
        "interval": interval,
        "source": source,
        "candles": len(cleaned),
        "start": str(start),
        "end": str(end),
        "calendar_days_covered": round(span_days, 1),
        "approx_calendar_years": round(span_days / 365.25, 2),
        "requested_outputsize": None
    }
    DATA_QUALITY["cleaned_candles"] = len(cleaned)
    DATA_QUALITY["start"] = str(start)
    DATA_QUALITY["end"] = str(end)
    return cleaned


# ----------------------------- Indicators and patterns -----------------------------

def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    previous_close = x["close"].shift(1)
    true_range = pd.concat([
        x["high"] - x["low"],
        (x["high"] - previous_close).abs(),
        (x["low"] - previous_close).abs()
    ], axis=1).max(axis=1)
    x["atr"] = true_range.rolling(14).mean()
    x["ma20"] = x["close"].rolling(20).mean()
    x["ma50"] = x["close"].rolling(50).mean()
    delta = x["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, float("nan"))
    x["rsi"] = 100 - (100 / (1 + rs))
    return x


PATTERNS = [
    ("Bullish Engulfing", "BUY"), ("Bearish Engulfing", "SELL"),
    ("Hammer + Confirmation", "BUY"),
    ("Shooting Star + Confirmation", "SELL"),
    ("Bullish Breakout + Retest", "BUY"),
    ("Bearish Breakdown + Retest", "SELL"),
    ("Double Bottom", "BUY"), ("Double Top", "SELL"),
    ("Inverse Head & Shoulders", "BUY"),
    ("Head & Shoulders", "SELL"),
]


def _detect_events(df):
    events = []
    for i in range(51, len(df) - 1):
        current, previous = df.iloc[i], df.iloc[i - 1]
        o, h, l, c = map(float, (current["open"], current["high"], current["low"], current["close"]))
        po, ph, pl, pc = map(float, (previous["open"], previous["high"], previous["low"], previous["close"]))
        atr = current["atr"]
        if pd.isna(atr) or float(atr) <= 0:
            continue
        body = abs(c - o)
        candle_range = max(h - l, 1e-12)
        lower_wick = min(o, c) - l
        upper_wick = h - max(o, c)

        def add(name, side):
            events.append({"setup": name, "side": side, "index": i})

        if pc < po and c > o and o <= pc and c >= po:
            add("Bullish Engulfing", "BUY")
        if pc > po and c < o and o >= pc and c <= po:
            add("Bearish Engulfing", "SELL")
        if lower_wick >= max(body * 2, candle_range * 0.35) and upper_wick <= candle_range * 0.25:
            add("Hammer + Confirmation", "BUY")
        if upper_wick >= max(body * 2, candle_range * 0.35) and lower_wick <= candle_range * 0.25:
            add("Shooting Star + Confirmation", "SELL")

        if i >= 22:
            prior_high = float(df["high"].iloc[i-20:i-2].max())
            prior_low = float(df["low"].iloc[i-20:i-2].min())
            if pc > prior_high and l <= prior_high and c > prior_high:
                add("Bullish Breakout + Retest", "BUY")
            if pc < prior_low and h >= prior_low and c < prior_low:
                add("Bearish Breakdown + Retest", "SELL")

        if i >= 12:
            lows = df["low"].iloc[i-10:i-1].astype(float).values
            highs = df["high"].iloc[i-10:i-1].astype(float).values
            if len(lows) >= 8:
                a, b = int(lows.argmin()), int(lows[::-1].argmin())
                if abs(float(lows[a])-float(lows[b])) <= float(atr)*0.35 and abs(a-b) >= 3 and c > pc:
                    add("Double Bottom", "BUY")
            if len(highs) >= 8:
                a, b = int(highs.argmax()), int(highs[::-1].argmax())
                if abs(float(highs[a])-float(highs[b])) <= float(atr)*0.35 and abs(a-b) >= 3 and c < pc:
                    add("Double Top", "SELL")

        if i >= 20:
            highs = df["high"].iloc[i-18:i-1].astype(float).values
            lows = df["low"].iloc[i-18:i-1].astype(float).values
            if len(highs) == 17:
                peak = int(highs.argmax())
                if 4 <= peak <= 12:
                    left, right = float(highs[:peak].max()), float(highs[peak+1:].max())
                    if highs[peak] > max(left, right) and abs(left-right) <= float(atr)*0.8 and c < pc:
                        add("Head & Shoulders", "SELL")
                trough = int(lows.argmin())
                if 4 <= trough <= 12:
                    left, right = float(lows[:trough].min()), float(lows[trough+1:].min())
                    if lows[trough] < min(left, right) and abs(left-right) <= float(atr)*0.8 and c > pc:
                        add("Inverse Head & Shoulders", "BUY")

    unique = {(e["setup"], e["side"], e["index"]): e for e in events}
    return list(unique.values())


def _confirmation(df, event):
    i = event["index"]
    if i + 1 >= len(df):
        return False, "Confirmation candle unavailable"
    signal, confirm = df.iloc[i], df.iloc[i+1]
    ok = (
        float(confirm["close"]) > float(signal["high"])
        if event["side"] == "BUY"
        else float(confirm["close"]) < float(signal["low"])
    )
    return (True, "Confirmed") if ok else (False, "Confirmation not met")


def _test_event(df, event, segment_start, segment_end):
    i = event["index"]
    ok, reason = _confirmation(df, event)
    if not ok:
        return None, reason
    entry_i, exit_end = i + 2, i + 2 + HORIZON
    if entry_i < segment_start:
        return None, "Outside test segment"
    if exit_end > segment_end:
        return None, "Insufficient candles in test segment"
    atr = float(df.iloc[i]["atr"])
    if not math.isfinite(atr) or atr <= 0:
        return None, "Invalid ATR"
    entry = float(df.iloc[entry_i]["open"])
    if not math.isfinite(entry) or entry <= 0:
        return None, "Invalid entry"
    if event["side"] == "BUY":
        stop, target = entry-atr, entry+RR*atr
    else:
        stop, target = entry+atr, entry-RR*atr
    for _, candle in df.iloc[entry_i:exit_end].iterrows():
        high, low = float(candle["high"]), float(candle["low"])
        if event["side"] == "BUY":
            hit_stop, hit_target = low <= stop, high >= target
        else:
            hit_stop, hit_target = high >= stop, low <= target
        if hit_stop and hit_target:
            return False, "Both levels touched; conservative loss"
        if hit_stop:
            return False, "Stop reached"
        if hit_target:
            return True, "Target reached"
    return False, "Neither level reached within test horizon"


def _stats(df, events, start, end, setup, side):
    tested = wins = losses = confirmed = 0
    rejection = {}
    for event in events:
        if event["setup"] != setup or event["side"] != side or not (start <= event["index"] < end):
            continue
        ok, reason = _confirmation(df, event)
        if not ok:
            rejection[reason] = rejection.get(reason, 0) + 1
            continue
        confirmed += 1
        result, reason = _test_event(df, event, start, end)
        if result is None:
            rejection[reason] = rejection.get(reason, 0) + 1
            continue
        tested += 1
        if result:
            wins += 1
        else:
            losses += 1
    return {
        "trades_tested": tested, "wins": wins, "losses": losses,
        "accuracy": round(wins/tested*100, 2) if tested else 0.0,
        "confirmed": confirmed, "rejection_reasons": rejection
    }


def _aggregate_oos(results):
    total = sum(r["out_of_sample"]["trades_tested"] for r in results)
    wins = sum(r["out_of_sample"]["wins"] for r in results)
    losses = sum(r["out_of_sample"]["losses"] for r in results)
    return {
        "pattern_event_tests": total, "wins": wins, "losses": losses,
        "accuracy": round(wins/total*100, 2) if total else 0.0
    }


def run_research(source_df):
    df = _add_indicators(source_df)
    events = _detect_events(df)
    split = int(len(df)*(1-OOS_FRACTION))
    split = max(50, split)
    split = min(split, len(df)-HORIZON-3)
    if split <= 50:
        split = int(len(df)*0.70)
    results = []
    for setup, side in PATTERNS:
        full = _stats(df, events, 50, len(df), setup, side)
        ins = _stats(df, events, 50, split, setup, side)
        oos = _stats(df, events, split, len(df), setup, side)
        qualified = (
            full["trades_tested"] >= MIN_TRADES
            and full["accuracy"] >= MIN_ACCURACY
            and oos["trades_tested"] >= MIN_OOS_TRADES
            and oos["accuracy"] >= MIN_OOS_ACCURACY
        )
        results.append({
            "setup": setup, "side": side, **full,
            "in_sample": ins, "out_of_sample": oos,
            "qualified": qualified,
            "status": "QUALIFIED FOR HISTORICAL REVIEW" if qualified
                      else "NOT QUALIFIED - MORE EVIDENCE NEEDED"
        })
    ranked = sorted(results, key=lambda r: (
        r["out_of_sample"]["accuracy"], r["out_of_sample"]["trades_tested"],
        r["accuracy"], r["trades_tested"]
    ), reverse=True)
    top10 = []
    for position, item in enumerate(ranked, start=1):
        top10.append({
            "rank": position, "setup": item["setup"], "side": item["side"],
            "historical_tests": item["trades_tested"],
            "historical_wins": item["wins"], "historical_losses": item["losses"],
            "historical_accuracy": item["accuracy"],
            "oos_tests": item["out_of_sample"]["trades_tested"],
            "oos_wins": item["out_of_sample"]["wins"],
            "oos_losses": item["out_of_sample"]["losses"],
            "oos_accuracy": item["out_of_sample"]["accuracy"],
            "qualified": item["qualified"], "status": item["status"]
        })
    buy_top5 = [r for r in top10 if r["side"] == "BUY"][:5]
    sell_top5 = [r for r in top10 if r["side"] == "SELL"][:5]
    oos_summary = _aggregate_oos(results)
    return {
        "version": "5.1.0",
        "research_type": "Historical research and educational simulation only",
        "data_candles": len(df),
        "data_start": str(df.iloc[0]["date"]),
        "data_end": str(df.iloc[-1]["date"]),
        "data_quality": DATA_QUALITY,
        "split_index": split, "in_sample_candles": split,
        "out_of_sample_candles": len(df)-split,
        "risk_reward_assumption": "1:4.0", "risk_reward_value": RR,
        "holding_horizon_candles": HORIZON,
        "minimum_trades": MIN_TRADES, "minimum_accuracy": MIN_ACCURACY,
        "minimum_oos_trades": MIN_OOS_TRADES,
        "minimum_oos_accuracy": MIN_OOS_ACCURACY,
        "out_of_sample_summary": oos_summary,
        "out_of_sample_trades": oos_summary["pattern_event_tests"],
        "out_of_sample_accuracy": oos_summary["accuracy"],
        "top10": top10, "buy_top5": buy_top5,
        "sell_top5": sell_top5, "all_setups": results,
        "research_notes": [
            "Historical analysis and educational simulation only; not a prediction or trading advice.",
            "Risk/reward assumption is 1:4 before costs; stop distance uses setup-candle ATR.",
            "Entry is assumed at the next candle open after confirmation.",
            "Confirmation requires a close beyond the setup candle high or low.",
            "If stop and target are both touched in one candle, it is counted as a loss.",
            "If neither level is reached within the holding horizon, it is counted as a loss.",
            "OOS aggregate counts are pattern-event tests and may include overlapping events.",
            "Spread, commissions, slippage, gaps and liquidity are not included.",
            "Historical performance does not predict future results.",
            "No live signals or broker execution are provided."
        ]
    }


# ----------------------------- Common helpers -----------------------------

def _require_data():
    if DATA is None or len(DATA) == 0:
        raise HTTPException(400, "No historical data loaded. Load data or upload CSV first.")


@app.get("/", response_class=HTMLResponse)
def home():
    path = os.path.join(STATIC_DIR, "index.html")
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return "<html><body><h2>AI HUNTER LAB v5.1.0</h2><p>Dashboard file not found in app/static.</p></body></html>"


@app.get("/api/status")
def status():
    return {
        "app": "AI HUNTER LAB", "version": "5.1.0",
        "data_loaded": DATA is not None,
        "data_candles": len(DATA) if DATA is not None else 0,
        "data_info": DATA_INFO, "data_quality_available": DATA_QUALITY is not None,
        "data_quality": DATA_QUALITY,
        "research_available": bool(REPORT),
        "paper_trading_available": True,
        "paper_trading_mode": "SIMULATION ONLY",
        "broker_connected": False
    }


@app.get("/api/market/search")
async def market_search(symbol: str):
    if not TWELVE_DATA_KEY:
        raise HTTPException(503, "Twelve Data API key is not configured.")
    params = {"symbol": _clean_symbol(symbol), "apikey": TWELVE_DATA_KEY}
    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.get(f"{TWELVE_DATA_URL}/symbol_search", params=params)
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") == "error":
        raise HTTPException(400, payload.get("message", "Symbol search failed"))
    return payload


@app.post("/api/market/load")
async def market_load(req: LoadRequest):
    global DATA_INFO
    if not TWELVE_DATA_KEY:
        raise HTTPException(503, "Twelve Data API key is not configured.")
    symbol = _clean_symbol(req.symbol)
    interval = req.interval.strip().lower()
    allowed = {
        "1min", "5min", "15min", "30min", "45min",
        "1h", "2h", "4h", "1day", "1week", "1month"
    }
    if interval not in allowed:
        raise HTTPException(400, "Unsupported interval.")
    outputsize = int(req.outputsize)
    params = {
        "symbol": symbol, "interval": interval,
        "outputsize": outputsize, "apikey": TWELVE_DATA_KEY,
        "order": "ASC", "format": "JSON"
    }
    try:
        async with httpx.AsyncClient(timeout=45) as client:
            response = await client.get(f"{TWELVE_DATA_URL}/time_series", params=params)
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Market data provider request failed: {str(exc)}")
    if payload.get("status") == "error" or "values" not in payload:
        raise HTTPException(400, payload.get("message", "No historical data returned."))
    raw_frame = pd.DataFrame(payload["values"])
    try:
        frame = _set_loaded_data(raw_frame, symbol, interval, "Twelve Data")
    except Exception as exc:
        raise HTTPException(400, str(exc))
    DATA_INFO["requested_outputsize"] = outputsize
    return {
        "status": "Historical data loaded",
        **DATA_INFO,
        "data_quality": DATA_QUALITY,
        "history_note": (
            "Actual dates and candle count show the history received. "
            "Five years is not guaranteed; provider plan and symbol availability may limit history."
        )
    }


@app.get("/api/data-quality")
def data_quality():
    if DATA_QUALITY is None:
        raise HTTPException(400, "No data quality report yet. Load historical data or upload a CSV first.")
    return DATA_QUALITY


@app.post("/api/upload")
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Please upload a CSV file.")
    raw = await file.read()
    try:
        raw_frame = pd.read_csv(io.BytesIO(raw))
        frame = _set_loaded_data(raw_frame, file.filename, "CSV", "Uploaded CSV")
    except Exception as exc:
        raise HTTPException(400, f"CSV could not be read: {exc}")
    return {"status": "CSV loaded", **DATA_INFO, "data_quality": DATA_QUALITY}


@app.post("/api/scan")
def scan():
    global REPORT
    _require_data()
    REPORT = run_research(DATA)
    return REPORT


@app.get("/api/research")
def research():
    global REPORT
    _require_data()
    if not REPORT:
        REPORT = run_research(DATA)
    return REPORT


@app.get("/api/ranker")
def ranker():
    _require_data()
    result = REPORT if REPORT else run_research(DATA)
    return {
        "top10": result.get("top10", []),
        "buy_top5": result.get("buy_top5", []),
        "sell_top5": result.get("sell_top5", []),
        "criteria": {
            "minimum_trades": MIN_TRADES, "minimum_accuracy": MIN_ACCURACY,
            "minimum_oos_trades": MIN_OOS_TRADES,
            "minimum_oos_accuracy": MIN_OOS_ACCURACY, "risk_reward": "1:4.0"
        },
        "research_type": "Historical research only"
    }


@app.get("/api/signals")
def signals():
    return {"signals": [], "message": "Live signals are disabled. Historical research only."}


@app.get("/api/report")
def report():
    _require_data()
    if not REPORT:
        raise HTTPException(400, "Run the historical scan first.")
    return REPORT


@app.get("/api/report.csv")
def report_csv():
    _require_data()
    if not REPORT:
        raise HTTPException(400, "Run the historical scan first.")
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Rank", "Setup", "Side", "Tests", "Wins", "Losses", "Accuracy",
        "OOS Tests", "OOS Wins", "OOS Losses", "OOS Accuracy", "Qualified"
    ])
    for item in REPORT.get("top10", []):
        writer.writerow([
            item["rank"], item["setup"], item["side"],
            item["historical_tests"], item["historical_wins"],
            item["historical_losses"], item["historical_accuracy"],
            item["oos_tests"], item["oos_wins"], item["oos_losses"],
            item["oos_accuracy"], item["qualified"]
        ])
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=ai_hunter_top10_report.csv"}
    )


@app.get("/api/report.pdf")
def report_pdf():
    _require_data()
    if not REPORT:
        raise HTTPException(400, "Run the historical scan first.")
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet
    except ImportError:
        raise HTTPException(503, "Add reportlab to requirements.txt for PDF support.")
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("AI HUNTER LAB - Historical Research v5.1.0", styles["Title"]),
        Spacer(1, 10),
        Paragraph("Historical research and educational simulation only. Not a live signal or financial recommendation.", styles["BodyText"]),
        Spacer(1, 10),
        Paragraph(
            f"Candles: {REPORT['data_candles']} | From {REPORT['data_start']} to {REPORT['data_end']}",
            styles["BodyText"]
        ),
        Spacer(1, 12)
    ]
    rows = [["Rank", "Setup", "Side", "Tests", "Wins", "Losses", "OOS tests", "OOS acc."]]
    for item in REPORT.get("top10", []):
        rows.append([
            item["rank"], item["setup"], item["side"], item["historical_tests"],
            item["historical_wins"], item["historical_losses"],
            item["oos_tests"], f"{item['oos_accuracy']}%"
        ])
    table = Table(rows, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))
    story.append(table)
    story.append(Spacer(1, 12))
    for note in REPORT.get("research_notes", []):
        story.extend([Paragraph("• " + note, styles["BodyText"]), Spacer(1, 4)])
    doc.build(story)
    buffer.seek(0)
    return StreamingResponse(
        buffer, media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=ai_hunter_top10_report.pdf"}
    )


# ----------------------------- Paper simulation only -----------------------------

@app.post("/api/paper-trades")
def create_paper_trade(req: PaperTradeRequest):
    symbol = _clean_symbol(req.symbol)
    side = req.side.strip().upper()
    if side not in ("BUY", "SELL"):
        raise HTTPException(400, "Side must be BUY or SELL.")
    values = [req.entry, req.stop_loss, req.target, req.quantity]
    if not all(math.isfinite(float(v)) for v in values):
        raise HTTPException(400, "Values must be finite numbers.")
    valid = (
        req.stop_loss < req.entry < req.target
        if side == "BUY"
        else req.target < req.entry < req.stop_loss
    )
    if not valid:
        raise HTTPException(400, "Invalid simulated price order.")
    created_at = datetime.now(timezone.utc).isoformat()
    with get_db() as db:
        cursor = db.execute("""
            INSERT INTO paper_trades (
                symbol, side, entry, stop_loss, target, quantity,
                status, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
        """, (symbol, side, float(req.entry), float(req.stop_loss),
              float(req.target), float(req.quantity), req.notes, created_at))
        trade_id = cursor.lastrowid
        db.commit()
        row = db.execute("SELECT * FROM paper_trades WHERE id = ?", (trade_id,)).fetchone()
    return {"status": "Simulated record saved", "mode": "SIMULATION ONLY", "trade": trade_to_dict(row)}


@app.get("/api/paper-trades")
def get_paper_trades():
    with get_db() as db:
        rows = db.execute("SELECT * FROM paper_trades ORDER BY id DESC").fetchall()
    trades = [trade_to_dict(row) for row in rows]
    total = len(trades)
    wins = sum(t["status"] == "WIN" for t in trades)
    losses = sum(t["status"] == "LOSS" for t in trades)
    opened = sum(t["status"] == "OPEN" for t in trades)
    breakeven = sum(t["status"] == "BREAKEVEN" for t in trades)
    completed = wins + losses + breakeven
    win_rate = round(wins/completed*100, 2) if completed else 0
    pnl = sum(float(t["pnl"] or 0) for t in trades if t["status"] in ("WIN", "LOSS", "BREAKEVEN"))
    return {
        "mode": "EDUCATIONAL PAPER SIMULATION ONLY",
        "total_trades": total, "wins": wins, "losses": losses,
        "breakeven": breakeven, "open_trades": opened,
        "completed_trades": completed, "win_rate_percent": win_rate,
        "simulated_total_pnl": round(pnl, 6), "trades": trades
    }


@app.post("/api/paper-trades/{trade_id}/close")
def close_paper_trade(trade_id: int, req: PaperTradeCloseRequest):
    if not math.isfinite(float(req.exit_price)) or req.exit_price <= 0:
        raise HTTPException(400, "Invalid exit price.")
    with get_db() as db:
        row = db.execute("SELECT * FROM paper_trades WHERE id = ?", (trade_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Paper record not found.")
        if row["status"] != "OPEN":
            raise HTTPException(400, "Record is already closed.")
        pnl = (
            (float(req.exit_price)-float(row["entry"])) * float(row["quantity"])
            if row["side"] == "BUY"
            else (float(row["entry"])-float(req.exit_price)) * float(row["quantity"])
        )
        status_value = "WIN" if pnl > 0 else "LOSS" if pnl < 0 else "BREAKEVEN"
        closed_at = datetime.now(timezone.utc).isoformat()
        db.execute("""
            UPDATE paper_trades SET exit_price=?, pnl=?, status=?,
            close_notes=?, closed_at=? WHERE id=?
        """, (float(req.exit_price), round(pnl, 6), status_value, req.notes, closed_at, trade_id))
        db.commit()
        updated = db.execute("SELECT * FROM paper_trades WHERE id = ?", (trade_id,)).fetchone()
    return {"status": "Simulated record closed", "mode": "SIMULATION ONLY", "trade": trade_to_dict(updated)}


@app.get("/api/paper-trades.csv")
def paper_trades_csv():
    with get_db() as db:
        rows = db.execute("SELECT * FROM paper_trades ORDER BY id DESC").fetchall()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "ID", "Symbol", "Side", "Entry", "Stop Loss", "Target", "Quantity",
        "Exit Price", "Simulated P/L", "Status", "Notes", "Created At", "Closed At"
    ])
    for row in rows:
        item = trade_to_dict(row)
        writer.writerow([
            item["id"], item["symbol"], item["side"], item["entry"],
            item["stop_loss"], item["target"], item["quantity"],
            item["exit_price"], item["pnl"], item["status"], item["notes"],
            item["created_at"], item["closed_at"]
        ])
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=ai_hunter_paper_records.csv"}
    )


@app.get("/api/paper-trades/{trade_id}")
def get_paper_trade(trade_id: int):
    with get_db() as db:
        row = db.execute("SELECT * FROM paper_trades WHERE id = ?", (trade_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Paper record not found.")
    return {"mode": "SIMULATION ONLY", "trade": trade_to_dict(row)}


# ----------------------------- Static files -----------------------------

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
