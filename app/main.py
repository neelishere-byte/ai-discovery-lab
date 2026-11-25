import asyncio
import time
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

# AI HUNTER LAB v6.1.0
# Historical research and educational paper simulation only.
# No live signals, broker connection, or real-money execution.

app = FastAPI(title="AI HUNTER LAB", version="6.1.0")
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
WALK_FORWARD_FOLDS = 3

TWELVE_DATA_KEY = os.getenv("TWELVE_DATA_API_KEY", "").strip()
TWELVE_DATA_URL = "https://api.twelvedata.com"
# News feed cache and rate-limit protection
NEWS_CACHE = None
NEWS_CACHE_TIME = 0
NEWS_RETRY_AFTER = 0
NEWS_LOCK = asyncio.Lock()

NEWS_CACHE_TTL = 600
NEWS_STALE_TTL = 86400
NEWS_ERROR_COOLDOWN = 60

class LoadRequest(BaseModel):
    symbol: str = "XAU/USD"
    interval: str = "1day"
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
    db = sqlite3.connect(DB_PATH, timeout=20)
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


# ----------------------------- Data preparation -----------------------------

def _clean_symbol(symbol: str) -> str:
    symbol = (symbol or "").strip().upper()
    if not symbol or len(symbol) > 40:
        raise HTTPException(400, "Invalid symbol.")
    return symbol


def _standardize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.copy()
    x.columns = [str(c).strip().lower() for c in x.columns]
    return x.rename(columns={"datetime": "date", "timestamp": "date", "time": "date"})


def _inspect_raw_data(frame: pd.DataFrame, interval: str) -> dict[str, Any]:
    raw = _standardize_columns(frame)
    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError("Required columns missing: " + ", ".join(missing))
    rows = len(raw)
    dates = (pd.to_datetime(raw["date"], errors="coerce", utc=True)
             if "date" in raw.columns else pd.Series(range(rows), index=raw.index))
    bad_dates = int(dates.isna().sum()) if "date" in raw.columns else 0
    duplicates = int(dates.duplicated(keep="first").sum())
    numeric = raw[required].apply(pd.to_numeric, errors="coerce")
    bad_numeric = int(numeric.isna().any(axis=1).sum())
    valid = numeric.dropna()
    invalid = ((valid.high < valid.low) | (valid.high < valid.open) |
               (valid.high < valid.close) | (valid.low > valid.open) |
               (valid.low > valid.close))
    invalid_count = int(invalid.sum())
    gaps = 0
    if interval == "1day" and "date" in raw.columns:
        unique_dates = pd.to_datetime(dates.dropna().unique(), utc=True)
        if len(unique_dates) > 1:
            gaps = int((pd.Series(unique_dates).sort_values().diff()
                        .dt.total_seconds().dropna() > 4 * 86400).sum())
    issues = bad_numeric + bad_dates + duplicates + invalid_count
    status = "NO DATA" if rows == 0 else "GOOD" if issues == 0 else (
        "REVIEW" if issues / max(rows, 1) <= 0.02 else "POOR")
    return {
        "status": status, "raw_rows": rows,
        "missing_or_non_numeric_ohlc_rows": bad_numeric,
        "invalid_date_rows": bad_dates, "duplicate_timestamp_rows": duplicates,
        "invalid_ohlc_rows": invalid_count, "large_date_gaps_over_4_days": gaps,
        "large_gap_check": "Daily interval only; weekends and holidays are normal."
            if interval == "1day" else "Not assessed for this interval.",
        "cleaned_candles": max(0, rows - bad_numeric - bad_dates - duplicates - invalid_count),
        "note": "Data structure quality only; it does not measure strategy performance."
    }


def _normalize_ohlc(frame: pd.DataFrame) -> pd.DataFrame:
    x = _standardize_columns(frame)
    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in x.columns]
    if missing:
        raise ValueError("Data must contain Open, High, Low and Close.")
    x["date"] = (pd.to_datetime(x["date"], errors="coerce", utc=True)
                 if "date" in x.columns else range(len(x)))
    for col in required:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    if "volume" in x.columns:
        x["volume"] = pd.to_numeric(x["volume"], errors="coerce")
    x = x.dropna(subset=required + ["date"]).sort_values("date")
    x = x.drop_duplicates("date").reset_index(drop=True)
    if len(x) < 60:
        raise ValueError("At least 60 valid candles are required.")
    invalid = ((x.high < x.low) | (x.high < x.open) | (x.high < x.close) |
               (x.low > x.open) | (x.low > x.close))
    if invalid.any():
        raise ValueError(f"{int(invalid.sum())} invalid OHLC row(s).")
    return x


def _date_span_days(start, end) -> float:
    if isinstance(start, (int, float)) and isinstance(end, (int, float)):
        return max(0.0, float(end) - float(start))
    return max(0.0, (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() / 86400)


def _set_loaded_data(raw_frame: pd.DataFrame, symbol: str, interval: str, source: str):
    global DATA, REPORT, DATA_INFO, DATA_QUALITY
    quality = _inspect_raw_data(raw_frame, interval)
    cleaned = _normalize_ohlc(raw_frame)
    start, end = cleaned.iloc[0].date, cleaned.iloc[-1].date
    span = _date_span_days(start, end)
    DATA = cleaned
    REPORT = {}
    DATA_QUALITY = quality
    DATA_INFO = {
        "symbol": symbol, "interval": interval, "source": source,
        "candles": len(cleaned), "start": str(start), "end": str(end),
        "calendar_days_covered": round(span, 1),
        "approx_calendar_years": round(span / 365.25, 2)
            if not isinstance(start, (int, float)) else None,
        "requested_outputsize": None
    }
    DATA_QUALITY.update({"cleaned_candles": len(cleaned), "start": str(start), "end": str(end)})
    return cleaned


# ----------------------------- Research engine -----------------------------

PATTERNS = [
    ("Bullish Engulfing", "BUY"), ("Bearish Engulfing", "SELL"),
    ("Hammer + Confirmation", "BUY"), ("Shooting Star + Confirmation", "SELL"),
    ("Bullish Breakout + Retest", "BUY"), ("Bearish Breakdown + Retest", "SELL"),
    ("Double Bottom", "BUY"), ("Double Top", "SELL"),
    ("Inverse Head & Shoulders", "BUY"), ("Head & Shoulders", "SELL")
]


def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    prev = x.close.shift(1)
    tr = pd.concat([x.high - x.low, (x.high - prev).abs(),
                    (x.low - prev).abs()], axis=1).max(axis=1)
    x["atr"] = tr.rolling(14, min_periods=14).mean()
    x["ma20"] = x.close.rolling(20, min_periods=20).mean()
    x["ma50"] = x.close.rolling(50, min_periods=50).mean()
    delta = x.close.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=14).mean()
    rs = gain / loss.replace(0, float("nan"))
    x["rsi"] = 100 - 100 / (1 + rs)
    return x


def _pivot_points(values, left=2, right=2, kind="low"):
    found = []
    arr = [float(v) for v in values]
    for p in range(left, len(arr) - right):
        window = arr[p-left:p+right+1]
        if kind == "low" and arr[p] == min(window) and window.count(arr[p]) == 1:
            found.append((p, arr[p]))
        elif kind == "high" and arr[p] == max(window) and window.count(arr[p]) == 1:
            found.append((p, arr[p]))
    return found


def _detect_events(df):
    events = []
    for i in range(51, len(df) - 1):
        cur, prev = df.iloc[i], df.iloc[i-1]
        o, h, l, c = map(float, (cur.open, cur.high, cur.low, cur.close))
        po, ph, pl, pc = map(float, (prev.open, prev.high, prev.low, prev.close))
        atr = cur.atr
        if pd.isna(atr) or not math.isfinite(float(atr)) or float(atr) <= 0:
            continue
        body, rng = abs(c-o), max(h-l, 1e-12)
        lower, upper = min(o, c)-l, h-max(o, c)

        def add(name, side):
            events.append({"setup": name, "side": side, "index": i})

        if pc < po and c > o and o <= pc and c >= po:
            add("Bullish Engulfing", "BUY")
        if pc > po and c < o and o >= pc and c <= po:
            add("Bearish Engulfing", "SELL")
        if lower >= max(body*2, rng*0.35) and upper <= rng*0.25:
            add("Hammer + Confirmation", "BUY")
        if upper >= max(body*2, rng*0.35) and lower <= rng*0.25:
            add("Shooting Star + Confirmation", "SELL")

        prior_high = float(df.high.iloc[i-20:i-2].max())
        prior_low = float(df.low.iloc[i-20:i-2].min())
        if pc > prior_high and l <= prior_high and c > prior_high:
            add("Bullish Breakout + Retest", "BUY")
        if pc < prior_low and h >= prior_low and c < prior_low:
            add("Bearish Breakdown + Retest", "SELL")

        lows = df.low.iloc[i-14:i-1].astype(float).tolist()
        lp = _pivot_points(lows, 2, 2, "low")
        if len(lp) >= 2:
            (p1, v1), (p2, v2) = lp[-2:]
            if p2-p1 >= 3 and abs(v1-v2) <= float(atr)*0.45 and c > pc:
                add("Double Bottom", "BUY")
        highs = df.high.iloc[i-14:i-1].astype(float).tolist()
        hp = _pivot_points(highs, 2, 2, "high")
        if len(hp) >= 2:
            (p1, v1), (p2, v2) = hp[-2:]
            if p2-p1 >= 3 and abs(v1-v2) <= float(atr)*0.45 and c < pc:
                add("Double Top", "SELL")

        high_window = df.high.iloc[i-18:i+1].astype(float).tolist()
        high_pivots = _pivot_points(high_window, 2, 2, "high")
        if len(high_pivots) >= 3:
            (a, va), (b, vb), (d, vd) = high_pivots[-3:]
            if a < b < d and vb > va and vb > vd and abs(va-vd) <= float(atr) and c < pc:
                add("Head & Shoulders", "SELL")
        low_window = df.low.iloc[i-18:i+1].astype(float).tolist()
        low_pivots = _pivot_points(low_window, 2, 2, "low")
        if len(low_pivots) >= 3:
            (a, va), (b, vb), (d, vd) = low_pivots[-3:]
            if a < b < d and vb < va and vb < vd and abs(va-vd) <= float(atr) and c > pc:
                add("Inverse Head & Shoulders", "BUY")

    unique = {(e["setup"], e["side"], e["index"]): e for e in events}
    return list(unique.values())


def _confirmation(df, event, segment_end):
    i = event["index"]
    if i + 1 >= len(df) or i + 1 >= segment_end:
        return False, "Confirmation candle outside test segment"
    signal, confirm = df.iloc[i], df.iloc[i+1]
    passed = (float(confirm.close) > float(signal.high) if event["side"] == "BUY"
              else float(confirm.close) < float(signal.low))
    return (True, "Confirmed") if passed else (False, "Confirmation not met")


def _test_event(df, event, segment_start, segment_end):
    i = event["index"]
    ok, reason = _confirmation(df, event, segment_end)
    if not ok:
        return None, reason
    entry_i = i + 2
    exit_end = entry_i + HORIZON
    if entry_i < segment_start:
        return None, "Entry outside test segment"
    if exit_end > segment_end:
        return None, "Insufficient candles in test segment"
    atr, entry = float(df.iloc[i].atr), float(df.iloc[entry_i].open)
    if not math.isfinite(atr) or atr <= 0 or not math.isfinite(entry) or entry <= 0:
        return None, "Invalid ATR or entry"
    if event["side"] == "BUY":
        stop, target = entry-atr, entry+RR*atr
    else:
        stop, target = entry+atr, entry-RR*atr
    for _, candle in df.iloc[entry_i:exit_end].iterrows():
        high, low = float(candle.high), float(candle.low)
        if event["side"] == "BUY":
            hit_stop, hit_target = low <= stop, high >= target
        else:
            hit_stop, hit_target = high >= stop, low <= target
        if hit_stop and hit_target:
            return False, "Both levels touched; conservatively counted as loss"
        if hit_stop:
            return False, "Stop reached"
        if hit_target:
            return True, "Target reached"
    return False, "Neither level reached within horizon"


def _stats(df, events, start, end, setup, side):
    tested = wins = losses = 0
    rejected = {}
    next_available = start
    overlap_skipped = 0
    selected = sorted((e for e in events if e["setup"] == setup and e["side"] == side
                       and start <= e["index"] < end), key=lambda e: e["index"])
    for event in selected:
        ok, reason = _confirmation(df, event, end)
        if not ok:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        entry_i = event["index"] + 2
        exit_end = entry_i + HORIZON
        if entry_i < next_available:
            overlap_skipped += 1
            continue
        result, reason = _test_event(df, event, start, end)
        if result is None:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        tested += 1
        next_available = exit_end
        if result:
            wins += 1
        else:
            losses += 1
    return {
        "trades_tested": tested, "wins": wins, "losses": losses,
        "accuracy": round(wins/tested*100, 2) if tested else 0.0,
        "overlapping_events_skipped": overlap_skipped,
        "rejection_reasons": rejected
    }


def _wilson_interval(wins: int, total: int, z: float = 1.96):
    if total <= 0:
        return None
    p, z2 = wins/total, z*z
    denom = 1 + z2/total
    center = (p + z2/(2*total))/denom
    margin = z*math.sqrt(p*(1-p)/total + z2/(4*total*total))/denom
    return {"lower_percent": round(max(0, center-margin)*100, 2),
            "upper_percent": round(min(1, center+margin)*100, 2),
            "confidence_level": "95%", "method": "Wilson score interval"}


def _aggregate_oos(results):
    total = sum(r["out_of_sample"]["trades_tested"] for r in results)
    wins = sum(r["out_of_sample"]["wins"] for r in results)
    losses = sum(r["out_of_sample"]["losses"] for r in results)
    return {
        "pattern_event_tests": total, "wins": wins, "losses": losses,
        "accuracy": round(wins/total*100, 2) if total else 0.0,
        "confidence_interval": _wilson_interval(wins, total),
        "sample_size_warning": "Small aggregate sample; percentages are uncertain."
            if total < 30 else "Patterns can overlap; observations are not independent.",
        "note": "Counts are summed across patterns and may overlap."
    }


def _walk_forward(df, events):
    # Three chronological test windows. Each window is evaluated only within
    # its own boundaries; this is a diagnostic, not proof of future performance.
    n = len(df)
    first_test = int(n * 0.40)
    remaining = n - first_test
    fold_size = max(1, remaining // WALK_FORWARD_FOLDS)
    folds = []
    for k in range(WALK_FORWARD_FOLDS):
        start = first_test + k * fold_size
        end = n if k == WALK_FORWARD_FOLDS - 1 else min(n, start + fold_size)
        if end - start < HORIZON + 3:
            continue
        wins = losses = tests = 0
        for setup, side in PATTERNS:
            stat = _stats(df, events, start, end, setup, side)
            tests += stat["trades_tested"]
            wins += stat["wins"]
            losses += stat["losses"]
        folds.append({
            "fold": k+1, "test_start": str(df.iloc[start].date),
            "test_end": str(df.iloc[end-1].date),
            "test_candles": end-start, "tests": tests, "wins": wins,
            "losses": losses,
            "accuracy": round(wins/tests*100, 2) if tests else 0.0
        })
    total = sum(f["tests"] for f in folds)
    wins = sum(f["wins"] for f in folds)
    return {
        "method": "Expanding chronological research with separate later test windows",
        "folds": folds, "total_tests": total, "total_wins": wins,
        "total_losses": sum(f["losses"] for f in folds),
        "combined_accuracy": round(wins/total*100, 2) if total else 0.0,
        "warning": "Exploratory historical diagnostic only; costs and market impact are excluded."
    }


def run_research(source_df):
    df = _add_indicators(source_df).reset_index(drop=True)
    events = _detect_events(df)
    split = int(len(df)*(1-OOS_FRACTION))
    split = max(50, min(split, len(df)-HORIZON-3))
    if len(df)-split < HORIZON+3 or split <= 50:
        raise ValueError("Not enough candles for chronological testing. Load more data.")

    results = []
    for setup, side in PATTERNS:
        full = _stats(df, events, 50, len(df), setup, side)
        ins = _stats(df, events, 50, split, setup, side)
        oos = _stats(df, events, split, len(df), setup, side)
        qualified = (full["trades_tested"] >= MIN_TRADES and
                     full["accuracy"] >= MIN_ACCURACY and
                     oos["trades_tested"] >= MIN_OOS_TRADES and
                     oos["accuracy"] >= MIN_OOS_ACCURACY)
        results.append({
            "setup": setup, "side": side, **full,
            "in_sample": ins, "out_of_sample": oos,
            "out_of_sample_confidence_interval": _wilson_interval(oos["wins"], oos["trades_tested"]),
            "out_of_sample_sample_warning": (
                "No OOS observations." if oos["trades_tested"] == 0 else
                "Small OOS sample; highly uncertain." if oos["trades_tested"] < MIN_OOS_TRADES else
                "Historical estimate only; independent replication is needed."
            ),
            "qualified": qualified,
            "status": "QUALIFIED FOR FURTHER HISTORICAL REVIEW" if qualified
                else "NOT QUALIFIED - MORE EVIDENCE NEEDED"
        })

    ranked = sorted(results, key=lambda r: (
        r["out_of_sample"]["accuracy"], r["out_of_sample"]["trades_tested"],
        r["accuracy"], r["trades_tested"]), reverse=True)
    top10 = []
    for rank, item in enumerate(ranked, 1):
        top10.append({
            "rank": rank, "setup": item["setup"], "side": item["side"],
            "historical_tests": item["trades_tested"], "historical_wins": item["wins"],
            "historical_losses": item["losses"], "historical_accuracy": item["accuracy"],
            "oos_tests": item["out_of_sample"]["trades_tested"],
            "oos_wins": item["out_of_sample"]["wins"],
            "oos_losses": item["out_of_sample"]["losses"],
            "oos_accuracy": item["out_of_sample"]["accuracy"],
            "qualified": item["qualified"], "status": item["status"]
        })
    summary = _aggregate_oos(results)
    return {
        "version": "6.1.0",
        "research_type": "Historical research and educational simulation only",
        "data_candles": len(df), "data_start": str(df.iloc[0].date),
        "data_end": str(df.iloc[-1].date), "data_quality": DATA_QUALITY,
        "split_index": split, "in_sample_candles": split,
        "out_of_sample_candles": len(df)-split,
        "risk_reward_assumption": "1:4.0", "risk_reward_value": RR,
        "holding_horizon_candles": HORIZON,
        "minimum_trades": MIN_TRADES, "minimum_accuracy": MIN_ACCURACY,
        "minimum_oos_trades": MIN_OOS_TRADES,
        "minimum_oos_accuracy": MIN_OOS_ACCURACY,
        "out_of_sample_summary": summary,
        "out_of_sample_trades": summary["pattern_event_tests"],
        "out_of_sample_accuracy": summary["accuracy"],
        "walk_forward": _walk_forward(df, events),
        "validation_diagnostics": {
            "method": "Chronological holdout plus three later test windows",
            "split_fraction": OOS_FRACTION, "in_sample_candles": split,
            "out_of_sample_candles": len(df)-split,
            "out_of_sample_pattern_tests": summary["pattern_event_tests"],
            "minimum_oos_tests_for_qualification": MIN_OOS_TRADES,
            "oos_sample_adequate": summary["pattern_event_tests"] >= 30,
            "confidence_interval": summary["confidence_interval"],
            "interpretation": "Exploratory only; no claim of predictive reliability."
        },
        "top10": top10,
        "buy_top5": [x for x in top10 if x["side"] == "BUY"][:5],
        "sell_top5": [x for x in top10 if x["side"] == "SELL"][:5],
        "all_setups": results,
        "research_notes": [
            "Historical research and educational simulation only; not trading advice.",
            "This simplified pattern screen is not a validated strategy.",
            "Entry is assumed at the open of the candle after confirmation.",
            "Confirmation requires a close beyond the setup candle high or low.",
            "Same-pattern holding windows do not overlap within each test segment.",
            "Different pattern types can overlap; aggregate counts are not independent.",
            "If stop and target are both touched in one candle, it is counted as a loss.",
            "If neither level is reached within the holding horizon, it is counted as a loss.",
            "Risk/reward assumption is 1:4 using setup-candle ATR, before costs.",
            "Spread, commissions, slippage, gaps and liquidity are excluded.",
            "Walk-forward windows are historical diagnostics, not a forecast.",
            "A 95% Wilson interval describes sampling uncertainty, not future outcomes.",
            "Historical performance does not predict future results.",
            "No live signals, broker connection, or real-money execution."
        ]
    }


# ----------------------------- API helpers and routes -----------------------------

def _require_data():
    if DATA is None or len(DATA) == 0:
        raise HTTPException(400, "No historical data loaded. Load data or upload CSV first.")


@app.get("/", response_class=HTMLResponse)
def home():
    path = os.path.join(STATIC_DIR, "index.html")
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return "<html><body><h2>AI HUNTER LAB v6.1.0</h2><p>Dashboard file not found.</p></body></html>"


@app.get("/api/status")
def status():
    return {
        "app": "AI HUNTER LAB", "version": "6.1.0",
        "research_engine": "6.1.0",
        "research_method": "Chronological holdout plus walk-forward diagnostics",
        "data_loaded": DATA is not None,
        "data_candles": len(DATA) if DATA is not None else 0,
        "data_info": DATA_INFO, "data_quality_available": DATA_QUALITY is not None,
        "data_quality": DATA_QUALITY, "research_available": bool(REPORT),
        "paper_trading_available": True, "paper_trading_mode": "SIMULATION ONLY",
        "broker_connected": False
    }


@app.get("/api/market/search")
async def market_search(symbol: str):
    if not TWELVE_DATA_KEY:
        raise HTTPException(503, "Twelve Data API key is not configured.")
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.get(f"{TWELVE_DATA_URL}/symbol_search",
                params={"symbol": _clean_symbol(symbol), "apikey": TWELVE_DATA_KEY})
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Market data provider request failed: {exc}")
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
    allowed = {"1min", "5min", "15min", "30min", "45min", "1h", "2h",
               "4h", "1day", "1week", "1month"}
    if interval not in allowed:
        raise HTTPException(400, "Unsupported interval.")
    params = {"symbol": symbol, "interval": interval,
              "outputsize": int(req.outputsize), "apikey": TWELVE_DATA_KEY,
              "order": "ASC", "format": "JSON"}
    try:
        async with httpx.AsyncClient(timeout=45) as client:
            response = await client.get(f"{TWELVE_DATA_URL}/time_series", params=params)
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Market data provider request failed: {exc}")
    if payload.get("status") == "error" or "values" not in payload:
        raise HTTPException(400, payload.get("message", "No historical data returned."))
    try:
        _set_loaded_data(pd.DataFrame(payload["values"]), symbol, interval, "Twelve Data")
    except Exception as exc:
        raise HTTPException(400, str(exc))
    DATA_INFO["requested_outputsize"] = int(req.outputsize)
    return {"status": "Historical data loaded", **DATA_INFO,
            "data_quality": DATA_QUALITY,
            "history_note": "Actual dates and candle count show the history received; provider limits may restrict history."}


@app.get("/api/news")
async def news_feed(query: str = "gold OR XAUUSD OR \"Federal Reserve\" OR inflation"):
    global NEWS_CACHE, NEWS_CACHE_TIME, NEWS_RETRY_AFTER

    clean_query = (query or "").strip()[:180]
    if not clean_query:
        clean_query = "gold OR XAUUSD OR \"Federal Reserve\" OR inflation"

    now = time.time()

    def unavailable(reason):
        if NEWS_CACHE and NEWS_CACHE.get("query") == clean_query:
            if now - NEWS_CACHE_TIME <= NEWS_STALE_TTL:
                result = dict(NEWS_CACHE)
                result["status"] = "Showing cached news"
                result["cache"] = "STALE"
                result["provider_error"] = reason
                return result

        return {
            "status": "News temporarily unavailable",
            "provider": "GDELT public news database",
            "query": clean_query,
            "timespan": "Last 7 days",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "count": 0,
            "headlines": [],
            "cache": "EMPTY",
            "provider_error": reason,
            "notice": "News provider temporarily unavailable. Other modules remain available."
        }

    if (NEWS_CACHE
            and NEWS_CACHE.get("query") == clean_query
            and now - NEWS_CACHE_TIME < NEWS_CACHE_TTL):
        result = dict(NEWS_CACHE)
        result["cache"] = "FRESH"
        return result

    if now < NEWS_RETRY_AFTER:
        return unavailable("Provider cooldown active")

    async with NEWS_LOCK:
        now = time.time()

        if (NEWS_CACHE
                and NEWS_CACHE.get("query") == clean_query
                and now - NEWS_CACHE_TIME < NEWS_CACHE_TTL):
            result = dict(NEWS_CACHE)
            result["cache"] = "FRESH"
            return result

        if now < NEWS_RETRY_AFTER:
            return unavailable("Provider cooldown active")

        params = {
            "query": clean_query,
            "mode": "ArtList",
            "format": "json",
            "maxrecords": 10,
            "timespan": "7d",
            "sort": "HybridRel"
        }

        try:
            async with httpx.AsyncClient(
                timeout=12,
                follow_redirects=True
            ) as client:

                response = await client.get(
                    "https://api.gdeltproject.org/api/v2/doc/doc",
                    params=params
                )

                if response.status_code == 429:
                    retry = response.headers.get("Retry-After", "300")
                    try:
                        delay = min(max(int(retry), 60), 900)
                    except ValueError:
                        delay = 300

                    NEWS_RETRY_AFTER = time.time() + delay
                    return unavailable("GDELT rate limit: HTTP 429")

                response.raise_for_status()
                if not response.text.strip():
                    raise ValueError("GDELT returned an empty response")
                    
                    try:
                        payload = response.json()
                    except ValueError:
                        raise ValueError(
                            f"GDELT returned invalid JSON: {response.text[:200]}"
                        )

            if not isinstance(payload, dict):
                raise ValueError("Invalid news response")

            articles = payload.get("articles", [])

            positive_words = {
                "rise", "rises", "rising", "gain", "gains",
                "surge", "surges", "eases", "easing", "cuts", "cut"
            }

            negative_words = {
                "fall", "falls", "falling", "drop", "drops",
                "decline", "declines", "slump", "slumps",
                "crisis", "war", "sanction", "sanctions"
            }

            headlines = []

            for item in articles[:10]:
                title = str(item.get("title") or "").strip()

                if not title:
                    continue

                low = title.lower()
                pos = sum(word in low for word in positive_words)
                neg = sum(word in low for word in negative_words)

                tone = (
                    "Positive wording" if pos > neg else
                    "Negative wording" if neg > pos else
                    "Neutral / mixed wording"

@app.get("/api/news")
async def news_feed(query: str = "gold OR XAUUSD OR \"Federal Reserve\" OR inflation"):
    global NEWS_CACHE, NEWS_CACHE_TIME, NEWS_RETRY_AFTER

    default_query = 'gold OR XAUUSD OR "Federal Reserve" OR inflation'
    clean_query = (query or "").strip()[:180] or default_query

    def unavailable(reason):
        current_time = time.time()

        if NEWS_CACHE and NEWS_CACHE.get("query") == clean_query:
            if current_time - NEWS_CACHE_TIME <= NEWS_STALE_TTL:
                result = dict(NEWS_CACHE)
                result["status"] = "Showing cached news"
                result["cache"] = "STALE"
                result["provider_error"] = reason
                return result

        return {
            "status": "News temporarily unavailable",
            "provider": "GDELT public news database",
            "query": clean_query,
            "timespan": "Last 7 days",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "count": 0,
            "headlines": [],
            "cache": "EMPTY",
            "provider_error": reason,
            "notice": (
                "News provider temporarily unavailable. "
                "Other modules remain available."
            )
        }

    now = time.time()

    if (
        NEWS_CACHE
        and NEWS_CACHE.get("query") == clean_query
        and now - NEWS_CACHE_TIME < NEWS_CACHE_TTL
    ):
        result = dict(NEWS_CACHE)
        result["cache"] = "FRESH"
        return result

    if now < NEWS_RETRY_AFTER:
        return unavailable("Provider cooldown active")

    async with NEWS_LOCK:
        now = time.time()

        if (
            NEWS_CACHE
            and NEWS_CACHE.get("query") == clean_query
            and now - NEWS_CACHE_TIME < NEWS_CACHE_TTL
        ):
            result = dict(NEWS_CACHE)
            result["cache"] = "FRESH"
            return result

        if now < NEWS_RETRY_AFTER:
            return unavailable("Provider cooldown active")

        params = {
            "query": clean_query,
            "mode": "ArtList",
            "format": "json",
            "maxrecords": 10,
            "timespan": "7d",
            "sort": "HybridRel"
        }

        try:
            async with httpx.AsyncClient(
                timeout=12,
                follow_redirects=True
            ) as client:
                response = await client.get(
                    "https://api.gdeltproject.org/api/v2/doc/doc",
                    params=params
                )

            if response.status_code == 429:
                retry = response.headers.get("Retry-After", "300")

                try:
                    delay = min(max(int(retry), 60), 900)
                except (TypeError, ValueError):
                    delay = 300

                NEWS_RETRY_AFTER = time.time() + delay
                return unavailable("GDELT rate limit: HTTP 429")

            response.raise_for_status()

            if not response.text.strip():
                raise ValueError("GDELT returned an empty response")

            try:
                payload = response.json()
            except ValueError:
                raise ValueError(
                    "GDELT returned invalid JSON: "
                    + response.text[:200]
                )

            if not isinstance(payload, dict):
                raise ValueError("Invalid news response")

            articles = payload.get("articles", [])

            if not isinstance(articles, list):
                raise ValueError("Invalid articles format")

            positive_words = {
                "rise", "rises", "rising", "gain", "gains",
                "surge", "surges", "eases", "easing", "cuts", "cut"
            }

            negative_words = {
                "fall", "falls", "falling", "drop", "drops",
                "decline", "declines", "slump", "slumps",
                "crisis", "war", "sanction", "sanctions"
            }

            headlines = []

            for item in articles[:10]:
                if not isinstance(item, dict):
                    continue

                title = str(item.get("title") or "").strip()



@app.get("/api/news")
async def news_feed(query: str = 'gold OR XAUUSD OR "Federal Reserve" OR inflation'):
    global NEWS_CACHE, NEWS_CACHE_TIME, NEWS_RETRY_AFTER

    clean_query = (query or "").strip()[:180]
    if not clean_query:
        clean_query = 'gold OR XAUUSD OR "Federal Reserve" OR inflation'

    def unavailable(reason):
        current_time = time.time()

        if NEWS_CACHE and NEWS_CACHE.get("query") == clean_query:
            if current_time - NEWS_CACHE_TIME <= NEWS_STALE_TTL:
                result = dict(NEWS_CACHE)
                result["status"] = "Showing cached news"
                result["cache"] = "STALE"
                result["provider_error"] = reason
                return result

        return {
            "status": "News temporarily unavailable",
            "provider": "GDELT public news database",
            "query": clean_query,
            "timespan": "Last 7 days",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "count": 0,
            "headlines": [],
            "cache": "EMPTY",
            "provider_error": reason,
            "notice": "News provider temporarily unavailable. Other modules remain available."
        }

    now = time.time()

    # Return fresh cache when available
    if (
        NEWS_CACHE
        and NEWS_CACHE.get("query") == clean_query
        and now - NEWS_CACHE_TIME < NEWS_CACHE_TTL
    ):
        result = dict(NEWS_CACHE)
        result["cache"] = "FRESH"
        return result

    if now < NEWS_RETRY_AFTER:
        return unavailable("Provider cooldown active. Please wait before retrying.")

    async with NEWS_LOCK:
        now = time.time()

        # Check cache again after acquiring lock
        if (
            NEWS_CACHE
            and NEWS_CACHE.get("query") == clean_query
            and now - NEWS_CACHE_TIME < NEWS_CACHE_TTL
        ):
            result = dict(NEWS_CACHE)
            result["cache"] = "FRESH"
            return result

        if now < NEWS_RETRY_AFTER:
            return unavailable("Provider cooldown active. Please wait before retrying.")

        params = {
            "query": clean_query,
            "mode": "ArtList",
            "format": "json",
            "maxrecords": 10,
            "timespan": "7d",
            "sort": "HybridRel"
        }

        try:
            async with httpx.AsyncClient(
                timeout=20,
                follow_redirects=True
            ) as client:
                response = await client.get(
                    "https://api.gdeltproject.org/api/v2/doc/doc",
                    params=params
                )

            # Handle rate limiting separately
            if response.status_code == 429:
                retry = response.headers.get("Retry-After", "300")

                try:
                    delay = min(max(int(retry), 60), 900)
                except (TypeError, ValueError):
                    delay = 300

                NEWS_RETRY_AFTER = time.time() + delay

                return unavailable(
                    f"GDELT rate limit: HTTP 429. Retry after approximately {delay} seconds."
                )

            # Show useful HTTP error details
            if response.status_code >= 400:
                NEWS_RETRY_AFTER = time.time() + NEWS_ERROR_COOLDOWN
                body = response.text[:200].strip()

                return unavailable(
                    f"GDELT HTTP {response.status_code}: {body or 'No response details'}"
                )

            if not response.text.strip():
                raise ValueError("GDELT returned an empty response.")

            try:
                payload = response.json()
            except ValueError:
                raise ValueError(
                    "GDELT returned invalid JSON: " + response.text[:200]
                )

            if not isinstance(payload, dict):
                raise ValueError("GDELT response is not a valid JSON object.")

            articles = payload.get("articles", [])

            if not isinstance(articles, list):
                raise ValueError("GDELT articles field has an invalid format.")

            positive_words = {
                "rise", "rises", "rising", "gain", "gains",
                "surge", "surges", "eases", "easing", "cuts", "cut"
            }

            negative_words = {
                "fall", "falls", "falling", "drop", "drops",
                "decline", "declines", "slump", "slumps",
                "crisis", "war", "sanction", "sanctions"
            }

            headlines = []

            for item in articles[:10]:
                if not isinstance(item, dict):
                    continue

                title = str(item.get("title") or "").strip()

                if not title:
                    continue

                low = title.lower()
                pos = sum(word in low for word in positive_words)
                neg = sum(word in low for word in negative_words)

                tone = (
                    "Positive wording" if pos > neg else
                    "Negative wording" if neg > pos else
                    "Neutral / mixed wording"
                )

                headlines.append({
                    "title": title[:500],
                    "url": str(item.get("url") or ""),
                    "source": str(
                        item.get("domain")
                        or item.get("sourcecountry")
                        or "Unknown source"
                    ),
                    "published": str(
                        item.get("seendate") or "Date not supplied"
                    ),
                    "language": str(item.get("language") or ""),
                    "tone": tone
                })

            result = {
                "status": (
                    "News loaded" if headlines
                    else "No matching headlines returned"
                ),
                "provider": "GDELT public news database",
                "query": clean_query,
                "timespan": "Last 7 days",
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "count": len(headlines),
                "tone_method": (
                    "Experimental keyword check of headline wording only; "
                    "not AI, not market sentiment, and not a forecast."
                ),
                "headlines": headlines,
                "cache": "FRESH",
                "notice": (
                    "Headlines may be incomplete or duplicated. "
                    "Verify original sources."
                )
            }

            NEWS_CACHE = result
            NEWS_CACHE_TIME = time.time()
            NEWS_RETRY_AFTER = 0

            return result

        except httpx.HTTPError as exc:
            NEWS_RETRY_AFTER = time.time() + NEWS_ERROR_COOLDOWN

            return unavailable(
                f"Network error ({type(exc).__name__}): {str(exc) or repr(exc)}"
            )

        except ValueError as exc:
            NEWS_RETRY_AFTER = time.time() + NEWS_ERROR_COOLDOWN

            return unavailable(
                f"News response error: {str(exc)}"
            )

        except Exception as exc:
            NEWS_RETRY_AFTER = time.time() + NEWS_ERROR_COOLDOWN

            return unavailable(
                f"Unexpected news error ({type(exc).__name__}): {str(exc) or repr(exc)}"
            )

@app.get("/api/data-quality")
def data_quality():
    if DATA_QUALITY is None:
        raise HTTPException(400, "No data quality report yet.")
    return DATA_QUALITY


@app.post("/api/upload")
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Please upload a CSV file.")
    raw = await file.read()
    try:
        _set_loaded_data(pd.read_csv(io.BytesIO(raw)), file.filename, "CSV", "Uploaded CSV")
    except Exception as exc:
        raise HTTPException(400, f"CSV could not be read: {exc}")
    return {"status": "CSV loaded", **DATA_INFO, "data_quality": DATA_QUALITY}


@app.post("/api/scan")
def scan():
    global REPORT
    _require_data()
    try:
        REPORT = run_research(DATA)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return REPORT


@app.get("/api/research")
def research():
    global REPORT
    _require_data()
    if not REPORT:
        try:
            REPORT = run_research(DATA)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
    return REPORT


@app.get("/api/ranker")
def ranker():
    _require_data()
    result = REPORT if REPORT else run_research(DATA)
    return {"top10": result.get("top10", []),
            "buy_top5": result.get("buy_top5", []),
            "sell_top5": result.get("sell_top5", []),
            "criteria": {"minimum_trades": MIN_TRADES,
                         "minimum_accuracy": MIN_ACCURACY,
                         "minimum_oos_trades": MIN_OOS_TRADES,
                         "minimum_oos_accuracy": MIN_OOS_ACCURACY,
                         "risk_reward": "1:4.0"},
            "research_type": "Historical research only"}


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
    writer.writerow(["Rank", "Setup", "Side", "Tests", "Wins", "Losses",
                     "Accuracy", "OOS Tests", "OOS Wins", "OOS Losses",
                     "OOS Accuracy", "Qualified"])
    for item in REPORT.get("top10", []):
        writer.writerow([item["rank"], item["setup"], item["side"],
                         item["historical_tests"], item["historical_wins"],
                         item["historical_losses"], item["historical_accuracy"],
                         item["oos_tests"], item["oos_wins"], item["oos_losses"],
                         item["oos_accuracy"], item["qualified"]])
    output.seek(0)
    return StreamingResponse(iter([output.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=ai_hunter_top10_report.csv"})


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
    story = [Paragraph("AI HUNTER LAB - Historical Research v6.1.0", styles["Title"]),
             Spacer(1, 10),
             Paragraph("Historical educational simulation only. Not a financial recommendation.", styles["BodyText"]),
             Spacer(1, 10),
             Paragraph(f"Candles: {REPORT['data_candles']} | From {REPORT['data_start']} to {REPORT['data_end']}", styles["BodyText"]),
             Spacer(1, 12)]
    rows = [["Rank", "Setup", "Side", "Tests", "Wins", "Losses", "OOS tests", "OOS acc."]]
    for item in REPORT.get("top10", []):
        rows.append([item["rank"], item["setup"], item["side"],
                     item["historical_tests"], item["historical_wins"],
                     item["historical_losses"], item["oos_tests"],
                     f"{item['oos_accuracy']}%"])
    table = Table(rows, repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                               ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                               ("FONTSIZE", (0, 0), (-1, -1), 7),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story.extend([table, Spacer(1, 12)])
    for note in REPORT.get("research_notes", []):
        story.extend([Paragraph("• " + note, styles["BodyText"]), Spacer(1, 4)])
    doc.build(story)
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=ai_hunter_top10_report.pdf"})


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
    valid = (req.stop_loss < req.entry < req.target if side == "BUY"
             else req.target < req.entry < req.stop_loss)
    if not valid:
        raise HTTPException(400, "Invalid simulated price order.")
    created = datetime.now(timezone.utc).isoformat()
    with get_db() as db:
        cur = db.execute("""INSERT INTO paper_trades
            (symbol, side, entry, stop_loss, target, quantity, status, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)""",
            (symbol, side, float(req.entry), float(req.stop_loss),
             float(req.target), float(req.quantity), req.notes, created))
        trade_id = cur.lastrowid
        db.commit()
        row = db.execute("SELECT * FROM paper_trades WHERE id=?", (trade_id,)).fetchone()
    return {"status": "Simulated record saved", "mode": "SIMULATION ONLY",
            "trade": trade_to_dict(row)}


@app.get("/api/paper-trades")
def get_paper_trades():
    with get_db() as db:
        rows = db.execute("SELECT * FROM paper_trades ORDER BY id DESC").fetchall()
    trades = [trade_to_dict(row) for row in rows]
    wins = sum(t["status"] == "WIN" for t in trades)
    losses = sum(t["status"] == "LOSS" for t in trades)
    opened = sum(t["status"] == "OPEN" for t in trades)
    breakeven = sum(t["status"] == "BREAKEVEN" for t in trades)
    completed = wins + losses + breakeven
    pnl = sum(float(t["pnl"] or 0) for t in trades
              if t["status"] in ("WIN", "LOSS", "BREAKEVEN"))
    return {"mode": "EDUCATIONAL PAPER SIMULATION ONLY",
            "total_trades": len(trades), "wins": wins, "losses": losses,
            "breakeven": breakeven, "open_trades": opened,
            "completed_trades": completed,
            "win_rate_percent": round(wins/completed*100, 2) if completed else 0,
            "simulated_total_pnl": round(pnl, 6), "trades": trades}


@app.post("/api/paper-trades/{trade_id}/close")
def close_paper_trade(trade_id: int, req: PaperTradeCloseRequest):
    if not math.isfinite(float(req.exit_price)) or req.exit_price <= 0:
        raise HTTPException(400, "Invalid exit price.")
    with get_db() as db:
        row = db.execute("SELECT * FROM paper_trades WHERE id=?", (trade_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Paper record not found.")
        if row["status"] != "OPEN":
            raise HTTPException(400, "Record is already closed.")
        pnl = ((float(req.exit_price)-float(row["entry"])) * float(row["quantity"])
               if row["side"] == "BUY" else
               (float(row["entry"])-float(req.exit_price)) * float(row["quantity"]))
        status_value = "WIN" if pnl > 0 else "LOSS" if pnl < 0 else "BREAKEVEN"
        closed = datetime.now(timezone.utc).isoformat()
        db.execute("""UPDATE paper_trades SET exit_price=?, pnl=?, status=?,
            close_notes=?, closed_at=? WHERE id=?""",
            (float(req.exit_price), round(pnl, 6), status_value, req.notes, closed, trade_id))
        db.commit()
        updated = db.execute("SELECT * FROM paper_trades WHERE id=?", (trade_id,)).fetchone()
    return {"status": "Simulated record closed", "mode": "SIMULATION ONLY",
            "trade": trade_to_dict(updated)}


@app.get("/api/paper-trades.csv")
def paper_trades_csv():
    with get_db() as db:
        rows = db.execute("SELECT * FROM paper_trades ORDER BY id DESC").fetchall()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Symbol", "Side", "Entry", "Stop Loss", "Target",
                     "Quantity", "Exit Price", "Simulated P/L", "Status",
                     "Notes", "Created At", "Closed At"])
    for row in rows:
        item = trade_to_dict(row)
        writer.writerow([item["id"], item["symbol"], item["side"], item["entry"],
                         item["stop_loss"], item["target"], item["quantity"],
                         item["exit_price"], item["pnl"], item["status"],
                         item["notes"], item["created_at"], item["closed_at"]])
    output.seek(0)
    return StreamingResponse(iter([output.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=ai_hunter_paper_records.csv"})


@app.get("/api/paper-trades/{trade_id}")
def get_paper_trade(trade_id: int):
    with get_db() as db:
        row = db.execute("SELECT * FROM paper_trades WHERE id=?", (trade_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Paper record not found.")
    return {"mode": "SIMULATION ONLY", "trade": trade_to_dict(row)}


if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
