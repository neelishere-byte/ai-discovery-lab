import os
import io
import csv
import json
import math
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional

import httpx
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

APP_VERSION = "8.2.0"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
DB_PATH = os.environ.get(
    "DATABASE_PATH", os.path.join(BASE_DIR, "ai_hunter_lab.db")
)
API_KEY = os.environ.get("TWELVE_DATA_API_KEY", "").strip()

app = FastAPI(title="AI HUNTER LAB", version=APP_VERSION)

DATA = pd.DataFrame()
DATA_INFO = {}
DATA_QUALITY = {}
REPORT = {}
NEWS_CACHE = {"status": "News not loaded", "headlines": [], "fetched_at": None}

DEFAULT_COSTS = {
    "spread_cost_r": 0.0,
    "commission_cost_r": 0.0,
    "slippage_cost_r": 0.0,
}


@contextmanager
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS paper_trades(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            entry REAL NOT NULL,
            stop REAL,
            target REAL,
            quantity REAL DEFAULT 1,
            status TEXT DEFAULT 'OPEN',
            notes TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            closed_at TEXT,
            exit_price REAL,
            pnl REAL
        )""")
        c.execute("""CREATE TABLE IF NOT EXISTS paper_auto_runs(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            strategy TEXT NOT NULL,
            created_at TEXT NOT NULL,
            candle_count INTEGER NOT NULL,
            event_count INTEGER NOT NULL,
            wins INTEGER NOT NULL,
            losses INTEGER NOT NULL,
            timeouts INTEGER NOT NULL,
            net_r REAL NOT NULL,
            report_json TEXT NOT NULL
        )""")
        c.execute("""CREATE TABLE IF NOT EXISTS paper_auto_records(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            strategy TEXT NOT NULL,
            pattern TEXT NOT NULL,
            side TEXT NOT NULL,
            event_time TEXT NOT NULL,
            entry REAL NOT NULL,
            stop REAL NOT NULL,
            target REAL NOT NULL,
            exit_price REAL NOT NULL,
            result TEXT NOT NULL,
            gross_r REAL NOT NULL,
            cost_r REAL NOT NULL,
            net_r REAL NOT NULL,
            FOREIGN KEY(run_id) REFERENCES paper_auto_runs(id)
        )""")
        c.execute("""CREATE TABLE IF NOT EXISTS app_settings(
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )""")
        for key, value in DEFAULT_COSTS.items():
            c.execute(
                "INSERT OR IGNORE INTO app_settings(key,value) VALUES(?,?)",
                (key, str(value)),
            )


init_db()


def get_costs():
    with db() as c:
        rows = c.execute("SELECT key,value FROM app_settings").fetchall()

    result = DEFAULT_COSTS.copy()
    for row in rows:
        if row["key"] in result:
            try:
                result[row["key"]] = max(0.0, float(row["value"]))
            except (TypeError, ValueError):
                pass

    result["total_cost_r"] = sum(result[key] for key in DEFAULT_COSTS)
    result["broker_costs_included"] = False
    result["meaning"] = (
        "User-configured simulation deductions in R units; "
        "not broker fee estimates."
    )
    return result


class CostSettings(BaseModel):
    spread_cost_r: float = Field(default=0, ge=0, le=10)
    commission_cost_r: float = Field(default=0, ge=0, le=10)
    slippage_cost_r: float = Field(default=0, ge=0, le=10)


class PaperTrade(BaseModel):
    symbol: str = "XAU/USD"
    side: str
    entry: float = Field(gt=0)
    stop: Optional[float] = None
    target: Optional[float] = None
    quantity: float = Field(default=1, gt=0)
    notes: str = ""


class CloseTrade(BaseModel):
    exit_price: float = Field(gt=0)


class PaperReplayRequest(BaseModel):
    strategy: str = "all"


def normalize_data(df):
    df = df.copy()
    df.columns = [str(column).strip().lower() for column in df.columns]

    aliases = {
        "datetime": "timestamp",
        "date": "timestamp",
        "time": "timestamp",
        "o": "open",
        "h": "high",
        "l": "low",
        "c": "close",
        "vol": "volume",
    }
    df = df.rename(
        columns={
            key: value
            for key, value in aliases.items()
            if key in df.columns and value not in df.columns
        }
    )

    required = ["open", "high", "low", "close"]
    if not all(column in df.columns for column in required):
        raise ValueError("Data must contain Open, High, Low and Close columns.")

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["timestamp"], errors="coerce", utc=True
        )
    else:
        df["timestamp"] = pd.date_range(
            end=pd.Timestamp.now(tz="UTC"), periods=len(df), freq="D"
        )

    for column in required:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["timestamp"] + required)
    df = df.sort_values("timestamp")
    df = df.drop_duplicates("timestamp").reset_index(drop=True)

    invalid_ohlc = (
        (df["high"] < df["low"])
        | (df["high"] < df["open"])
        | (df["high"] < df["close"])
        | (df["low"] > df["open"])
        | (df["low"] > df["close"])
    )
    if invalid_ohlc.any():
        raise ValueError("OHLC data contains impossible high/low relationships.")

    if len(df) < 60:
        raise ValueError("At least 60 valid candles are required.")

    return df


def inspect_data(df, interval="1day"):
    n = len(df)
    deltas = df["timestamp"].sort_values().diff().dropna()
    median = deltas.median() if len(deltas) else pd.Timedelta(days=1)
    possible = 0
    weekend_holiday_spans = 0

    if interval in ("1day", "1d", "daily"):
        for a, b in zip(df.timestamp.iloc[:-1], df.timestamp.iloc[1:]):
            days = pd.date_range(
                a.normalize() + pd.Timedelta(days=1),
                b.normalize() - pd.Timedelta(days=1),
                freq="B",
            )
            if len(days):
                possible += len(days)
                weekend_holiday_spans += 1
    elif median > pd.Timedelta(0):
        possible = int((deltas > median * 2.5).sum())

    return {
        "rows": n,
        "missing_values": int(
            df[["open", "high", "low", "close"]].isna().sum().sum()
        ),
        "duplicate_timestamps": int(df.timestamp.duplicated().sum()),
        "possible_missing_business_days": (
            int(possible) if interval in ("1day", "1d", "daily") else None
        ),
        "large_interval_gaps": (
            int(possible) if interval not in ("1day", "1d", "daily") else None
        ),
        "weekend_holiday_spans": weekend_holiday_spans,
        "interval": interval,
        "status": "BASIC_CHECK_PASSED" if n >= 60 else "INSUFFICIENT_DATA",
        "caveat": (
            "Weekends are excluded from daily gap counts. Public holidays and "
            "exchange closures cannot be confirmed without an exchange calendar; "
            "counts are possible gaps, not proof of missing candles."
        ),
    }


def enrich(df):
    x = df.copy()
    x["ma20"] = x.close.rolling(20).mean()
    x["ma50"] = x.close.rolling(50).mean()
    x["ema20"] = x.close.ewm(span=20, adjust=False).mean()
    x["ema50"] = x.close.ewm(span=50, adjust=False).mean()
    x["ema200"] = x.close.ewm(span=200, adjust=False).mean()

    delta = x.close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    x["rsi"] = 100 - (100 / (1 + rs))
    x.loc[(loss == 0) & (gain > 0), "rsi"] = 100.0
    x.loc[(loss == 0) & (gain == 0), "rsi"] = 50.0

    ema12 = x.close.ewm(span=12, adjust=False).mean()
    ema26 = x.close.ewm(span=26, adjust=False).mean()
    x["macd"] = ema12 - ema26
    x["macd_signal"] = x.macd.ewm(span=9, adjust=False).mean()
    x["macd_hist"] = x.macd - x.macd_signal

    true_range = pd.concat(
        [
            x.high - x.low,
            (x.high - x.close.shift()).abs(),
            (x.low - x.close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    x["atr"] = true_range.ewm(alpha=1 / 14, adjust=False).mean()

    if "volume" in x.columns:
        x["volume_sma20"] = pd.to_numeric(
            x.volume, errors="coerce"
        ).rolling(20).mean()

    return x


def detect_events(df):
    """Detect candle-pattern events. Different patterns can overlap on one candle."""
    x = enrich(df)
    events = []

    for i in range(50, len(x) - 12):
        row = x.iloc[i]
        previous = x.iloc[i - 1]
        found = []

        if (
            pd.notna(row.ma20)
            and pd.notna(row.ma50)
            and pd.notna(previous.ma20)
            and pd.notna(previous.ma50)
        ):
            if row.ma20 > row.ma50 and previous.ma20 <= previous.ma50:
                found.append(("MA20/MA50 Bullish", "LONG"))
            if row.ma20 < row.ma50 and previous.ma20 >= previous.ma50:
                found.append(("MA20/MA50 Bearish", "SHORT"))

        if pd.notna(row.rsi) and pd.notna(previous.rsi):
            if row.rsi < 30 and previous.rsi >= 30:
                found.append(("RSI Oversold Cross", "LONG"))
            if row.rsi > 70 and previous.rsi <= 70:
                found.append(("RSI Overbought Cross", "SHORT"))

        body = abs(row.close - row.open)
        candle_range = max(row.high - row.low, 1e-12)
        lower_wick = min(row.open, row.close) - row.low
        upper_wick = row.high - max(row.open, row.close)

        if lower_wick > body * 2 and upper_wick < body * 0.8:
            found.append(("Hammer", "LONG"))
        if upper_wick > body * 2 and lower_wick < body * 0.8:
            found.append(("Shooting Star", "SHORT"))

        if (
            row.close > row.open
            and previous.close < previous.open
            and row.close >= previous.open
            and row.open <= previous.close
        ):
            found.append(("Bullish Engulfing", "LONG"))

        if (
            row.close < row.open
            and previous.close > previous.open
            and row.open >= previous.close
            and row.close <= previous.open
        ):
            found.append(("Bearish Engulfing", "SHORT"))

        for name, side in found:
            events.append({"index": i, "pattern": name, "side": side})

    return events


def _event_levels(df, event):
    index = event["index"]
    row = df.iloc[index]
    atr = (
        row.atr
        if "atr" in row and pd.notna(row.atr) and row.atr > 0
        else row.close * 0.005
    )
    risk = float(atr)
    entry = float(row.close)
    side = event["side"]
    stop = entry - risk if side == "LONG" else entry + risk
    target = entry + 4 * risk if side == "LONG" else entry - 4 * risk
    return entry, risk, stop, target


def _simulate_event(df, event, total_cost_r):
    """
    Historical simulation only:
    inspect the next 10 candles; stop is assumed first if both levels
    are touched in one OHLC candle; otherwise exit at the last available
    close and calculate the signed R multiple.
    """
    index = event["index"]
    entry, risk, stop, target = _event_levels(df, event)
    side = event["side"]
    last_index = min(index + 10, len(df) - 1)

    exit_price = float(df.iloc[last_index].close)
    reason = "TIMEOUT"

    for j in range(index + 1, last_index + 1):
        candle = df.iloc[j]
        stop_hit = (
            candle.low <= stop if side == "LONG" else candle.high >= stop
        )
        target_hit = (
            candle.high >= target if side == "LONG" else candle.low <= target
        )

        if stop_hit:
            exit_price = stop
            reason = "STOP_FIRST" if target_hit else "STOP"
            break

        if target_hit:
            exit_price = target
            reason = "TARGET"
            break

        exit_price = float(candle.close)

    if reason == "TARGET":
        gross_r = 4.0
    elif reason in ("STOP", "STOP_FIRST"):
        gross_r = -1.0
    else:
        direction = 1 if side == "LONG" else -1
        gross_r = (exit_price - entry) * direction / risk

    cost_r = float(total_cost_r)
    return {
        **event,
        "entry_index": index,
        "entry": entry,
        "stop": stop,
        "target": target,
        "exit_price": exit_price,
        "result": reason,
        "gross_pnl_r": gross_r,
        "cost_r": cost_r,
        "pnl_r": gross_r - cost_r,
    }


def stats(rows):
    """Separate resolved outcomes from timeouts; net R includes both."""
    n = len(rows)
    wins = sum(1 for row in rows if row["result"] == "TARGET")
    losses = sum(
        1 for row in rows
        if row["result"] in ("STOP", "STOP_FIRST")
    )
    timeouts = sum(1 for row in rows if row["result"] == "TIMEOUT")
    unresolved = sum(1 for row in rows if row["result"] == "UNRESOLVED")
    resolved = wins + losses

    resolved_rows = [
        row for row in rows
        if row["result"] in ("TARGET", "STOP", "STOP_FIRST")
    ]
    timeout_rows = [
        row for row in rows if row["result"] == "TIMEOUT"
    ]

    net = sum(row["pnl_r"] for row in rows)
    gross = sum(row["gross_pnl_r"] for row in rows)
    resolved_net = sum(row["pnl_r"] for row in resolved_rows)
    timeout_net = sum(row["pnl_r"] for row in timeout_rows)
    resolved_gross = sum(row["gross_pnl_r"] for row in resolved_rows)
    timeout_gross = sum(row["gross_pnl_r"] for row in timeout_rows)

    accuracy = 100 * wins / resolved if resolved else 0
    average = net / n if n else 0

    if resolved:
        z = 1.96
        p = wins / resolved
        denominator = 1 + z * z / resolved
        center = (p + z * z / (2 * resolved)) / denominator
        half = z * math.sqrt(
            (p * (1 - p) / resolved)
            + (z * z / (4 * resolved * resolved))
        ) / denominator
        confidence_interval = [
            round(max(0, center - half) * 100, 2),
            round(min(1, center + half) * 100, 2),
        ]
    else:
        confidence_interval = [0, 0]

    return {
        "events": n,
        "trades": resolved,
        "resolved_trades": resolved,
        "wins": wins,
        "losses": losses,
        "timeouts": timeouts,
        "unresolved": unresolved,
        "accuracy_pct": round(accuracy, 2),
        "average_r": round(average, 3),
        "gross_total_r": round(gross, 3),
        "net_total_r": round(net, 3),
        "resolved_gross_r": round(resolved_gross, 3),
        "resolved_net_r": round(resolved_net, 3),
        "timeout_gross_r": round(timeout_gross, 3),
        "timeout_net_r": round(timeout_net, 3),
        "total_cost_r": round(
            sum(row["cost_r"] for row in rows), 3
        ),
        "average_cost_r": (
            round(sum(row["cost_r"] for row in rows) / n, 3) if n else 0
        ),
        "accuracy_95_ci_pct": confidence_interval,
        "win_rate_denominator": "wins + losses; timeouts excluded",
        "net_r_policy": (
            "Net R includes resolved outcomes and timeout outcomes. "
            "Resolved and timeout contributions are reported separately."
        ),
        "timeout_policy": (
            "Exit at close of tenth subsequent candle; costs deducted."
        ),
    }


def run_analysis():
    global REPORT
    if DATA.empty:
        raise HTTPException(400, "Load historical market data first.")

    enriched = enrich(DATA)
    events = detect_events(DATA)
    costs = get_costs()
    tested = [
        _simulate_event(enriched, event, costs["total_cost_r"])
        for event in events
    ]

    n = len(DATA)
    split = int(n * 0.7)

    in_sample = [
        trade for trade in tested if trade["index"] + 10 < split
    ]
    out_sample = [
        trade for trade in tested
        if trade["index"] >= split and trade["index"] + 10 < n
    ]

    names = sorted({trade["pattern"] for trade in tested})
    patterns = {}

    for name in names:
        all_pattern = [t for t in tested if t["pattern"] == name]
        in_pattern = [t for t in in_sample if t["pattern"] == name]
        out_pattern = [t for t in out_sample if t["pattern"] == name]
        out_stats = stats(out_pattern)
        passed = (
            out_stats["trades"] >= 20
            and out_stats["average_r"] > 0
            and out_stats["net_total_r"] > 0
        )
        patterns[name] = {
            "overall": stats(all_pattern),
            "in_sample": stats(in_pattern),
            "out_of_sample": out_stats,
            "screen_passed": passed,
            "status": (
                "RESEARCH_PASS" if passed
                else "INSUFFICIENT_SAMPLE"
                if out_stats["trades"] < 20
                else "NOT_QUALIFIED"
            ),
        }

    candidate_specs = [
        ("MA crossover", "MA20/MA50 Bullish", "LONG", "All valid crossover events"),
        ("MA crossover short", "MA20/MA50 Bearish", "SHORT", "All valid crossover events"),
        ("RSI oversold reversal", "RSI Oversold Cross", "LONG", "RSI crosses upward from below 30"),
        ("RSI overbought reversal", "RSI Overbought Cross", "SHORT", "RSI crosses downward from above 70"),
        ("Hammer reversal", "Hammer", "LONG", "Hammer candle condition"),
        ("Shooting-star reversal", "Shooting Star", "SHORT", "Shooting-star candle condition"),
        ("Bullish engulfing", "Bullish Engulfing", "LONG", "Bullish engulfing candle"),
        ("Bearish engulfing", "Bearish Engulfing", "SHORT", "Bearish engulfing candle"),
        ("Trend-filtered hammer", "Hammer", "LONG", "Hammer with close above MA50"),
        ("Trend-filtered shooting star", "Shooting Star", "SHORT", "Shooting star with close below MA50"),
    ]

    candidates = []
    for label, pattern, side, rule in candidate_specs:
        base = [
            trade for trade in tested
            if trade["pattern"] == pattern and trade["side"] == side
        ]

        if label == "Trend-filtered hammer":
            base = [
                trade for trade in base
                if pd.notna(enriched.iloc[trade["index"]].ma50)
                and enriched.iloc[trade["index"]].close
                > enriched.iloc[trade["index"]].ma50
            ]
        elif label == "Trend-filtered shooting star":
            base = [
                trade for trade in base
                if pd.notna(enriched.iloc[trade["index"]].ma50)
                and enriched.iloc[trade["index"]].close
                < enriched.iloc[trade["index"]].ma50
            ]

        candidate_oos = [
            trade for trade in base
            if trade["index"] >= split and trade["index"] + 10 < n
        ]
        candidate_ins = [
            trade for trade in base if trade["index"] + 10 < split
        ]

        out_stats = stats(candidate_oos)
        in_stats = stats(candidate_ins)
        all_stats = stats(base)

        qualified = (
            out_stats["trades"] >= 20
            and out_stats["net_total_r"] > 0
            and out_stats["average_r"] > 0
        )

        if qualified:
            candidate_status = "RESEARCH_PASS"
        elif out_stats["trades"] < 20:
            candidate_status = "INSUFFICIENT_SAMPLE"
        else:
            candidate_status = "NOT_QUALIFIED"

        candidates.append({
            "name": label,
            "rule": rule,
            "overall": all_stats,
            "in_sample": in_stats,
            "out_of_sample": out_stats,
            "qualified": qualified,
            "status": candidate_status,
            "ranking_group": (
                "QUALIFIED" if qualified else "EXPLORATORY"
            ),
        })

    # Qualified candidates first. For all exploratory candidates,
    # resolved OOS sample size is prioritized over timeout-influenced net R.
    candidates.sort(
        key=lambda item: (
            item["qualified"],
            item["out_of_sample"]["trades"],
            item["out_of_sample"]["net_total_r"],
            item["out_of_sample"]["average_r"],
        ),
        reverse=True,
    )

    for rank, item in enumerate(candidates, 1):
        item["rank"] = rank

    start = int(n * 0.4)
    edges = [
        start,
        start + (n - start) // 3,
        start + 2 * (n - start) // 3,
        n,
    ]
    folds = []

    for k in range(3):
        low, high = edges[k], edges[k + 1]
        fold_rows = [
            trade for trade in tested
            if low <= trade["index"] and trade["index"] + 10 < high
        ]
        fold_stats = stats(fold_rows)
        fold_qualified = (
            fold_stats["trades"] >= 20
            and fold_stats["net_total_r"] > 0
            and fold_stats["average_r"] > 0
        )
        folds.append({
            "fold": k + 1,
            "start": str(DATA.timestamp.iloc[low]),
            "end": str(DATA.timestamp.iloc[high - 1]),
            **fold_stats,
            "positive_average_r": bool(fold_stats["average_r"] > 0),
            "qualified": fold_qualified,
            "status": (
                "RESEARCH_PASS" if fold_qualified
                else "INSUFFICIENT_SAMPLE"
                if fold_stats["trades"] < 20
                else "NOT_QUALIFIED"
            ),
        })

    research_pass_count = sum(
        1 for item in candidates if item["qualified"]
    )

    REPORT = {
        "version": APP_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data": {
            "rows": n,
            "start": str(DATA.timestamp.min()),
            "end": str(DATA.timestamp.max()),
        },
        "overall": stats(tested),
        "in_sample": stats(in_sample),
        "out_of_sample": stats(out_sample),
        "patterns": patterns,
        "top_10_candidates": candidates[:10],
        "ranking_method": (
            "Qualified candidates are shown first. A research pass requires "
            "at least 20 resolved out-of-sample trades, positive OOS net R, "
            "and positive OOS average R. Unqualified candidates are "
            "exploratory and ordered by resolved OOS sample size before "
            "performance. No ranking implies future performance."
        ),
        "research_pass_count": research_pass_count,
        "research_status": (
            "RESEARCH_PASS_AVAILABLE"
            if research_pass_count
            else "NO_STRATEGY_MEETS_RESEARCH_THRESHOLD"
        ),
        "walk_forward": {
            "method": (
                "Chronological, three historical test blocks after 40% "
                "warm-up; fixed rule patterns, not machine-learning training."
            ),
            "folds": folds,
            "qualified_folds": sum(
                1 for fold in folds if fold["qualified"]
            ),
        },
        "cost_model": costs,
        "limitations": [
            "Historical simulation only; not a forecast, recommendation, or live signal.",
            "Timeout exits use the close of the tenth subsequent candle or last available candle.",
            "Timeouts are excluded from resolved win-rate denominator but their signed R result is included in net R.",
            "Costs are abstract user-entered R deductions, not broker-specific fee calculations.",
            "No broker connection or live order execution.",
            "OHLC bars cannot reveal intrabar sequence; stop is assumed first if both stop and target are touched.",
            "Events can overlap across different pattern families; candidate comparisons are exploratory.",
            "A shared candle and direction can appear in multiple candidate variants; these are not independent observations.",
            "Only ten pre-defined rule candidates are tested; this is not an exhaustive search or machine-learning model.",
            "A minimum of 20 resolved OOS events is required for a research pass; insufficient samples are not verified strategies.",
            "Replay totals across strategy instances are not independent portfolio results.",
        ],
    }
    return REPORT


@app.get("/", response_class=HTMLResponse)
def home():
    path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(path):
        return HTMLResponse(
            "<h1>AI HUNTER LAB</h1><p>Frontend file missing.</p>",
            status_code=500,
        )
    with open(path, encoding="utf-8") as file:
        return HTMLResponse(file.read())


@app.get("/api/status")
def status():
    return {
        "status": "connected",
        "backend_version": APP_VERSION,
        "mode": "SIMULATION ONLY",
        "data_loaded": not DATA.empty,
        "data_rows": len(DATA),
        "symbol": DATA_INFO.get("symbol", "XAU/USD"),
        "data_info": DATA_INFO,
        "cost_model": get_costs(),
        "modules": 8,
    }


@app.get("/api/settings/costs")
def costs_get():
    return get_costs()


@app.post("/api/settings/costs")
def costs_set(settings: CostSettings):
    with db() as c:
        for key, value in settings.model_dump().items():
            c.execute(
                "INSERT OR REPLACE INTO app_settings(key,value) VALUES(?,?)",
                (key, str(value)),
            )
    return {
        "saved": True,
        **get_costs(),
        "note": "Save ke baad historical analysis dobara run karein.",
    }


@app.post("/api/market/load")
async def market_load(payload: dict):
    global DATA, DATA_INFO, DATA_QUALITY, REPORT

    symbol = str(payload.get("symbol", "XAU/USD")).upper()
    interval = str(payload.get("interval", "1day"))
    outputsize = int(payload.get("outputsize") or payload.get("history") or 365)
    outputsize = max(60, min(outputsize, 5000))

    if not API_KEY:
        raise HTTPException(
            400, "TWELVE_DATA_API_KEY is not configured on the server."
        )

    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": API_KEY,
        "format": "JSON",
    }

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(url, params=params)
            response.raise_for_status()
            payload_data = response.json()

        if "values" not in payload_data:
            raise ValueError(
                payload_data.get(
                    "message", "Market data provider returned no values."
                )
            )

        frame = pd.DataFrame(payload_data["values"])
        DATA = normalize_data(frame)
        DATA_INFO = {
            "symbol": symbol,
            "interval": interval,
            "provider": "Twelve Data",
            "loaded_at": datetime.now(timezone.utc).isoformat(),
        }
        DATA_QUALITY = inspect_data(DATA, interval)
        REPORT = {}

        return {
            "loaded": True,
            "rows": len(DATA),
            "data_info": DATA_INFO,
            "data_quality": DATA_QUALITY,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"Market data load failed: {exc}")


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    global DATA, DATA_INFO, DATA_QUALITY, REPORT

    raw = await file.read()
    try:
        filename = (file.filename or "").lower()
        if filename.endswith((".xlsx", ".xls")):
            frame = pd.read_excel(io.BytesIO(raw))
        else:
            frame = pd.read_csv(io.BytesIO(raw))

        DATA = normalize_data(frame)
        DATA_INFO = {
            "symbol": "UPLOADED DATA",
            "interval": "1day",
            "provider": "User upload",
            "filename": file.filename,
        }
        DATA_QUALITY = inspect_data(DATA, "1day")
        REPORT = {}

        return {
            "loaded": True,
            "rows": len(DATA),
            "data_quality": DATA_QUALITY,
            "data_info": DATA_INFO,
        }
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/data-quality")
def data_quality():
    if DATA.empty:
        return {"loaded": False, "status": "NO_DATA"}
    return {"loaded": True, **DATA_QUALITY}


@app.get("/api/market/search")
def market_search(q: str = "gold"):
    return {
        "query": q,
        "results": [
            {
                "symbol": "XAU/USD",
                "instrument_name": "Gold / US Dollar",
                "exchange": "FOREX",
            }
        ],
    }


@app.get("/api/technical")
def technical():
    if DATA.empty:
        raise HTTPException(400, "Load market data first.")

    enriched = enrich(DATA)
    row = enriched.iloc[-1]

    def value_or_none(value):
        return round(float(value), 5) if pd.notna(value) else None

    close = value_or_none(row.close)
    ema20 = value_or_none(row.ema20)
    ema50 = value_or_none(row.ema50)
    ema200 = value_or_none(row.ema200)

    trend = (
        "BULLISH"
        if close and ema20 and ema50 and close > ema20 > ema50
        else "BEARISH"
        if close and ema20 and ema50 and close < ema20 < ema50
        else "MIXED"
    )

    rsi = value_or_none(row.rsi)
    macd = value_or_none(row.macd)
    signal = value_or_none(row.macd_signal)

    momentum = (
        "BULLISH"
        if macd is not None and signal is not None and macd > signal
        else "BEARISH"
        if macd is not None and signal is not None
        else "UNAVAILABLE"
    )

    if rsi is None:
        rsi_state = "UNAVAILABLE"
    elif rsi >= 70:
        rsi_state = "OVERBOUGHT ZONE"
    elif rsi <= 30:
        rsi_state = "OVERSOLD ZONE"
    else:
        rsi_state = "NEUTRAL ZONE"

    recent = DATA.tail(20)

    return {
        "as_of": str(row.timestamp),
        "symbol": DATA_INFO.get("symbol", "XAU/USD"),
        "close": close,
        "trend_state": trend,
        "ema20": ema20,
        "ema50": ema50,
        "ema200": ema200,
        "rsi14": rsi,
        "rsi_state": rsi_state,
        "macd": macd,
        "macd_signal": signal,
        "macd_momentum": momentum,
        "atr14": value_or_none(row.atr),
        "support_20_bar": value_or_none(recent.low.min()),
        "resistance_20_bar": value_or_none(recent.high.max()),
        "volume": (
            value_or_none(row.get("volume"))
            if "volume" in enriched.columns else None
        ),
        "volume_sma20": (
            value_or_none(row.get("volume_sma20"))
            if "volume_sma20" in enriched.columns else None
        ),
        "note": (
            "Indicator snapshot from loaded historical candles; "
            "levels are descriptive, not trade instructions."
        ),
    }


@app.get("/api/news")
async def news():
    global NEWS_CACHE

    query = (
        '(gold OR XAUUSD OR "Federal Reserve" OR Fed OR inflation OR CPI '
        'OR PCE OR NFP OR "US Treasury yields" OR dollar)'
    )

    try:
        async with httpx.AsyncClient(
            timeout=18,
            headers={"User-Agent": "AI-HUNTER-LAB/8.2 research"},
        ) as client:
            response = await client.get(
                "https://api.gdeltproject.org/api/v2/doc/doc",
                params={
                    "query": query,
                    "mode": "ArtList",
                    "format": "json",
                    "maxrecords": 20,
                    "timespan": "7d",
                    "sort": "HybridRel",
                },
            )
            response.raise_for_status()
            payload = response.json()

        articles = payload.get("articles", []) if isinstance(payload, dict) else []
        headlines = []

        for article in articles[:20]:
            title = str(article.get("title") or "").strip()
            if title:
                headlines.append({
                    "title": title,
                    "url": article.get("url"),
                    "source": article.get("domain") or "Unknown",
                    "published": article.get("seendate"),
                })

        result = {
            "status": "ok" if headlines else "No recent headlines found",
            "provider": "GDELT public news database",
            "timespan": "Last 7 days",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "count": len(headlines),
            "headlines": headlines,
            "note": (
                "Headlines are context only; keyword tone is not a verified "
                "macroeconomic conclusion."
            ),
        }
        NEWS_CACHE = result
        return result

    except Exception as exc:
        if NEWS_CACHE.get("headlines"):
            return {
                **NEWS_CACHE,
                "status": "STALE CACHE",
                "provider_error": str(exc)[:250],
            }

        return {
            "status": "News temporarily unavailable",
            "provider": "GDELT public news database",
            "count": 0,
            "headlines": [],
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "provider_error": str(exc)[:250],
            "note": (
                "News availability depends on the public provider. "
                "No market conclusion is inferred from missing news."
            ),
        }


@app.get("/api/fundamental")
async def fundamental():
    feed = await news()
    return {
        "market": "Gold / XAUUSD",
        "news": feed,
        "macro_watchlist": [
            {
                "factor": "US Dollar Index (DXY)",
                "why": "A stronger USD can weigh on USD-priced gold; relationship is not constant.",
                "data_status": "Manual/external verification required",
            },
            {
                "factor": "US Treasury yields / real yields",
                "why": "Changes in yields can affect the opportunity cost of holding gold.",
                "data_status": "Manual/external verification required",
            },
            {
                "factor": "Federal Reserve policy",
                "why": "Rate expectations and policy communication can influence gold and USD.",
                "data_status": "Check official Fed releases",
            },
            {
                "factor": "Inflation (CPI / PCE)",
                "why": "Inflation data can change rate expectations and market volatility.",
                "data_status": "Check official release calendar",
            },
            {
                "factor": "Employment (NFP)",
                "why": "Labour-market surprises can shift USD and rate expectations.",
                "data_status": "Check official BLS release",
            },
            {
                "factor": "Geopolitical risk and central-bank demand",
                "why": "May affect safe-haven demand, but direction and persistence are uncertain.",
                "data_status": "Verify with multiple reliable sources",
            },
        ],
        "disclaimer": (
            "This is a research checklist, not a live macro data terminal "
            "or a directional trade call."
        ),
    }


@app.post("/api/scan")
def scan():
    report_data = run_analysis()
    return {
        "status": "completed",
        "report": report_data,
        "data_quality": DATA_QUALITY,
    }


@app.get("/api/research")
def research():
    if not REPORT:
        run_analysis()
    return REPORT


@app.get("/api/ranker")
def ranker():
    if not REPORT:
        run_analysis()
    return {
        "ranking_method": REPORT.get("ranking_method"),
        "research_status": REPORT.get("research_status"),
        "research_pass_count": REPORT.get("research_pass_count", 0),
        "top_10": REPORT.get("top_10_candidates", []),
    }


@app.get("/api/signals")
def signals():
    return {
        "enabled": False,
        "mode": "SIMULATION ONLY",
        "message": "Live signals and order execution are disabled.",
    }


@app.get("/api/report")
def report():
    if not REPORT:
        run_analysis()
    return REPORT


@app.get("/api/report.csv")
def report_csv():
    if not REPORT:
        run_analysis()

    rows = []
    for name, pattern_report in REPORT["patterns"].items():
        rows.append({
            "pattern": name,
            **pattern_report["out_of_sample"],
            "screen_passed": pattern_report["screen_passed"],
            "status": pattern_report.get("status"),
        })

    output = io.StringIO()
    if rows:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=ai_hunter_report.csv"
        },
    )


@app.get("/api/report.pdf")
def report_pdf():
    if not REPORT:
        run_analysis()

    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas

        buffer = io.BytesIO()
        pdf = canvas.Canvas(buffer, pagesize=A4)
        y = 800

        pdf.setFont("Helvetica-Bold", 16)
        pdf.drawString(45, y, f"AI HUNTER LAB v{APP_VERSION} - RESEARCH REPORT")
        y -= 35

        pdf.setFont("Helvetica", 10)
        lines = [
            f"Generated: {REPORT['generated_at']}",
            f"Rows: {REPORT['data']['rows']}",
            f"Overall events: {REPORT['overall']['events']}",
            f"Resolved trades: {REPORT['overall']['trades']}",
            f"Timeouts: {REPORT['overall']['timeouts']}",
            f"Overall net R (includes timeouts): {REPORT['overall']['net_total_r']}",
            f"Resolved net R: {REPORT['overall']['resolved_net_r']}",
            f"Timeout net R: {REPORT['overall']['timeout_net_r']}",
            f"OOS resolved trades: {REPORT['out_of_sample']['trades']}",
            f"Research pass candidates: {REPORT['research_pass_count']}",
            f"Walk-forward qualified folds: {REPORT['walk_forward']['qualified_folds']}/3",
            "Timeout exit: close of tenth subsequent candle or last available close.",
            "SIMULATION ONLY - educational historical research, not a forecast.",
        ]

        for line in lines:
            pdf.drawString(45, y, line)
            y -= 18

        pdf.save()
        buffer.seek(0)

        return StreamingResponse(
            buffer,
            media_type="application/pdf",
            headers={
                "Content-Disposition": "attachment; filename=ai_hunter_report.pdf"
            },
        )
    except Exception as exc:
        raise HTTPException(500, f"PDF export unavailable: {exc}")


@app.get("/api/paper-trades")
def paper_list():
    with db() as c:
        rows = c.execute(
            "SELECT * FROM paper_trades ORDER BY id DESC"
        ).fetchall()
    return {"trades": [dict(row) for row in rows], "mode": "VIRTUAL ONLY"}


@app.post("/api/paper-trades")
def paper_create(trade: PaperTrade):
    side = trade.side.upper()
    if side not in ("BUY", "SELL", "LONG", "SHORT"):
        raise HTTPException(400, "Side must be BUY/SELL or LONG/SHORT.")

    with db() as c:
        cursor = c.execute(
            """INSERT INTO paper_trades(
                symbol,side,entry,stop,target,quantity,notes,created_at
            ) VALUES(?,?,?,?,?,?,?,?)""",
            (
                trade.symbol,
                side,
                trade.entry,
                trade.stop,
                trade.target,
                trade.quantity,
                trade.notes,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        trade_id = cursor.lastrowid

    return {"created": True, "id": trade_id, "mode": "VIRTUAL ONLY"}


@app.post("/api/paper-trades/{trade_id}/close")
def paper_close(trade_id: int, payload: CloseTrade):
    with db() as c:
        row = c.execute(
            "SELECT * FROM paper_trades WHERE id=?", (trade_id,)
        ).fetchone()

        if not row:
            raise HTTPException(404, "Trade not found.")
        if row["status"] != "OPEN":
            raise HTTPException(400, "Trade is already closed.")

        direction = 1 if row["side"] in ("BUY", "LONG") else -1
        pnl = (
            (payload.exit_price - row["entry"])
            * direction
            * row["quantity"]
        )

        c.execute(
            """UPDATE paper_trades
               SET status='CLOSED',closed_at=?,exit_price=?,pnl=?
               WHERE id=?""",
            (
                datetime.now(timezone.utc).isoformat(),
                payload.exit_price,
                pnl,
                trade_id,
            ),
        )

    return {
        "closed": True,
        "pnl": round(pnl, 4),
        "mode": "VIRTUAL ONLY",
    }


@app.delete("/api/paper-trades/{trade_id}")
def paper_delete(trade_id: int):
    with db() as c:
        cursor = c.execute(
            "DELETE FROM paper_trades WHERE id=?", (trade_id,)
        )

    if cursor.rowcount == 0:
        raise HTTPException(404, "Trade not found.")

    return {"deleted": True}


@app.get("/api/paper-trades.csv")
def paper_csv():
    with db() as c:
        rows = [
            dict(row)
            for row in c.execute(
                "SELECT * FROM paper_trades ORDER BY id DESC"
            ).fetchall()
        ]

    output = io.StringIO()
    if rows:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=paper_trades.csv"
        },
    )


PAPER_STRATEGIES = {
    "MA crossover": ("MA20/MA50 Bullish", "LONG"),
    "MA crossover short": ("MA20/MA50 Bearish", "SHORT"),
    "RSI oversold reversal": ("RSI Oversold Cross", "LONG"),
    "RSI overbought reversal": ("RSI Overbought Cross", "SHORT"),
    "Hammer reversal": ("Hammer", "LONG"),
    "Shooting-star reversal": ("Shooting Star", "SHORT"),
    "Bullish engulfing": ("Bullish Engulfing", "LONG"),
    "Bearish engulfing": ("Bearish Engulfing", "SHORT"),
    "Trend-filtered hammer": ("Hammer", "LONG"),
    "Trend-filtered shooting star": ("Shooting Star", "SHORT"),
}


def _paper_candidate_allowed(name, event, enriched):
    pattern, side = PAPER_STRATEGIES[name]
    if event["pattern"] != pattern or event["side"] != side:
        return False

    row = enriched.iloc[event["index"]]

    if name == "Trend-filtered hammer":
        return bool(pd.notna(row.ma50) and row.close > row.ma50)

    if name == "Trend-filtered shooting star":
        return bool(pd.notna(row.ma50) and row.close < row.ma50)

    return True


@app.post("/api/paper-auto/run")
def paper_auto_run(payload: PaperReplayRequest):
    if DATA.empty:
        raise HTTPException(
            400,
            "Load historical market data before running an automatic paper replay.",
        )

    requested = payload.strategy.strip() or "all"
    if requested != "all" and requested not in PAPER_STRATEGIES:
        raise HTTPException(400, "Unknown strategy selected.")

    raw_events = detect_events(DATA)
    enriched = enrich(DATA)
    costs = get_costs()
    selected = []

    strategy_names = (
        list(PAPER_STRATEGIES)
        if requested == "all"
        else [requested]
    )

    for event in raw_events:
        for strategy_name in strategy_names:
            if _paper_candidate_allowed(strategy_name, event, enriched):
                selected.append((strategy_name, event))

    records = []
    for strategy_name, event in selected:
        simulated = _simulate_event(
            enriched, event, costs["total_cost_r"]
        )
        records.append({
            **simulated,
            "strategy": strategy_name,
            "event_time": str(DATA.timestamp.iloc[event["index"]]),
            "gross_r": simulated["gross_pnl_r"],
            "net_r": simulated["pnl_r"],
        })

    wins = sum(record["result"] == "TARGET" for record in records)
    losses = sum(
        record["result"] in ("STOP", "STOP_FIRST")
        for record in records
    )
    timeouts = sum(record["result"] == "TIMEOUT" for record in records)
    net_r = round(sum(record["net_r"] for record in records), 3)

    strategy_results = {}
    for strategy_name in strategy_names:
        strategy_rows = [
            record for record in records
            if record["strategy"] == strategy_name
        ]
        strategy_results[strategy_name] = stats(strategy_rows)

    # One signal group = same candle index and direction.
    # Multiple strategy instances inside a group are overlaps.
    unique_groups = {
        (record["index"], record["side"])
        for record in records
    }
    unique_signal_count = len(unique_groups)
    overlapping_records = len(records) - unique_signal_count

    group_counts = {}
    for record in records:
        key = (record["index"], record["side"])
        group_counts[key] = group_counts.get(key, 0) + 1

    overlapping_groups = sum(
        1 for count in group_counts.values() if count > 1
    )

    report_data = {
        "mode": "HISTORICAL PAPER REPLAY ONLY",
        "strategy": requested,
        "symbol": DATA_INFO.get("symbol", "XAU/USD"),
        "candles": len(DATA),
        "events": len(records),
        "strategy_instances": len(records),
        "wins": wins,
        "losses": losses,
        "timeouts": timeouts,
        "resolved_trades": wins + losses,
        "resolved_accuracy_pct": (
            round(wins / (wins + losses) * 100, 2)
            if wins + losses else None
        ),
        "gross_total_r": round(
            sum(record["gross_r"] for record in records), 3
        ),
        "total_cost_r": round(
            sum(record["cost_r"] for record in records), 3
        ),
        "net_r": net_r,
        "unique_signal_groups": unique_signal_count,
        "overlapping_records": overlapping_records,
        "overlap_records": overlapping_records,
        "overlapping_groups": overlapping_groups,
        "strategy_results": strategy_results,
        "net_r_basis": (
            "Sum across strategy instances. Overlapping signals are flagged "
            "and must not be treated as independent portfolio opportunities."
        ),
        "timeout_policy": (
            "Exit at the close of the tenth subsequent candle, or the last "
            "available candle if earlier. Simulation costs are deducted."
        ),
        "cost_model": costs,
        "note": (
            "Historical replay of loaded OHLC/technical-pattern data only. "
            "Time-aligned historical fundamental and news series are not "
            "included. Not a live signal, forecast, or evidence of future "
            "performance."
        ),
    }

    with db() as c:
        cursor = c.execute(
            """INSERT INTO paper_auto_runs(
                symbol,strategy,created_at,candle_count,event_count,
                wins,losses,timeouts,net_r,report_json
            ) VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (
                report_data["symbol"],
                requested,
                datetime.now(timezone.utc).isoformat(),
                len(DATA),
                len(records),
                wins,
                losses,
                timeouts,
                net_r,
                json.dumps(report_data),
            ),
        )
        run_id = cursor.lastrowid

        for record in records:
            c.execute(
                """INSERT INTO paper_auto_records(
                    run_id,strategy,pattern,side,event_time,entry,stop,
                    target,exit_price,result,gross_r,cost_r,net_r
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    run_id,
                    record["strategy"],
                    record["pattern"],
                    record["side"],
                    record["event_time"],
                    record["entry"],
                    record["stop"],
                    record["target"],
                    record["exit_price"],
                    record["result"],
                    record["gross_r"],
                    record["cost_r"],
                    record["net_r"],
                ),
            )

    return {
        "run_id": run_id,
        **report_data,
        "records": records[-100:],
        "records_returned": min(len(records), 100),
        "records_saved": len(records),
    }


@app.get("/api/paper-auto/runs")
def paper_auto_runs():
    with db() as c:
        rows = c.execute(
            """SELECT id,symbol,strategy,created_at,candle_count,event_count,
                      wins,losses,timeouts,net_r
               FROM paper_auto_runs ORDER BY id DESC LIMIT 20"""
        ).fetchall()

    return {
        "runs": [dict(row) for row in rows],
        "mode": "HISTORICAL PAPER REPLAY ONLY",
    }


@app.get("/api/paper-auto/runs/{run_id}")
def paper_auto_run_detail(run_id: int):
    with db() as c:
        run = c.execute(
            "SELECT * FROM paper_auto_runs WHERE id=?", (run_id,)
        ).fetchone()

        if not run:
            raise HTTPException(404, "Paper replay not found.")

        records = c.execute(
            """SELECT * FROM paper_auto_records
               WHERE run_id=? ORDER BY id""",
            (run_id,),
        ).fetchall()

    run_data = dict(run)
    try:
        run_data["report"] = json.loads(run_data["report_json"])
    except (TypeError, ValueError):
        run_data["report"] = {}

    return {
        "run": run_data,
        "records": [dict(record) for record in records],
        "mode": "HISTORICAL PAPER REPLAY ONLY",
    }


if os.path.isdir(STATIC_DIR):
    app.mount(
        "/static",
        StaticFiles(directory=STATIC_DIR),
        name="static",
    )
