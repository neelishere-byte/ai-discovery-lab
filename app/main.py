
import os
import io
import csv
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

APP_VERSION = "7.0.1"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
DB_PATH = os.environ.get(
    "DATABASE_PATH",
    os.path.join(BASE_DIR, "ai_hunter_lab.db")
)
API_KEY = os.environ.get("TWELVE_DATA_API_KEY", "").strip()

app = FastAPI(title="AI HUNTER LAB", version=APP_VERSION)

DATA = pd.DataFrame()
DATA_INFO = {}
DATA_QUALITY = {}
REPORT = {}

NEWS_CACHE = {
    "status": "News not loaded",
    "headlines": [],
    "fetched_at": None
}

PAPER_DB_READY = False

DEFAULT_COSTS = {
    "spread_cost_r": 0.0,
    "commission_cost_r": 0.0,
    "slippage_cost_r": 0.0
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
    global PAPER_DB_READY

    with db() as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS paper_trades(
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
            )
        """)

        c.execute("""
            CREATE TABLE IF NOT EXISTS app_settings(
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)

        for k, v in DEFAULT_COSTS.items():
            c.execute(
                "INSERT OR IGNORE INTO app_settings(key,value) VALUES(?,?)",
                (k, str(v))
            )

    PAPER_DB_READY = True


init_db()


def get_costs():
    with db() as c:
        rows = c.execute(
            "SELECT key,value FROM app_settings"
        ).fetchall()

    result = DEFAULT_COSTS.copy()

    for r in rows:
        if r["key"] in result:
            try:
                result[r["key"]] = max(0.0, float(r["value"]))
            except (ValueError, TypeError):
                pass

    result["total_cost_r"] = sum(
        result[k] for k in DEFAULT_COSTS
    )

    result["broker_costs_included"] = False
    result["meaning"] = (
        "User-configured simulation deductions in R units; "
        "not broker fee estimates."
    )

    return result


class CostSettings(BaseModel):
    spread_cost_r: float = Field(0, ge=0, le=10)
    commission_cost_r: float = Field(0, ge=0, le=10)
    slippage_cost_r: float = Field(0, ge=0, le=10)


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


def normalize_data(df):
    df = df.copy()

    df.columns = [
        str(x).strip().lower()
        for x in df.columns
    ]

    aliases = {
        "datetime": "timestamp",
        "date": "timestamp",
        "time": "timestamp",
        "o": "open",
        "h": "high",
        "l": "low",
        "c": "close",
        "vol": "volume"
    }

    df = df.rename(
        columns={
            k: v for k, v in aliases.items()
            if k in df.columns and v not in df.columns
        }
    )

    required = ["open", "high", "low", "close"]

    if not all(x in df.columns for x in required):
        raise ValueError(
            "Data must contain Open, High, Low and Close columns."
        )

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            errors="coerce",
            utc=True
        )
    else:
        df["timestamp"] = pd.date_range(
            end=pd.Timestamp.now(tz="UTC"),
            periods=len(df),
            freq="D"
        )

    for col in required:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=["timestamp"] + required
    )

    df = df[
        (df["high"] >= df["low"]) &
        (df["high"] >= df["open"]) &
        (df["high"] >= df["close"]) &
        (df["low"] <= df["open"]) &
        (df["low"] <= df["close"])
    ]

    df = df.sort_values("timestamp")
    df = df.drop_duplicates("timestamp")
    df = df.reset_index(drop=True)

    if len(df) < 60:
        raise ValueError(
            "At least 60 valid candles are required."
        )

    return df


def inspect_data(df, interval="1day"):
    n = len(df)

    deltas = (
        df["timestamp"]
        .sort_values()
        .diff()
        .dropna()
    )

    median = (
        deltas.median()
        if len(deltas)
        else pd.Timedelta(days=1)
    )

    possible = 0
    weekend_holiday_spans = 0

    if interval in ("1day", "1d", "daily"):
        for a, b in zip(
            df.timestamp.iloc[:-1],
            df.timestamp.iloc[1:]
        ):
            days = pd.date_range(
                a.normalize() + pd.Timedelta(days=1),
                b.normalize() - pd.Timedelta(days=1),
                freq="B"
            )

            if len(days):
                possible += len(days)
                weekend_holiday_spans += 1

    elif median > pd.Timedelta(0):
        possible = int(
            (deltas > median * 2.5).sum()
        )

    return {
        "rows": n,
        "missing_values": int(
            df[["open", "high", "low", "close"]]
            .isna().sum().sum()
        ),
        "duplicate_timestamps": int(
            df.timestamp.duplicated().sum()
        ),
        "possible_missing_business_days": (
            int(possible)
            if interval in ("1day", "1d", "daily")
            else None
        ),
        "large_interval_gaps": (
            int(possible)
            if interval not in ("1day", "1d", "daily")
            else None
        ),
        "weekend_holiday_spans": weekend_holiday_spans,
        "interval": interval,
        "status": (
            "BASIC_CHECK_PASSED"
            if n >= 60
            else "INSUFFICIENT_DATA"
        ),
        "caveat": (
            "Weekends are excluded from daily gap counts. "
            "Public holidays and exchange closures cannot be "
            "confirmed without an exchange calendar."
        )
    }


def enrich(df):
    x = df.copy()

    x["ma20"] = x.close.rolling(20).mean()
    x["ma50"] = x.close.rolling(50).mean()

    x["ema20"] = x.close.ewm(
        span=20,
        adjust=False
    ).mean()

    x["ema50"] = x.close.ewm(
        span=50,
        adjust=False
    ).mean()

    x["ema200"] = x.close.ewm(
        span=200,
        adjust=False
    ).mean()

    delta = x.close.diff()

    gain = delta.clip(lower=0).ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    loss = (-delta.clip(upper=0)).ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    safe_loss = loss.replace(0, float("nan"))
    rs = gain / safe_loss

    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask(
        (loss == 0) & (gain > 0),
        100
    )

    rsi = rsi.mask(
        (loss == 0) & (gain == 0),
        50
    )

    x["rsi"] = rsi

    ema12 = x.close.ewm(
        span=12,
        adjust=False
    ).mean()

    ema26 = x.close.ewm(
        span=26,
        adjust=False
    ).mean()

    x["macd"] = ema12 - ema26

    x["macd_signal"] = x.macd.ewm(
        span=9,
        adjust=False
    ).mean()

    x["macd_hist"] = (
        x.macd - x.macd_signal
    )

    tr = pd.concat(
        [
            x.high - x.low,
            (x.high - x.close.shift()).abs(),
            (x.low - x.close.shift()).abs()
        ],
        axis=1
    ).max(axis=1)

    x["atr"] = tr.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    if "volume" in x.columns:
        x["volume_sma20"] = pd.to_numeric(
            x.volume,
            errors="coerce"
        ).rolling(20).mean()

    return x


def detect_events(df):
    x = enrich(df)
    events = []

    for i in range(50, len(x) - 12):
        r = x.iloc[i]
        p = x.iloc[i - 1]

        found = []

        if (
            pd.notna(r.ma20) and
            pd.notna(r.ma50) and
            pd.notna(p.ma20) and
            pd.notna(p.ma50)
        ):
            if r.ma20 > r.ma50 and p.ma20 <= p.ma50:
                found.append(
                    ("MA20/MA50 Bullish", "LONG")
                )

            if r.ma20 < r.ma50 and p.ma20 >= p.ma50:
                found.append(
                    ("MA20/MA50 Bearish", "SHORT")
                )

        if pd.notna(r.rsi) and pd.notna(p.rsi):
            if r.rsi < 30 and p.rsi >= 30:
                found.append(
                    ("RSI Oversold Cross", "LONG")
                )

            if r.rsi > 70 and p.rsi <= 70:
                found.append(
                    ("RSI Overbought Cross", "SHORT")
                )

        body = abs(r.close - r.open)
        rng = max(r.high - r.low, 1e-12)

        lower = min(r.open, r.close) - r.low
        upper = r.high - max(r.open, r.close)

        if lower > body * 2 and upper < body * 0.8:
            found.append(("Hammer", "LONG"))

        if upper > body * 2 and lower < body * 0.8:
            found.append(("Shooting Star", "SHORT"))

        if (
            r.close > r.open and
            p.close < p.open and
            r.close >= p.open and
            r.open <= p.close
        ):
            found.append(
                ("Bullish Engulfing", "LONG")
            )

        if (
            r.close < r.open and
            p.close > p.open and
            r.open >= p.close and
            r.close <= p.open
        ):
            found.append(
                ("Bearish Engulfing", "SHORT")
            )

        for name, side in found:
            events.append({
                "index": i,
                "pattern": name,
                "side": side
            })

    return events


def test_event(df, event, costs):
    i = event["index"]
    row = df.iloc[i]

    atr = (
        row.atr
        if "atr" in row and pd.notna(row.atr) and row.atr > 0
        else row.close * 0.005
    )

    risk = float(atr)
    entry = float(row.close)
    side = event["side"]

    stop = (
        entry - risk
        if side == "LONG"
        else entry + risk
    )

    target = (
        entry + 4 * risk
        if side == "LONG"
        else entry - 4 * risk
    )

    outcome = 0.0
    reason = "TIMEOUT"

    for j in range(
        i + 1,
        min(i + 11, len(df))
    ):
        z = df.iloc[j]

        stop_hit = (
            z.low <= stop
            if side == "LONG"
            else z.high >= stop
        )

        target_hit = (
            z.high >= target
            if side == "LONG"
            else z.low <= target
        )

        if stop_hit:
            outcome = -1.0
            reason = (
                "STOP_FIRST"
                if target_hit
                else "STOP"
            )
            break

        if target_hit:
            outcome = 4.0
            reason = "TARGET"
            break

    cost = costs["total_cost_r"]

    return {
        **event,
        "entry_index": i,
        "entry": entry,
        "gross_pnl_r": outcome,
        "cost_r": cost,
        "pnl_r": outcome - cost,
        "result": reason
    }


def stats(rows):
    n = len(rows)

    wins = sum(
        1 for x in rows
        if x["result"] == "TARGET"
    )

    losses = sum(
        1 for x in rows
        if x["result"] in ("STOP", "STOP_FIRST")
    )

    timeouts = sum(
        1 for x in rows
        if x["result"] == "TIMEOUT"
    )

    unresolved = sum(
        1 for x in rows
        if x["result"] == "UNRESOLVED"
    )

    resolved = wins + losses

    net = sum(x["pnl_r"] for x in rows)
    gross = sum(x["gross_pnl_r"] for x in rows)

    acc = (
        100 * wins / resolved
        if resolved
        else 0
    )

    avg = net / n if n else 0

    if resolved:
        z = 1.96
        p = wins / resolved
        den = 1 + z * z / resolved

        center = (
            p + z * z / (2 * resolved)
        ) / den

        half = z * math.sqrt(
            (p * (1 - p) / resolved) +
            (z * z / (4 * resolved * resolved))
        ) / den

        ci = [
            round(max(0, center - half) * 100, 2),
            round(min(1, center + half) * 100, 2)
        ]
    else:
        ci = [0, 0]

    return {
        "events": n,
        "trades": resolved,
        "wins": wins,
        "losses": losses,
        "timeouts": timeouts,
        "unresolved": unresolved,
        "accuracy_pct": round(acc, 2),
        "average_r": round(avg, 3),
        "gross_total_r": round(gross, 3),
        "net_total_r": round(net, 3),
        "average_cost_r": (
            round(
                sum(x["cost_r"] for x in rows) / n,
                3
            )
            if n else 0
        ),
        "accuracy_95_ci_pct": ci,
        "win_rate_denominator": (
            "wins + losses; timeouts excluded"
        )
    }


def run_analysis():
    global REPORT

    if DATA.empty:
        raise HTTPException(
            400,
            "Load historical market data first."
        )

    df = enrich(DATA)
    events = detect_events(DATA)
    costs = get_costs()

    tested = [
        test_event(df, e, costs)
        for e in events
    ]

    n = len(DATA)
    split = int(n * 0.7)

    ins = [
        t for t in tested
        if t["index"] + 10 < split
    ]

    oos = [
        t for t in tested
        if t["index"] >= split
        and t["index"] + 10 < n
    ]

    names = sorted(
        set(t["pattern"] for t in tested)
    )

    patterns = {}

    for name in names:
        allp = [
            t for t in tested
            if t["pattern"] == name
        ]

        ip = [
            t for t in ins
            if t["pattern"] == name
        ]

        op = [
            t for t in oos
            if t["pattern"] == name
        ]

        so = stats(op)

        passed = (
            so["trades"] >= 20
            and so["average_r"] > 0
            and so["net_total_r"] > 0
        )

        patterns[name] = {
            "overall": stats(allp),
            "in_sample": stats(ip),
            "out_of_sample": so,
            "screen_passed": passed
        }

    candidate_specs = [
        ("MA crossover", "MA20/MA50 Bullish", "LONG",
         "All valid crossover events"),

        ("MA crossover short", "MA20/MA50 Bearish", "SHORT",
         "All valid crossover events"),

        ("RSI oversold reversal", "RSI Oversold Cross", "LONG",
         "RSI crosses upward from below 30"),

        ("RSI overbought reversal", "RSI Overbought Cross", "SHORT",
         "RSI crosses downward from above 70"),

        ("Hammer reversal", "Hammer", "LONG",
         "Hammer candle condition"),

        ("Shooting-star reversal", "Shooting Star", "SHORT",
         "Shooting-star candle condition"),

        ("Bullish engulfing", "Bullish Engulfing", "LONG",
         "Bullish engulfing candle"),

        ("Bearish engulfing", "Bearish Engulfing", "SHORT",
         "Bearish engulfing candle"),

        ("Trend-filtered hammer", "Hammer", "LONG",
         "Hammer with close above MA50"),

        ("Trend-filtered shooting star", "Shooting Star", "SHORT",
         "Shooting star with close below MA50")
    ]

    candidates = []

    for label, pattern, side, rule in candidate_specs:
        base = [
            t for t in tested
            if t["pattern"] == pattern
            and t["side"] == side
        ]

        if label == "Trend-filtered hammer":
            base = [
                t for t in base
                if pd.notna(
                    df.iloc[t["index"]].ma50
                )
                and df.iloc[t["index"]].close >
                df.iloc[t["index"]].ma50
            ]

        elif label == "Trend-filtered shooting star":
            base = [
                t for t in base
                if pd.notna(
                    df.iloc[t["index"]].ma50
                )
                and df.iloc[t["index"]].close <
                df.iloc[t["index"]].ma50
            ]

        candidate_oos = [
            t for t in base
            if t["index"] >= split
            and t["index"] + 10 < n
        ]

        candidate_ins = [
            t for t in base
            if t["index"] + 10 < split
        ]

        so = stats(candidate_oos)
        si = stats(candidate_ins)
        sa = stats(base)

        qualified = (
            so["trades"] >= 20
            and so["net_total_r"] > 0
            and so["average_r"] > 0
        )

        candidates.append({
            "name": label,
            "rule": rule,
            "overall": sa,
            "in_sample": si,
            "out_of_sample": so,
            "qualified": qualified,
            "status": (
                "RESEARCH_PASS"
                if qualified
                else "NOT_QUALIFIED"
            )
        })

    candidates.sort(
        key=lambda x: (
            x["qualified"],
            x["out_of_sample"]["net_total_r"],
            x["out_of_sample"]["average_r"],
            x["out_of_sample"]["trades"]
        ),
        reverse=True
    )

    for rank, item in enumerate(candidates, 1):
        item["rank"] = rank

    start = int(n * 0.4)

    edges = [
        start,
        start + (n - start) // 3,
        start + 2 * (n - start) // 3,
        n
    ]

    folds = []

    for k in range(3):
        lo, hi = edges[k], edges[k + 1]

        fr = [
            t for t in tested
            if lo <= t["index"]
            and t["index"] + 10 < hi
        ]

        s = stats(fr)

        fold_passed = (
            s["trades"] >= 20
            and s["average_r"] > 0
            and s["net_total_r"] > 0
        )

        folds.append({
            "fold": k + 1,
            "start": str(DATA.timestamp.iloc[lo]),
            "end": str(DATA.timestamp.iloc[hi - 1]),
            **s,
            "positive_average_r": s["average_r"] > 0,
            "qualified": fold_passed,
            "status": (
                "RESEARCH_PASS"
                if fold_passed
                else "NOT_QUALIFIED"
            )
        })

    REPORT = {
        "version": APP_VERSION,
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "data": {
            "rows": n,
            "start": str(DATA.timestamp.min()),
            "end": str(DATA.timestamp.max())
        },

        "overall": stats(tested),
        "in_sample": stats(ins),
        "out_of_sample": stats(oos),
        "patterns": patterns,

        "top_10_candidates": candidates[:10],

        "ranking_method": (
            "Qualification first; then OOS net R, "
            "average R, and resolved sample size. "
            "Ranking does not imply future performance."
        ),

        "walk_forward": {
            "method": (
                "Chronological, full-history test blocks "
                "after 40% warm-up; fixed rule patterns, "
                "not machine-learning training."
            ),
            "folds": folds,
            "qualified_folds": sum(
                x["qualified"] for x in folds
            )
        },

        "cost_model": costs,

        "limitations": [
            "Historical simulation only; not a forecast or live signal.",
            "Timeouts are reported separately and excluded from win-rate denominator.",
            "Timeout P&L is 0R before costs.",
            "Costs are abstract R deductions, not broker-specific fee calculations.",
            "No broker connection or live order execution.",
            "OHLC bars cannot reveal intrabar sequence; stop is assumed first if both levels are touched.",
            "Events can overlap across different pattern families.",
            "Only ten pre-defined rule candidates are tested.",
            "Minimum 20 resolved OOS events required for a research pass.",
            "Insufficient samples are not proof of a strategy."
        ]
    }

    return REPORT


@app.get("/", response_class=HTMLResponse)
def home():
    path = os.path.join(
        STATIC_DIR,
        "index.html"
    )

    if not os.path.exists(path):
        return HTMLResponse(
            "<h1>AI HUNTER LAB</h1><p>Frontend file missing.</p>",
            status_code=500
        )

    with open(path, encoding="utf-8") as f:
        return HTMLResponse(f.read())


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
        "modules": 8
    }


@app.get("/api/settings/costs")
def costs_get():
    return get_costs()


@app.post("/api/settings/costs")
def costs_set(settings: CostSettings):
    with db() as c:
        for k, v in settings.model_dump().items():
            c.execute(
                "INSERT OR REPLACE INTO app_settings(key,value) VALUES(?,?)",
                (k, str(v))
            )

    return {
        "saved": True,
        **get_costs(),
        "note": "Save ke baad historical analysis dobara run karein."
    }


@app.post("/api/market/load")
async def market_load(payload: dict):
    global DATA, DATA_INFO, DATA_QUALITY, REPORT

    symbol = str(
        payload.get("symbol", "XAU/USD")
    ).upper()

    interval = str(
        payload.get("interval", "1day")
    )

    outputsize = int(
        payload.get("outputsize")
        or payload.get("history")
        or 365
    )

    outputsize = max(
        60,
        min(outputsize, 5000)
    )

    if not API_KEY:
        raise HTTPException(
            400,
            "TWELVE_DATA_API_KEY is not configured on the server."
        )

    url = "https://api.twelvedata.com/time_series"

    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": API_KEY,
        "format": "JSON"
    }

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(
                url,
                params=params
            )

            resp.raise_for_status()
            data = resp.json()

        if "values" not in data:
            raise ValueError(
                data.get(
                    "message",
                    "Market data provider returned no values."
                )
            )

        frame = pd.DataFrame(data["values"])

        DATA = normalize_data(frame)

        DATA_INFO = {
            "symbol": symbol,
            "interval": interval,
            "provider": "Twelve Data",
            "loaded_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

        DATA_QUALITY = inspect_data(
            DATA,
            interval
        )

        REPORT = {}

        return {
            "loaded": True,
            "rows": len(DATA),
            "data_info": DATA_INFO,
            "data_quality": DATA_QUALITY
        }

    except Exception as e:
        raise HTTPException(
            502,
            f"Market data load failed: {e}"
        )


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    global DATA, DATA_INFO, DATA_QUALITY, REPORT

    raw = await file.read()

    try:
        filename = (file.filename or "").lower()

        if filename.endswith((".xlsx", ".xls")):
            frame = pd.read_excel(
                io.BytesIO(raw)
            )
        else:
            frame = pd.read_csv(
                io.BytesIO(raw)
            )

        DATA = normalize_data(frame)

        DATA_INFO = {
            "symbol": "UPLOADED DATA",
            "interval": "1day",
            "provider": "User upload",
            "filename": file.filename
        }

        DATA_QUALITY = inspect_data(
            DATA,
            "1day"
        )

        REPORT = {}

        return {
            "loaded": True,
            "rows": len(DATA),
            "data_quality": DATA_QUALITY,
            "data_info": DATA_INFO
        }

    except Exception as e:
        raise HTTPException(
            400,
            str(e)
        )


@app.get("/api/data-quality")
def data_quality():
    if DATA.empty:
        return {
            "loaded": False,
            "status": "NO_DATA"
        }

    return {
        "loaded": True,
        **DATA_QUALITY
    }


@app.get("/api/market/search")
def market_search(q: str = "gold"):
    return {
        "query": q,
        "results": [
            {
                "symbol": "XAU/USD",
                "instrument_name": "Gold / US Dollar",
                "exchange": "FOREX"
            }
        ]
    }


@app.get("/api/technical")
def technical():
    if DATA.empty:
        raise HTTPException(
            400,
            "Load market data first."
        )

    x = enrich(DATA)
    r = x.iloc[-1]

    def val(v):
        return (
            round(float(v), 5)
            if pd.notna(v)
            else None
        )

    close = val(r.close)
    ema20 = val(r.ema20)
    ema50 = val(r.ema50)
    ema200 = val(r.ema200)

    trend = (
        "BULLISH"
        if close is not None and ema20 is not None
        and ema50 is not None
        and close > ema20 > ema50
        else "BEARISH"
        if close is not None and ema20 is not None
        and ema50 is not None
        and close < ema20 < ema50
        else "MIXED"
    )

    rsi = val(r.rsi)
    macd = val(r.macd)
    sig = val(r.macd_signal)

    momentum = (
        "BULLISH"
        if macd is not None and sig is not None and macd > sig
        else "BEARISH"
        if macd is not None and sig is not None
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
        "as_of": str(r.timestamp),
        "symbol": DATA_INFO.get("symbol", "XAU/USD"),
        "close": close,
        "trend_state": trend,
        "ema20": ema20,
        "ema50": ema50,
        "ema200": ema200,
        "rsi14": rsi,
        "rsi_state": rsi_state,
        "macd": macd,
        "macd_signal": sig,
        "macd_momentum": momentum,
        "atr14": val(r.atr),
        "support_20_bar": val(recent.low.min()),
        "resistance_20_bar": val(recent.high.max()),
        "volume": (
            val(r.get("volume"))
            if "volume" in x.columns
            else None
        ),
        "volume_sma20": (
            val(r.get("volume_sma20"))
            if "volume_sma20" in x.columns
            else None
        ),
        "note": (
            "Indicator snapshot from loaded historical candles; "
            "levels are descriptive, not trade instructions."
        )
    }


@app.get("/api/news")
async def news():
    global NEWS_CACHE

    query = (
        '(gold OR XAUUSD OR "Federal Reserve" OR Fed '
        'OR inflation OR CPI OR PCE OR NFP '
        'OR "US Treasury yields" OR dollar)'
    )

    try:
        async with httpx.AsyncClient(
            timeout=18,
            headers={
                "User-Agent": "AI-HUNTER-LAB/7.0 research"
            }
        ) as client:

            resp = await client.get(
                "https://api.gdeltproject.org/api/v2/doc/doc",
                params={
                    "query": query,
                    "mode": "ArtList",
                    "format": "json",
                    "maxrecords": 20,
                    "timespan": "7d",
                    "sort": "HybridRel"
                }
            )

            resp.raise_for_status()
            payload = resp.json()

        articles = (
            payload.get("articles", [])
            if isinstance(payload, dict)
            else []
        )

        headlines = []

        for a in articles[:20]:
            title = str(
                a.get("title") or ""
            ).strip()

            if title:
                headlines.append({
                    "title": title,
                    "url": a.get("url"),
                    "source": a.get("domain") or "Unknown",
                    "published": a.get("seendate")
                })

        result = {
            "status": (
                "ok"
                if headlines
                else "No recent headlines found"
            ),
            "provider": "GDELT public news database",
            "timespan": "Last 7 days",
            "fetched_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "count": len(headlines),
            "headlines": headlines,
            "note": (
                "Headlines are context only; keyword tone "
                "is not a verified macroeconomic conclusion."
            )
        }

        NEWS_CACHE = result
        return result

    except Exception as exc:
        if NEWS_CACHE.get("headlines"):
            return {
                **NEWS_CACHE,
                "status": "STALE CACHE",
                "provider_error": str(exc)[:250]
            }

        return {
            "status": "News temporarily unavailable",
            "provider": "GDELT public news database",
            "count": 0,
            "headlines": [],
            "fetched_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "provider_error": str(exc)[:250],
            "note": (
                "News availability depends on the public provider. "
                "No market conclusion is inferred from missing news."
            )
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
                "why": (
                    "A stronger USD can weigh on USD-priced gold; "
                    "relationship is not constant."
                ),
                "data_status": "Manual/external verification required"
            },
            {
                "factor": "US Treasury yields / real yields",
                "why": (
                    "Changes in yields can affect the opportunity "
                    "cost of holding gold."
                ),
                "data_status": "Manual/external verification required"
            },
            {
                "factor": "Federal Reserve policy",
                "why": (
                    "Rate expectations and policy communication "
                    "can influence gold and USD."
                ),
                "data_status": "Check official Fed releases"
            },
            {
                "factor": "Inflation (CPI / PCE)",
                "why": (
                    "Inflation data can change rate expectations "
                    "and market volatility."
                ),
                "data_status": "Check official release calendar"
            },
            {
                "factor": "Employment (NFP)",
                "why": (
                    "Labour-market surprises can shift USD "
                    "and rate expectations."
                ),
                "data_status": "Check official BLS release"
            },
            {
                "factor": "Geopolitical risk and central-bank demand",
                "why": (
                    "May affect safe-haven demand, but direction "
                    "and persistence are uncertain."
                ),
                "data_status": "Verify with multiple reliable sources"
            }
        ],

        "disclaimer": (
            "This is a research checklist, not a live macro data "
            "terminal or a directional trade call."
        )
    }


@app.post("/api/scan")
def scan():
    report = run_analysis()

    return {
        "status": "completed",
        "report": report,
        "data_quality": DATA_QUALITY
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
        "top_10": REPORT.get("top_10_candidates", [])
    }


@app.get("/api/signals")
def signals():
    return {
        "enabled": False,
        "mode": "SIMULATION ONLY",
        "message": (
            "Live signals and order execution are disabled."
        )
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

    for name, p in REPORT["patterns"].items():
        rows.append({
            "pattern": name,
            **p["out_of_sample"],
            "screen_passed": p["screen_passed"]
        })

    out = io.StringIO()

    if rows:
        w = csv.DictWriter(
            out,
            fieldnames=list(rows[0].keys())
        )

        w.writeheader()
        w.writerows(rows)

    return StreamingResponse(
        iter([out.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition":
            "attachment; filename=ai_hunter_report.csv"
        }
    )


@app.get("/api/report.pdf")
def report_pdf():
    if not REPORT:
        run_analysis()

    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas

        b = io.BytesIO()
        c = canvas.Canvas(b, pagesize=A4)

        y = 800

        c.setFont("Helvetica-Bold", 16)
        c.drawString(
            45,
            y,
            "AI HUNTER LAB v7.0.1 - RESEARCH REPORT"
        )

        y -= 35
        c.setFont("Helvetica", 10)

        overall = REPORT["overall"]
        oos = REPORT["out_of_sample"]

        lines = [
            f"Generated: {REPORT['generated_at']}",
            f"Data rows: {REPORT['data']['rows']}",
            f"Overall events: {overall['events']}",
            f"Overall resolved trades: {overall['trades']}",
            f"Overall wins: {overall['wins']}",
            f"Overall losses: {overall['losses']}",
            f"Overall timeouts: {overall['timeouts']}",
            f"Overall net result: {overall['net_total_r']} R",
            f"OOS events: {oos['events']}",
            f"OOS resolved trades: {oos['trades']}",
            f"OOS net result: {oos['net_total_r']} R",
            (
                "Walk-forward qualified folds: "
                f"{REPORT['walk_forward']['qualified_folds']}/3"
            ),
            "SIMULATION ONLY - not financial advice or a forecast."
        ]

        for line in lines:
            if y < 55:
                c.showPage()
                y = 800
                c.setFont("Helvetica", 10)

            c.drawString(45, y, line)
            y -= 18

        c.save()
        b.seek(0)

        return StreamingResponse(
            b,
            media_type="application/pdf",
            headers={
                "Content-Disposition":
                "attachment; filename=ai_hunter_report.pdf"
            }
        )

    except Exception as e:
        raise HTTPException(
            500,
            f"PDF export unavailable: {e}"
        )


@app.get("/api/paper-trades")
def paper_list():
    with db() as c:
        rows = c.execute(
            "SELECT * FROM paper_trades ORDER BY id DESC"
        ).fetchall()

    return {
        "trades": [dict(r) for r in rows],
        "mode": "VIRTUAL ONLY"
    }


@app.post("/api/paper-trades")
def paper_create(t: PaperTrade):
    side = t.side.upper()

    if side not in ("BUY", "SELL", "LONG", "SHORT"):
        raise HTTPException(
            400,
            "Side must be BUY/SELL or LONG/SHORT."
        )

    with db() as c:
        cur = c.execute(
            """
            INSERT INTO paper_trades(
                symbol,side,entry,stop,target,quantity,
                notes,created_at
            )
            VALUES(?,?,?,?,?,?,?,?)
            """,
            (
                t.symbol,
                side,
                t.entry,
                t.stop,
                t.target,
                t.quantity,
                t.notes,
                datetime.now(timezone.utc).isoformat()
            )
        )

        tid = cur.lastrowid

    return {
        "created": True,
        "id": tid,
        "mode": "VIRTUAL ONLY"
    }


@app.post("/api/paper-trades/{trade_id}/close")
def paper_close(
    trade_id: int,
    payload: CloseTrade
):
    with db() as c:
        row = c.execute(
            "SELECT * FROM paper_trades WHERE id=?",
            (trade_id,)
        ).fetchone()

        if not row:
            raise HTTPException(
                404,
                "Trade not found."
            )

        if row["status"] != "OPEN":
            raise HTTPException(
                400,
                "Trade is already closed."
            )

        direction = (
            1
            if row["side"] in ("BUY", "LONG")
            else -1
        )

        pnl = (
            (payload.exit_price - row["entry"])
            * direction
            * row["quantity"]
        )

        c.execute(
            """
            UPDATE paper_trades
            SET status='CLOSED',
                closed_at=?,
                exit_price=?,
                pnl=?
            WHERE id=?
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                payload.exit_price,
                pnl,
                trade_id
            )
        )

    return {
        "closed": True,
        "pnl": round(pnl, 4),
        "mode": "VIRTUAL ONLY"
    }


@app.delete("/api/paper-trades/{trade_id}")
def paper_delete(trade_id: int):
    with db() as c:
        cur = c.execute(
            "DELETE FROM paper_trades WHERE id=?",
            (trade_id,)
        )

    if cur.rowcount == 0:
        raise HTTPException(
            404,
            "Trade not found."
        )

    return {"deleted": True}


@app.get("/api/paper-trades.csv")
def paper_csv():
    with db() as c:
        rows = [
            dict(r)
            for r in c.execute(
                "SELECT * FROM paper_trades ORDER BY id DESC"
            ).fetchall()
        ]

    out = io.StringIO()

    if rows:
        w = csv.DictWriter(
            out,
            fieldnames=list(rows[0].keys())
        )

        w.writeheader()
        w.writerows(rows)

    return StreamingResponse(
        iter([out.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition":
            "attachment; filename=paper_trades.csv"
        }
    )


if os.path.isdir(STATIC_DIR):
    app.mount(
        "/static",
        StaticFiles(directory=STATIC_DIR),
        name="static"
    )
