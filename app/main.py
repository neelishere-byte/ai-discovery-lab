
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
# AI HUNTER LAB - Historical Research + Paper Trading
# Version 4.0.0
# Educational historical research and simulated paper trading.
# No broker connection. No live trade execution or live signals.
# ============================================================

app = FastAPI(title="AI HUNTER LAB", version="4.0.0")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Set PAPER_DB_PATH to a persistent disk path on Render later.
DB_PATH = os.getenv(
    "PAPER_DB_PATH",
    os.path.join(BASE_DIR, "paper_trades.db")
)

DATA: Optional[pd.DataFrame] = None
REPORT: dict[str, Any] = {}
DATA_INFO: dict[str, Any] = {}

MIN_TRADES = 20
MIN_ACCURACY = 85.0
MIN_OOS_TRADES = 10
MIN_OOS_ACCURACY = 85.0
RR = 2.0
HORIZON = 5
OOS_FRACTION = 0.30

TWELVE_DATA_KEY = os.getenv("TWELVE_DATA_API_KEY", "").strip()
TWELVE_DATA_URL = "https://api.twelvedata.com"


# ============================================================
# REQUEST MODELS
# ============================================================

class LoadRequest(BaseModel):
    symbol: str = "XAU/USD"
    interval: str = "1day"
    outputsize: int = 500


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


# ============================================================
# SQLITE PAPER TRADING DATABASE
# ============================================================

def get_db():
    folder = os.path.dirname(DB_PATH)
    if folder:
        os.makedirs(folder, exist_ok=True)

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_database():
    with get_db() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                entry REAL NOT NULL,
                stop_loss REAL NOT NULL,
                target REAL NOT NULL,
                quantity REAL NOT NULL,
                exit_price REAL,
                pnl REAL,
                status TEXT NOT NULL DEFAULT 'OPEN',
                notes TEXT DEFAULT '',
                close_notes TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                closed_at TEXT
            )
        """)
        db.commit()


init_database()


def trade_to_dict(row):
    return dict(row)


# ============================================================
# COMMON HELPERS
# ============================================================

def _clean_symbol(symbol: str) -> str:
    symbol = (symbol or "").strip().upper()

    if not symbol or len(symbol) > 40:
        raise HTTPException(400, "Please enter a valid symbol.")

    return symbol


def _normalize_ohlc(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(c).strip().lower() for c in frame.columns]

    aliases = {
        "datetime": "date",
        "timestamp": "date",
        "time": "date"
    }

    frame = frame.rename(columns=aliases)

    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in frame.columns]

    if missing:
        raise ValueError(
            "CSV/data must contain Open, High, Low and Close columns."
        )

    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(
            frame["date"], errors="coerce", utc=True
        )
    else:
        frame["date"] = pd.RangeIndex(len(frame))

    for col in required + (
        ["volume"] if "volume" in frame.columns else []
    ):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    frame = (
        frame.dropna(subset=required)
        .sort_values("date")
        .drop_duplicates("date")
        .reset_index(drop=True)
    )

    if len(frame) < 60:
        raise ValueError(
            "At least 60 valid candles are required for historical research."
        )

    if (frame["high"] < frame["low"]).any():
        raise ValueError("Invalid OHLC data: High cannot be below Low.")

    if (frame["high"] < frame["open"]).any() or (
        frame["high"] < frame["close"]
    ).any():
        raise ValueError("Invalid OHLC data: High is inconsistent.")

    if (frame["low"] > frame["open"]).any() or (
        frame["low"] > frame["close"]
    ).any():
        raise ValueError("Invalid OHLC data: Low is inconsistent.")

    return frame


def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()

    x["atr"] = pd.concat([
        x["high"] - x["low"],
        (x["high"] - x["close"].shift()).abs(),
        (x["low"] - x["close"].shift()).abs()
    ], axis=1).max(axis=1).rolling(14).mean()

    x["ma20"] = x["close"].rolling(20).mean()
    x["ma50"] = x["close"].rolling(50).mean()

    delta = x["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, float("nan"))

    x["rsi"] = 100 - (100 / (1 + rs))

    return x


# ============================================================
# HISTORICAL PATTERN RESEARCH
# ============================================================

PATTERNS = [
    ("Bullish Engulfing", "BUY"),
    ("Bearish Engulfing", "SELL"),
    ("Hammer + Confirmation", "BUY"),
    ("Shooting Star + Confirmation", "SELL"),
    ("Bullish Breakout + Retest", "BUY"),
    ("Bearish Breakdown + Retest", "SELL"),
    ("Double Bottom", "BUY"),
    ("Double Top", "SELL"),
    ("Inverse Head & Shoulders", "BUY"),
    ("Head & Shoulders", "SELL"),
]


def _detect_events(df: pd.DataFrame):
    events = []
    rejects = {name: 0 for name, _ in PATTERNS}
    n = len(df)

    for i in range(51, n - 1):
        o, h, l, c = [
            float(df.iloc[i][k])
            for k in ("open", "high", "low", "close")
        ]

        po, ph, pl, pc = [
            float(df.iloc[i - 1][k])
            for k in ("open", "high", "low", "close")
        ]

        atr = df.iloc[i]["atr"]

        if pd.isna(atr) or float(atr) <= 0:
            continue

        body = abs(c - o)
        rng = max(h - l, 1e-12)
        lower_wick = min(o, c) - l
        upper_wick = h - max(o, c)

        def add(name, side, idx=i):
            events.append({
                "setup": name,
                "side": side,
                "index": idx
            })

        if pc < po and c > o and o <= pc and c >= po:
            add("Bullish Engulfing", "BUY")

        if pc > po and c < o and o >= pc and c <= po:
            add("Bearish Engulfing", "SELL")

        if (
            lower_wick >= max(body * 2.0, rng * 0.35)
            and upper_wick <= rng * 0.25
        ):
            add("Hammer + Confirmation", "BUY")

        if (
            upper_wick >= max(body * 2.0, rng * 0.35)
            and lower_wick <= rng * 0.25
        ):
            add("Shooting Star + Confirmation", "SELL")

        if i >= 22:
            prior_high = float(df["high"].iloc[i-20:i-2].max())
            prior_low = float(df["low"].iloc[i-20:i-2].min())
            prev_close = float(df.iloc[i-1]["close"])

            if prev_close > prior_high and l <= prior_high and c > prior_high:
                add("Bullish Breakout + Retest", "BUY")

            if prev_close < prior_low and h >= prior_low and c < prior_low:
                add("Bearish Breakdown + Retest", "SELL")

        if i >= 12:
            lows = df["low"].iloc[i-10:i-1].astype(float).values
            highs = df["high"].iloc[i-10:i-1].astype(float).values

            if len(lows) >= 8:
                a = int(lows.argmin())
                b = int(lows[::-1].argmin())

                if (
                    abs(float(lows[a]) - float(lows[b]))
                    <= float(atr) * 0.35
                    and abs(a - b) >= 3
                    and c > float(df["close"].iloc[i-1])
                ):
                    add("Double Bottom", "BUY")

            if len(highs) >= 8:
                a = int(highs.argmax())
                b = int(highs[::-1].argmax())

                if (
                    abs(float(highs[a]) - float(highs[b]))
                    <= float(atr) * 0.35
                    and abs(a - b) >= 3
                    and c < float(df["close"].iloc[i-1])
                ):
                    add("Double Top", "SELL")

        if i >= 20:
            hh = df["high"].iloc[i-18:i-1].astype(float).values
            ll = df["low"].iloc[i-18:i-1].astype(float).values

            if len(hh) == 17:
                peak = int(hh.argmax())
                trough = int(ll.argmin())

                if 4 <= peak <= 12:
                    left = float(hh[:peak].max())
                    right = float(hh[peak+1:].max())

                    if (
                        float(hh[peak]) > max(left, right)
                        and abs(left - right) <= float(atr) * 0.8
                        and c < float(df.iloc[i-1]["close"])
                    ):
                        add("Head & Shoulders", "SELL")

                if 4 <= trough <= 12:
                    left = float(ll[:trough].min())
                    right = float(ll[trough+1:].min())

                    if (
                        float(ll[trough]) < min(left, right)
                        and abs(left - right) <= float(atr) * 0.8
                        and c > float(df.iloc[i-1]["close"])
                    ):
                        add("Inverse Head & Shoulders", "BUY")

    unique = {
        (e["setup"], e["side"], e["index"]): e
        for e in events
    }

    return list(unique.values()), rejects


def _confirmation(df, event):
    i = event["index"]
    side = event["side"]

    if i + 1 >= len(df):
        return False, "No next candle for confirmation"

    signal = df.iloc[i]
    confirm = df.iloc[i+1]

    if side == "BUY":
        ok = float(confirm["close"]) > float(signal["high"])
    else:
        ok = float(confirm["close"]) < float(signal["low"])

    return (
        (True, "Confirmed")
        if ok
        else (False, "Confirmation candle did not close beyond setup candle")
    )


def _test_event(df, event, segment_start, segment_end):
    i = event["index"]
    side = event["side"]

    ok, reason = _confirmation(df, event)

    if not ok:
        return None, reason

    entry_i = i + 2
    exit_end = entry_i + HORIZON

    if entry_i >= segment_end or exit_end > segment_end:
        return None, "Not enough candles remaining inside this test segment"

    if entry_i < segment_start:
        return None, "Event is outside this test segment"

    atr = float(df.iloc[i]["atr"])

    if not math.isfinite(atr) or atr <= 0:
        return None, "Missing or invalid ATR"

    entry = float(df.iloc[entry_i]["open"])
    risk = atr

    if not math.isfinite(entry) or entry <= 0 or risk <= 0:
        return None, "Invalid entry or risk"

    if side == "BUY":
        stop = entry - risk
        target = entry + RR * risk
    else:
        stop = entry + risk
        target = entry - RR * risk

    future = df.iloc[entry_i:exit_end]

    for _, candle in future.iterrows():
        hi = float(candle["high"])
        lo = float(candle["low"])

        if side == "BUY":
            hit_stop = lo <= stop
            hit_target = hi >= target
        else:
            hit_stop = hi >= stop
            hit_target = lo <= target

        if hit_stop and hit_target:
            return False, "Stop and target both touched; counted conservatively as loss"

        if hit_stop:
            return False, "Stop reached"

        if hit_target:
            return True, "Target reached"

    return False, "Neither level reached within holding horizon"


def _stats(df, events, start, end, setup, side):
    tested = wins = losses = confirmed = 0
    rejection = {}

    for event in events:
        if (
            event["setup"] != setup
            or event["side"] != side
            or not (start <= event["index"] < end)
        ):
            continue

        ok, why = _confirmation(df, event)

        if not ok:
            rejection[why] = rejection.get(why, 0) + 1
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

    accuracy = wins / tested * 100 if tested else 0.0

    return {
        "trades_tested": tested,
        "wins": wins,
        "losses": losses,
        "accuracy": round(accuracy, 2),
        "confirmed": confirmed,
        "rejection_reasons": rejection
    }


def run_research(df):
    df = _add_indicators(df)
    events, _ = _detect_events(df)

    split = max(60, int(len(df) * (1 - OOS_FRACTION)))
    split = min(split, len(df) - HORIZON - 3)

    if split <= 50:
        split = int(len(df) * 0.70)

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
            "setup": setup,
            "side": side,
            **full,
            "in_sample": ins,
            "out_of_sample": oos,
            "qualified": qualified,
            "status": (
                "QUALIFIED FOR HISTORICAL REVIEW"
                if qualified
                else "NEED MORE DATA / CRITERIA NOT MET"
            )
        })

    buys = sorted(
        [r for r in results if r["side"] == "BUY" and r["qualified"]],
        key=lambda r: (r["accuracy"], r["trades_tested"]),
        reverse=True
    )[:5]

    sells = sorted(
        [r for r in results if r["side"] == "SELL" and r["qualified"]],
        key=lambda r: (r["accuracy"], r["trades_tested"]),
        reverse=True
    )[:5]

    return {
        "version": "4.0.0",
        "research_type": "Historical paper research only",
        "data_candles": len(df),
        "data_start": str(df.iloc[0]["date"]),
        "data_end": str(df.iloc[-1]["date"]),
        "split_index": split,
        "in_sample_candles": split,
        "out_of_sample_candles": len(df) - split,
        "minimum_trades": MIN_TRADES,
        "minimum_accuracy": MIN_ACCURACY,
        "minimum_oos_trades": MIN_OOS_TRADES,
        "minimum_oos_accuracy": MIN_OOS_ACCURACY,
        "risk_reward_assumption": "1:2.0",
        "holding_horizon_candles": HORIZON,
        "buy_top5": buys,
        "sell_top5": sells,
        "all_setups": results,
        "research_notes": [
            "Pattern rules are simplified mechanical heuristics.",
            "Out-of-sample events are tested only when confirmation and holding horizon fit inside the segment.",
            "Entry is assumed at the next candle open after confirmation.",
            "If stop and target are both touched in one candle, the result is counted as a loss.",
            "Spread, commissions, slippage, gaps, liquidity and broker-specific prices are not included.",
            "Historical results do not predict future performance.",
            "No live trading signal is produced."
        ]
    }


def _require_data():
    if DATA is None or len(DATA) == 0:
        raise HTTPException(
            400,
            "No historical data loaded. Load data or upload a CSV first."
        )


# ============================================================
# HOME AND STATUS
# ============================================================

@app.get("/", response_class=HTMLResponse)
def home():
    path = os.path.join(STATIC_DIR, "index.html")

    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as file:
            return file.read()

    return """
    <!doctype html>
    <html>
    <body>
        <h2>AI HUNTER LAB v4.0.0</h2>
        <p>Dashboard file not found.</p>
    </body>
    </html>
    """


@app.get("/api/status")
def status():
    return {
        "app": "AI HUNTER LAB",
        "version": "4.0.0",
        "data_loaded": DATA is not None,
        "data_candles": len(DATA) if DATA is not None else 0,
        "data_info": DATA_INFO,
        "research_available": bool(REPORT),
        "paper_trading_available": True,
        "paper_trading_mode": "SIMULATION ONLY",
        "broker_connected": False
    }


# ============================================================
# MARKET DATA
# ============================================================

@app.get("/api/market/search")
async def market_search(symbol: str):
    if not TWELVE_DATA_KEY:
        raise HTTPException(
            503,
            "TWELVE_DATA_API_KEY is not configured in Render environment variables."
        )

    params = {
        "symbol": _clean_symbol(symbol),
        "apikey": TWELVE_DATA_KEY
    }

    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.get(
            f"{TWELVE_DATA_URL}/symbol_search",
            params=params
        )

    response.raise_for_status()
    payload = response.json()

    if payload.get("status") == "error":
        raise HTTPException(
            400,
            payload.get("message", "Symbol search failed")
        )

    return payload


@app.post("/api/market/load")
async def market_load(req: LoadRequest):
    global DATA, REPORT, DATA_INFO

    if not TWELVE_DATA_KEY:
        raise HTTPException(
            503,
            "TWELVE_DATA_API_KEY is not configured in Render environment variables."
        )

    symbol = _clean_symbol(req.symbol)
    interval = req.interval.strip().lower()

    allowed = {
        "1min", "5min", "15min", "30min", "45min",
        "1h", "2h", "4h", "1day", "1week", "1month"
    }

    if interval not in allowed:
        raise HTTPException(
            400,
            f"Interval must be one of: {', '.join(sorted(allowed))}"
        )

    outputsize = max(60, min(int(req.outputsize), 5000))

    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": TWELVE_DATA_KEY,
        "order": "ASC",
        "format": "JSON"
    }

    async with httpx.AsyncClient(timeout=40) as client:
        response = await client.get(
            f"{TWELVE_DATA_URL}/time_series",
            params=params
        )

    response.raise_for_status()
    payload = response.json()

    if payload.get("status") == "error" or "values" not in payload:
        raise HTTPException(
            400,
            payload.get("message", "No historical data returned.")
        )

    try:
        frame = _normalize_ohlc(pd.DataFrame(payload["values"]))
    except Exception as exc:
        raise HTTPException(400, str(exc))

    DATA = frame
    REPORT = {}

    DATA_INFO = {
        "symbol": symbol,
        "interval": interval,
        "source": "Twelve Data",
        "candles": len(frame),
        "start": str(frame.iloc[0]["date"]),
        "end": str(frame.iloc[-1]["date"])
    }

    return {
        "status": "Historical data loaded",
        **DATA_INFO
    }


@app.post("/api/upload")
async def upload_csv(file: UploadFile = File(...)):
    global DATA, REPORT, DATA_INFO

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Please upload a CSV file.")

    raw = await file.read()

    try:
        frame = _normalize_ohlc(pd.read_csv(io.BytesIO(raw)))
    except Exception as exc:
        raise HTTPException(400, f"CSV could not be read: {exc}")

    DATA = frame
    REPORT = {}

    DATA_INFO = {
        "symbol": file.filename,
        "interval": "CSV",
        "source": "Uploaded CSV",
        "candles": len(frame),
        "start": str(frame.iloc[0]["date"]),
        "end": str(frame.iloc[-1]["date"])
    }

    return {
        "status": "CSV loaded",
        **DATA_INFO
    }


# ============================================================
# HISTORICAL SCAN AND RESEARCH
# ============================================================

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

    if not REPORT:
        return run_research(DATA)

    return {
        "buy_top5": REPORT.get("buy_top5", []),
        "sell_top5": REPORT.get("sell_top5", []),
        "criteria": {
            "minimum_trades": MIN_TRADES,
            "minimum_accuracy": MIN_ACCURACY,
            "minimum_oos_trades": MIN_OOS_TRADES,
            "minimum_oos_accuracy": MIN_OOS_ACCURACY
        },
        "research_type": "Historical paper research only"
    }


@app.get("/api/signals")
def signals():
    return {
        "signals": [],
        "message": "Live signals are disabled. Historical research only."
    }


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
        "Setup", "Side", "Trades Tested", "Wins", "Losses",
        "Accuracy %", "Qualified", "OOS Trades", "OOS Accuracy %"
    ])

    for item in REPORT.get("all_setups", []):
        oos = item.get("out_of_sample", {})

        writer.writerow([
            item["setup"],
            item["side"],
            item["trades_tested"],
            item["wins"],
            item["losses"],
            item["accuracy"],
            item["qualified"],
            oos.get("trades_tested", 0),
            oos.get("accuracy", 0)
        ])

    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition":
            "attachment; filename=ai_hunter_research.csv"
        }
    )


@app.get("/api/report.pdf")
def report_pdf():
    _require_data()

    if not REPORT:
        raise HTTPException(400, "Run the historical scan first.")

    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        )
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet
    except ImportError:
        raise HTTPException(
            503,
            "PDF support unavailable. Add reportlab to requirements.txt."
        )

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()

    story = [
        Paragraph(
            "AI HUNTER LAB - Historical Research Report v4.0.0",
            styles["Title"]
        ),
        Spacer(1, 10),
        Paragraph(
            "Historical research only. Not a live signal or financial recommendation.",
            styles["BodyText"]
        ),
        Spacer(1, 10),
        Paragraph(
            f"Candles: {REPORT['data_candles']} | "
            f"Period: {REPORT['data_start']} to {REPORT['data_end']}",
            styles["BodyText"]
        ),
        Spacer(1, 12)
    ]

    rows = [[
        "Setup", "Side", "Tests", "Wins", "Losses",
        "Accuracy", "OOS tests", "OOS acc."
    ]]

    for item in REPORT["all_setups"]:
        oos = item["out_of_sample"]

        rows.append([
            item["setup"],
            item["side"],
            item["trades_tested"],
            item["wins"],
            item["losses"],
            f"{item['accuracy']}%",
            oos["trades_tested"],
            f"{oos['accuracy']}%"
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

    for note in REPORT["research_notes"]:
        story.append(Paragraph("• " + note, styles["BodyText"]))
        story.append(Spacer(1, 4))

    doc.build(story)
    buffer.seek(0)

    return StreamingResponse(
        buffer,
        media_type="application/pdf",
        headers={
            "Content-Disposition":
            "attachment; filename=ai_hunter_research.pdf"
        }
    )


# ============================================================
# PAPER TRADING - CREATE A SIMULATED TRADE
# ============================================================

@app.post("/api/paper-trades")
def create_paper_trade(req: PaperTradeRequest):
    symbol = _clean_symbol(req.symbol)
    side = req.side.strip().upper()

    if side not in ("BUY", "SELL"):
        raise HTTPException(400, "Side must be BUY or SELL.")

    prices = [req.entry, req.stop_loss, req.target, req.quantity]

    if not all(math.isfinite(float(value)) for value in prices):
        raise HTTPException(400, "All values must be finite numbers.")

    if side == "BUY":
        if not (req.stop_loss < req.entry < req.target):
            raise HTTPException(
                400,
                "For simulated BUY: Stop Loss < Entry < Target."
            )
    else:
        if not (req.target < req.entry < req.stop_loss):
            raise HTTPException(
                400,
                "For simulated SELL: Target < Entry < Stop Loss."
            )

    created_at = datetime.now(timezone.utc).isoformat()

    with get_db() as db:
        cursor = db.execute("""
            INSERT INTO paper_trades (
                symbol, side, entry, stop_loss, target,
                quantity, status, notes, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
        """, (
            symbol,
            side,
            float(req.entry),
            float(req.stop_loss),
            float(req.target),
            float(req.quantity),
            req.notes,
            created_at
        ))

        trade_id = cursor.lastrowid
        db.commit()

        row = db.execute(
            "SELECT * FROM paper_trades WHERE id = ?",
            (trade_id,)
        ).fetchone()

    return {
        "status": "Paper trade saved",
        "mode": "SIMULATION ONLY",
        "trade": trade_to_dict(row)
    }


# ============================================================
# PAPER TRADING - LIST TRADES AND SUMMARY
# ============================================================

@app.get("/api/paper-trades")
def get_paper_trades():
    with get_db() as db:
        rows = db.execute("""
            SELECT * FROM paper_trades
            ORDER BY id DESC
        """).fetchall()

    trades = [trade_to_dict(row) for row in rows]

    total = len(trades)
    wins = sum(t["status"] == "WIN" for t in trades)
    losses = sum(t["status"] == "LOSS" for t in trades)
    opened = sum(t["status"] == "OPEN" for t in trades)

    completed = wins + losses
    win_rate = round(wins / completed * 100, 2) if completed else 0

    closed_pnl = sum(
        float(t["pnl"] or 0)
        for t in trades
        if t["status"] in ("WIN", "LOSS")
    )

    return {
        "mode": "EDUCATIONAL PAPER SIMULATION ONLY",
        "total_trades": total,
        "wins": wins,
        "losses": losses,
        "open_trades": opened,
        "completed_trades": completed,
        "win_rate_percent": win_rate,
        "simulated_total_pnl": round(closed_pnl, 6),
        "trades": trades
    }


# ============================================================
# PAPER TRADING - CLOSE A SIMULATED TRADE
# ============================================================

@app.post("/api/paper-trades/{trade_id}/close")
def close_paper_trade(
    trade_id: int,
    req: PaperTradeCloseRequest
):
    if not math.isfinite(float(req.exit_price)) or req.exit_price <= 0:
        raise HTTPException(400, "Exit price must be a valid positive number.")

    with get_db() as db:
        row = db.execute(
            "SELECT * FROM paper_trades WHERE id = ?",
            (trade_id,)
        ).fetchone()

        if row is None:
            raise HTTPException(404, "Paper trade not found.")

        if row["status"] != "OPEN":
            raise HTTPException(400, "This paper trade is already closed.")

        if row["side"] == "BUY":
            pnl = (
                float(req.exit_price) - float(row["entry"])
            ) * float(row["quantity"])
        else:
            pnl = (
                float(row["entry"]) - float(req.exit_price)
            ) * float(row["quantity"])

        if pnl > 0:
            status_value = "WIN"
        elif pnl < 0:
            status_value = "LOSS"
        else:
            status_value = "BREAKEVEN"

        closed_at = datetime.now(timezone.utc).isoformat()

        db.execute("""
            UPDATE paper_trades
            SET exit_price = ?,
                pnl = ?,
                status = ?,
                close_notes = ?,
                closed_at = ?
            WHERE id = ?
        """, (
            float(req.exit_price),
            round(pnl, 6),
            status_value,
            req.notes,
            closed_at,
            trade_id
        ))

        db.commit()

        updated = db.execute(
            "SELECT * FROM paper_trades WHERE id = ?",
            (trade_id,)
        ).fetchone()

    return {
        "status": "Paper trade closed",
        "mode": "SIMULATION ONLY",
        "trade": trade_to_dict(updated),
        "explanation": (
            "Positive simulated P/L = WIN; negative = LOSS; "
            "zero = BREAKEVEN. This is not actual money."
        )
    }


# ============================================================
# PAPER TRADING - CSV EXPORT
# ============================================================

@app.get("/api/paper-trades.csv")
def paper_trades_csv():
    with get_db() as db:
        rows = db.execute("""
            SELECT * FROM paper_trades
            ORDER BY id DESC
        """).fetchall()

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "ID", "Symbol", "Side", "Entry", "Stop Loss",
        "Target", "Quantity", "Exit Price", "Simulated P/L",
        "Status", "Notes", "Created At", "Closed At"
    ])

    for row in rows:
        item = trade_to_dict(row)

        writer.writerow([
            item["id"],
            item["symbol"],
            item["side"],
            item["entry"],
            item["stop_loss"],
            item["target"],
            item["quantity"],
            item["exit_price"],
            item["pnl"],
            item["status"],
            item["notes"],
            item["created_at"],
            item["closed_at"]
        ])

    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition":
            "attachment; filename=ai_hunter_paper_trades.csv"
        }
    )


# ============================================================
# PAPER TRADING - SINGLE TRADE DETAILS
# ============================================================

@app.get("/api/paper-trades/{trade_id}")
def get_paper_trade(trade_id: int):
    with get_db() as db:
        row = db.execute(
            "SELECT * FROM paper_trades WHERE id = ?",
            (trade_id,)
        ).fetchone()

    if row is None:
        raise HTTPException(404, "Paper trade not found.")

    return {
        "mode": "SIMULATION ONLY",
        "trade": trade_to_dict(row)
    }


# ============================================================
# STATIC FILES
# ============================================================

if os.path.isdir(STATIC_DIR):
    app.mount(
        "/static",
        StaticFiles(directory=STATIC_DIR),
        name="static"
    )
