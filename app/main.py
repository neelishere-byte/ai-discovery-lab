import io
import os
from datetime import datetime, timedelta

import pandas as pd
import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

app = FastAPI(title="AI HUNTER LAB", version="3.3.0")

# Note: DATA and REPORT are process memory. If the service restarts, load data again.
DATA = None
REPORT = []
BASE = "https://api.twelvedata.com"

# Educational historical-research settings; not trading recommendations.
MIN_TRADES = 20
MIN_ACCURACY = 85.0
RR = 2.0
HORIZON = 5

BUY_SETUPS = [
    "Bullish Engulfing",
    "Double Bottom",
    "Hammer + Confirmation",
    "Inverse Head & Shoulders",
    "Bullish Breakout + Retest",
]
SELL_SETUPS = [
    "Bearish Engulfing",
    "Double Top",
    "Shooting Star + Confirmation",
    "Head & Shoulders",
    "Bearish Breakdown + Retest",
]


def tidy(df):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.rename(columns={
        "timestamp": "date", "datetime": "date", "time": "date",
        "o": "open", "h": "high", "l": "low", "c": "close"
    })
    if not all(c in df.columns for c in ["open", "high", "low", "close"]):
        raise ValueError("OHLC columns required: Date, Open, High, Low, Close.")
    if "date" not in df:
        df["date"] = range(1, len(df) + 1)

    for c in ["open", "high", "low", "close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df.high >= df.low) & (df.close > 0)].copy()

    # Sort oldest to newest and remove duplicate timestamps where possible.
    try:
        df["_sort_date"] = pd.to_datetime(df["date"], errors="coerce")
        if df["_sort_date"].notna().any():
            df = df.sort_values("_sort_date")
            df = df.drop_duplicates(subset=["_sort_date"], keep="last")
            df = df.drop(columns=["_sort_date"])
    except Exception:
        pass

    df = df.reset_index(drop=True)
    if len(df) < 30:
        raise ValueError("At least 30 valid candles are required.")
    return df


def swings(series, high=True):
    values = series.tolist()
    found = []
    for i in range(3, len(values) - 3):
        window = values[i - 3:i + 4]
        if (high and values[i] == max(window)) or (
            not high and values[i] == min(window)
        ):
            found.append((i, values[i]))
    return found


def detect(df):
    highs = swings(df.high)
    lows = swings(df.low, False)
    out = []

    def add(name, i, note, score):
        out.append({
            "pattern": name,
            "candle": int(i),
            "date": str(df.iloc[i].date),
            "match_score": score,
            "detail": note,
        })

    for (i, a), (j, b) in zip(highs, highs[1:]):
        if j - i >= 5 and abs(a - b) / max(abs(a), abs(b), 1e-9) < 0.025:
            add("Double Top", j, "Two nearby swing highs.", 85)

    for (i, a), (j, b) in zip(lows, lows[1:]):
        if j - i >= 5 and abs(a - b) / max(abs(a), abs(b), 1e-9) < 0.025:
            add("Double Bottom", j, "Two nearby swing lows.", 85)

    for seq, name, inverse in [
        (highs, "Head & Shoulders", False),
        (lows, "Inverse Head & Shoulders", True),
    ]:
        for k in range(len(seq) - 2):
            (i, a), (j, b), (m, c) = seq[k:k + 3]
            shoulders = abs(a - c) / max(abs(a), abs(c), 1e-9) < 0.06
            middle = (b < a * 0.985 and b < c * 0.985) if inverse else (
                b > a * 1.015 and b > c * 1.015
            )
            if j - i >= 3 and m - j >= 3 and shoulders and middle:
                add(name, m, "Three swing points with a prominent middle point.", 82)

    for i in range(1, len(df)):
        o, h, l, c = [
            float(df.iloc[i][x]) for x in ("open", "high", "low", "close")
        ]
        po, pc = float(df.iloc[i - 1].open), float(df.iloc[i - 1].close)
        body = abs(c - o)
        rng = max(h - l, 1e-9)
        lower = min(o, c) - l
        upper = h - max(o, c)

        if body / rng < 0.12:
            add("Doji", i, "Open and close are close together.", 70)
        if c > o and pc < po and c >= po and o <= pc:
            add("Bullish Engulfing", i, "Current body covers previous bearish body.", 75)
        if c < o and pc > po and o >= pc and c <= po:
            add("Bearish Engulfing", i, "Current body covers previous bullish body.", 75)
        if lower > body * 2 and upper < max(body, 1e-9) * 0.7:
            add("Hammer-like Candle", i, "Long lower wick and small body.", 68)
        if upper > body * 2 and lower < max(body, 1e-9) * 0.7:
            add("Shooting-star-like Candle", i, "Long upper wick and small body.", 68)

    out.sort(key=lambda x: x["candle"])
    return out[-500:]


def atr_series(df, period=14):
    prev = df.close.shift(1)
    tr = pd.concat([
        (df.high - df.low).abs(),
        (df.high - prev).abs(),
        (df.low - prev).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def build_setup_events(df):
    """Find raw candidate events. Confirmation is measured separately."""
    events = {name: [] for name in BUY_SETUPS + SELL_SETUPS}
    highs = swings(df.high)
    lows = swings(df.low, False)

    for i in range(2, len(df) - 2):
        r = df.iloc[i]
        p = df.iloc[i - 1]
        o, h, l, c = map(float, (r.open, r.high, r.low, r.close))
        po, pc = float(p.open), float(p.close)
        body = abs(c - o)
        lower = min(o, c) - l
        upper = h - max(o, c)

        if c > o and pc < po and c >= po and o <= pc:
            events["Bullish Engulfing"].append(i)
        if c < o and pc > po and o >= pc and c <= po:
            events["Bearish Engulfing"].append(i)
        if lower > body * 2 and upper < max(body, 1e-9) * 0.7:
            events["Hammer + Confirmation"].append(i)
        if upper > body * 2 and lower < max(body, 1e-9) * 0.7:
            events["Shooting Star + Confirmation"].append(i)

    for (i, a), (j, b) in zip(highs, highs[1:]):
        if j - i >= 5 and abs(a - b) / max(abs(a), abs(b), 1e-9) < 0.025:
            events["Double Top"].append(j)

    for (i, a), (j, b) in zip(lows, lows[1:]):
        if j - i >= 5 and abs(a - b) / max(abs(a), abs(b), 1e-9) < 0.025:
            events["Double Bottom"].append(j)

    for seq, name, inverse in [
        (highs, "Head & Shoulders", False),
        (lows, "Inverse Head & Shoulders", True),
    ]:
        for k in range(len(seq) - 2):
            (i, a), (j, b), (m, c) = seq[k:k + 3]
            shoulders = abs(a - c) / max(abs(a), abs(c), 1e-9) < 0.06
            middle = (b < a * 0.985 and b < c * 0.985) if inverse else (
                b > a * 1.015 and b > c * 1.015
            )
            if j - i >= 3 and m - j >= 3 and shoulders and middle:
                events[name].append(m)

    atr = atr_series(df)
    for i in range(21, len(df) - 2):
        prior_high = float(df.high.iloc[i - 20:i].max())
        prior_low = float(df.low.iloc[i - 20:i].min())
        atr_value = atr.iloc[i]
        if pd.isna(atr_value):
            continue
        tolerance = max(float(atr_value) * 0.25, 1e-9)

        if (
            float(df.close.iloc[i]) > prior_high
            and abs(float(df.low.iloc[i + 1]) - prior_high) <= tolerance
        ):
            events["Bullish Breakout + Retest"].append(i)

        if (
            float(df.close.iloc[i]) < prior_low
            and abs(float(df.high.iloc[i + 1]) - prior_low) <= tolerance
        ):
            events["Bearish Breakdown + Retest"].append(i)

    return {key: sorted(set(value)) for key, value in events.items()}


def is_confirmed(df, signal_i, side):
    confirm_i = signal_i + 1
    if confirm_i >= len(df):
        return False
    signal = df.iloc[signal_i]
    confirm = df.iloc[confirm_i]
    if side == "BUY":
        return float(confirm.close) > float(signal.high)
    return float(confirm.close) < float(signal.low)


def evaluate_event(df, atr, signal_i, side):
    """
    Educational historical simulation.
    Confirmation candle follows the pattern; entry is next candle open.
    If stop and target are both touched in one candle, count it as a loss.
    """
    confirm_i = signal_i + 1
    entry_i = signal_i + 2

    if entry_i >= len(df) or confirm_i >= len(df):
        return None
    if not is_confirmed(df, signal_i, side):
        return None

    vol = atr.iloc[confirm_i]
    if pd.isna(vol) or float(vol) <= 0:
        return None

    signal = df.iloc[signal_i]
    confirm = df.iloc[confirm_i]
    entry = float(df.open.iloc[entry_i])
    vol = float(vol)

    if side == "BUY":
        stop = min(float(signal.low), float(confirm.low)) - 0.10 * vol
        risk = entry - stop
        if risk <= 0:
            return None
        target = entry + RR * risk
    else:
        stop = max(float(signal.high), float(confirm.high)) + 0.10 * vol
        risk = stop - entry
        if risk <= 0:
            return None
        target = entry - RR * risk

    end_i = min(len(df) - 1, entry_i + HORIZON - 1)
    outcome = "OPEN"
    exit_price = float(df.close.iloc[end_i])
    exit_i = end_i

    for k in range(entry_i, end_i + 1):
        bar = df.iloc[k]
        if side == "BUY":
            hit_sl = float(bar.low) <= stop
            hit_tp = float(bar.high) >= target
        else:
            hit_sl = float(bar.high) >= stop
            hit_tp = float(bar.low) <= target

        if hit_sl and hit_tp:
            outcome, exit_price, exit_i = "LOSS", stop, k
            break
        if hit_sl:
            outcome, exit_price, exit_i = "LOSS", stop, k
            break
        if hit_tp:
            outcome, exit_price, exit_i = "WIN", target, k
            break

    if outcome == "OPEN":
        move = (exit_price - entry) if side == "BUY" else (entry - exit_price)
        outcome = "WIN" if move > 0 else "LOSS"

    return {
        "side": side,
        "signal_date": str(df.date.iloc[signal_i]),
        "confirmation_date": str(df.date.iloc[confirm_i]),
        "entry_date": str(df.date.iloc[entry_i]),
        "entry": round(entry, 6),
        "stop_loss": round(stop, 6),
        "target": round(target, 6),
        "outcome": outcome,
        "exit_date": str(df.date.iloc[exit_i]),
    }


def make_ranker(df):
    events = build_setup_events(df)
    atr = atr_series(df)
    definitions = (
        [(name, "BUY") for name in BUY_SETUPS]
        + [(name, "SELL") for name in SELL_SETUPS]
    )

    rankings = []
    latest_signals = []

    for name, side in definitions:
        event_indices = events.get(name, [])
        confirmed_indices = [
            i for i in event_indices if is_confirmed(df, i, side)
        ]
        trades = []
        for i in event_indices:
            result = evaluate_event(df, atr, i, side)
            if result is not None:
                trades.append(result)

        wins = sum(t["outcome"] == "WIN" for t in trades)
        total = len(trades)
        losses = total - wins
        accuracy = round(100 * wins / total, 2) if total else None
        qualified = (
            total >= MIN_TRADES
            and accuracy is not None
            and accuracy >= MIN_ACCURACY
        )

        if qualified:
            status_text = "QUALIFIED — HISTORICAL RESEARCH ONLY"
        elif total < MIN_TRADES:
            status_text = "NEED MORE DATA"
        else:
            status_text = "BELOW 85% — NOT QUALIFIED"

        rankings.append({
            "setup": name,
            "side": side,
            "pattern_events": len(event_indices),
            "confirmed_events": len(confirmed_indices),
            "trades_tested": total,
            "wins": wins,
            "losses": losses,
            "accuracy": accuracy,
            "qualified": qualified,
            "status": status_text,
        })

        # Only show a candidate if the latest available candle confirms it.
        for i in reversed(event_indices):
            if i + 1 != len(df) - 1:
                continue
            if is_confirmed(df, i, side):
                latest_signals.append({
                    "setup": name,
                    "side": side,
                    "signal_date": str(df.date.iloc[i]),
                    "confirmation_date": str(df.date.iloc[i + 1]),
                    "status": "HISTORICAL PAPER-RESEARCH CANDIDATE",
                })
                break

    rankings.sort(
        key=lambda x: (
            x["qualified"],
            x["accuracy"] if x["accuracy"] is not None else -1,
            x["trades_tested"],
        ),
        reverse=True,
    )

    return {
        "minimum_trades": MIN_TRADES,
        "minimum_accuracy": MIN_ACCURACY,
        "risk_reward_assumption": f"1:{RR}",
        "holding_horizon_candles": HORIZON,
        "data_candles": len(df),
        "data_start": str(df.iloc[0].date),
        "data_end": str(df.iloc[-1].date),
        "buy_top5": [
            x for x in rankings if x["side"] == "BUY" and x["qualified"]
        ][:5],
        "sell_top5": [
            x for x in rankings if x["side"] == "SELL" and x["qualified"]
        ][:5],
        "all_setups": rankings,
        "latest_confirmed_candidates": latest_signals,
        "diagnostic_note": (
            "pattern_events = raw detected patterns; confirmed_events = "
            "patterns passing the next-candle close rule; trades_tested = "
            "confirmed events with valid entry and ATR-based risk."
        ),
        "notice": (
            "Educational historical paper research only. Results are not "
            "forecasts or financial advice. No spread, fees, slippage, gaps, "
            "or out-of-sample validation are included."
        ),
    }


def api_key():
    key = os.getenv("TWELVE_DATA_API_KEY", "").strip()
    if not key:
        raise HTTPException(
            503,
            "Set TWELVE_DATA_API_KEY in Render Environment Variables."
        )
    return key


@app.get("/", response_class=HTMLResponse)
def home():
    path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    if not os.path.exists(path):
        raise HTTPException(500, "app/static/index.html missing")
    with open(path, encoding="utf-8") as file:
        return file.read()


@app.get("/api/status")
def status():
    return {
        "status": "online",
        "version": "3.3.0",
        "api_key_configured": bool(os.getenv("TWELVE_DATA_API_KEY")),
        "ranker": "enabled",
        "minimum_accuracy": MIN_ACCURACY,
        "minimum_trades": MIN_TRADES,
    }


@app.get("/api/market/search")
async def search_symbol(q: str, market: str = "All"):
    if not q.strip():
        raise HTTPException(400, "Enter a company name or symbol.")

    params = {"symbol": q.strip(), "apikey": api_key()}
    async with httpx.AsyncClient(timeout=25) as client:
        response = await client.get(BASE + "/symbol_search", params=params)

    data = response.json()
    if response.status_code != 200 or data.get("status") == "error":
        raise HTTPException(
            502, data.get("message", "Symbol search unavailable.")
        )

    results = []
    for item in data.get("data", [])[:40]:
        typ = (
            str(item.get("instrument_type", ""))
            + " "
            + str(item.get("type", ""))
        ).lower()
        symbol = str(item.get("symbol", "")).upper()

        if "crypto" in typ:
            category = "Crypto"
        elif "forex" in typ or (
            "/" in symbol and len(symbol.replace("/", "")) == 6
        ):
            category = "Forex"
        elif "commod" in typ or symbol.startswith("XAU"):
            category = "Commodities"
        elif "index" in typ:
            category = "Indices"
        elif "stock" in typ or "equity" in typ:
            category = "Stocks"
        else:
            category = "Other"

        results.append({
            "symbol": item.get("symbol", ""),
            "name": item.get("instrument_name") or item.get("name") or "",
            "exchange": item.get("exchange") or item.get("mic_code") or "",
            "country": item.get("country") or "",
            "category": category,
        })

    if market != "All":
        results = [x for x in results if x["category"] == market]

    return {
        "results": results,
        "note": "Available symbols depend on provider coverage and subscription.",
    }


@app.post("/api/market/load")
async def load_market(body: dict):
    global DATA, REPORT

    symbol = str(body.get("symbol", "")).strip()
    interval = str(body.get("interval", "1day"))
    period = str(body.get("period", "1y"))

    days = {
        "1d": 1, "1m": 31, "6m": 183, "1y": 365,
        "5y": 1826, "10y": 3652,
    }
    valid_intervals = {
        "1min", "5min", "15min", "30min", "45min",
        "1h", "2h", "4h", "8h", "1day", "1week", "1month",
    }

    if not symbol:
        raise HTTPException(400, "Select a symbol first.")
    if interval not in valid_intervals or period not in days:
        raise HTTPException(400, "Invalid interval or range.")

    end_date = datetime.utcnow().date()
    start_date = end_date - timedelta(days=days[period])
    params = {
        "symbol": symbol,
        "interval": interval,
        "start_date": str(start_date),
        "end_date": str(end_date),
        "outputsize": 5000,
        "order": "ASC",
        "apikey": api_key(),
    }

    async with httpx.AsyncClient(timeout=40) as client:
        response = await client.get(BASE + "/time_series", params=params)

    data = response.json()
    if (
        response.status_code != 200
        or data.get("status") == "error"
        or not data.get("values")
    ):
        raise HTTPException(
            502,
            data.get(
                "message",
                "No data returned. Check symbol, plan, history access and API credits."
            ),
        )

    try:
        loaded = tidy(
            pd.DataFrame(data["values"]).rename(columns={"datetime": "date"})
        )
    except Exception as exc:
        raise HTTPException(502, f"Could not process provider data: {exc}")

    DATA = loaded
    REPORT = detect(loaded)

    counts = {}
    for pattern in REPORT:
        counts[pattern["pattern"]] = counts.get(pattern["pattern"], 0) + 1

    return {
        "symbol": symbol,
        "interval": interval,
        "requested_history": period,
        "rows": len(loaded),
        "start": str(loaded.iloc[0].date),
        "end": str(loaded.iloc[-1].date),
        "patterns": REPORT,
        "counts": counts,
        "note": (
            "Historical data loaded. Match scores are rule-based similarities, "
            "not probabilities or predictions."
        ),
    }


@app.post("/api/scan")
async def scan_csv(file: UploadFile = File(...)):
    global DATA, REPORT

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Upload a CSV file.")

    try:
        raw = await file.read()
        DATA = tidy(pd.read_csv(io.BytesIO(raw)))
        REPORT = detect(DATA)

        counts = {}
        for pattern in REPORT:
            counts[pattern["pattern"]] = counts.get(pattern["pattern"], 0) + 1

        return {
            "rows": len(DATA),
            "start": str(DATA.iloc[0].date),
            "end": str(DATA.iloc[-1].date),
            "patterns": REPORT,
            "counts": counts,
        }
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/ranker")
def ranker():
    if DATA is None:
        raise HTTPException(400, "Load market data or scan a CSV first.")
    return make_ranker(DATA)


@app.get("/api/signals")
def paper_signals():
    if DATA is None:
        raise HTTPException(400, "Load market data or scan a CSV first.")
    result = make_ranker(DATA)
    return {
        "candidates": result["latest_confirmed_candidates"],
        "notice": (
            "Historical research candidates only. No broker orders are placed."
        ),
    }


@app.get("/api/report.pdf")
def report_pdf():
    if DATA is None:
        raise HTTPException(400, "Load market data or scan a CSV first.")

    buffer = io.BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()

    story = [
        Paragraph("AI HUNTER LAB — Pattern Research Report", styles["Title"]),
        Spacer(1, 10),
        Paragraph(
            f"Candles: {len(DATA)} | {DATA.iloc[0].date} to {DATA.iloc[-1].date}",
            styles["Normal"],
        ),
        Spacer(1, 12),
    ]

    rows = [["Pattern", "Date", "Score", "Note"]]
    rows += [
        [
            item["pattern"],
            item["date"],
            str(item["match_score"]) + "%",
            item["detail"],
        ]
        for item in REPORT[:120]
    ]
    if len(rows) == 1:
        rows.append(["No patterns", "", "", ""])

    table = Table(rows, repeatRows=1, colWidths=[110, 85, 50, 245])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#233653")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.extend([
        table,
        Spacer(1, 12),
        Paragraph(
            "Educational historical research only. Match scores are rule-based "
            "similarity scores, not probabilities, forecasts, trading signals "
            "or guarantees. Data coverage depends on the provider and plan.",
            styles["BodyText"],
        ),
    ])

    document.build(story)
    buffer.seek(0)
    return StreamingResponse(
        buffer,
        media_type="application/pdf",
        headers={
            "Content-Disposition":
                "attachment; filename=ai_hunter_pattern_report.pdf"
        },
    )
