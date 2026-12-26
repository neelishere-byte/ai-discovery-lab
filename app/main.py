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
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from app.strategy_discovery import discover

APP_VERSION = "9.4.0"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
DB_PATH = os.environ.get("DATABASE_PATH", os.path.join(BASE_DIR, "ai_hunter_lab.db"))
API_KEY = os.environ.get("TWELVE_DATA_API_KEY", "").strip()

MIN_OOS_RESOLVED = 100
MAX_DRAWDOWN_R = 20.0
MIN_POSITIVE_WF_FOLDS = 2
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
SUPPORTED_INTERVALS = ("1min", "5min", "15min", "30min", "45min", "1h", "2h", "4h", "8h", "1day", "1week", "1month")
INTERVAL_SECONDS = {"1min": 60, "5min": 300, "15min": 900, "30min": 1800, "45min": 2700, "1h": 3600, "2h": 7200, "4h": 14400, "8h": 28800, "1day": 86400, "1week": 604800}
app = FastAPI(title="AI HUNTER LAB", version=APP_VERSION)

DATA = pd.DataFrame()
DATA_INFO = {}
DATA_QUALITY = {}
REPORT = {}
NEWS_CACHE = {"status": "News not loaded", "headlines": [], "fetched_at": None}

DEFAULT_COSTS = {"spread_cost_r": 0.0, "commission_cost_r": 0.0, "slippage_cost_r": 0.0}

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
            id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL, side TEXT NOT NULL,
            entry REAL NOT NULL, stop REAL, target REAL, quantity REAL DEFAULT 1,
            status TEXT DEFAULT 'OPEN', notes TEXT DEFAULT '', created_at TEXT NOT NULL,
            closed_at TEXT, exit_price REAL, pnl REAL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS paper_auto_runs(
            id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL, strategy TEXT NOT NULL,
            created_at TEXT NOT NULL, candle_count INTEGER NOT NULL, event_count INTEGER NOT NULL,
            wins INTEGER NOT NULL, losses INTEGER NOT NULL, timeouts INTEGER NOT NULL,
            net_r REAL NOT NULL, report_json TEXT NOT NULL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS paper_auto_records(
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER NOT NULL, strategy TEXT NOT NULL,
            pattern TEXT NOT NULL, side TEXT NOT NULL, event_time TEXT NOT NULL,
            entry REAL NOT NULL, stop REAL NOT NULL, target REAL NOT NULL, exit_price REAL NOT NULL,
            result TEXT NOT NULL, gross_r REAL NOT NULL, cost_r REAL NOT NULL, net_r REAL NOT NULL,
            FOREIGN KEY(run_id) REFERENCES paper_auto_runs(id))""")
        c.execute("""CREATE TABLE IF NOT EXISTS app_settings(key TEXT PRIMARY KEY, value TEXT NOT NULL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS market_dataset(id INTEGER PRIMARY KEY CHECK(id=1), symbol TEXT NOT NULL, info_json TEXT NOT NULL, quality_json TEXT NOT NULL, candles_json TEXT NOT NULL, saved_at TEXT NOT NULL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS market_datasets(symbol TEXT NOT NULL, interval TEXT NOT NULL, info_json TEXT NOT NULL, quality_json TEXT NOT NULL, candles_json TEXT NOT NULL, saved_at TEXT NOT NULL, PRIMARY KEY(symbol, interval))""")
        for key, value in DEFAULT_COSTS.items():
            c.execute("INSERT OR IGNORE INTO app_settings(key,value) VALUES(?,?)", (key, str(value)))
init_db()

def now_iso():
    return datetime.now(timezone.utc).isoformat()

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
    result["total_cost_r"] = round(sum(result[k] for k in DEFAULT_COSTS), 4)
    result["broker_costs_included"] = False
    result["meaning"] = "Abstract user-entered simulation deductions in R; not broker fee estimates."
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
    limit: int = Field(default=1000, ge=20, le=5000)

def normalize_data(df, interval="1day"):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    aliases = {"datetime":"timestamp", "date":"timestamp", "time":"timestamp",
               "o":"open", "h":"high", "l":"low", "c":"close", "vol":"volume"}
    df = df.rename(columns={k:v for k,v in aliases.items() if k in df.columns and v not in df.columns})
    required = ["open", "high", "low", "close"]
    if not all(c in df.columns for c in required):
        raise ValueError("CSV/XLSX must contain Open, High, Low and Close columns.")
    if "timestamp" not in df.columns:
        raise ValueError("CSV/XLSX must include a Date/Datetime timestamp column; timestamps are never generated.")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    bad_timestamps = int(df["timestamp"].isna().sum())
    if bad_timestamps:
        raise ValueError(f"{bad_timestamps} rows have missing or invalid Date timestamps.")
    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad_ohlc = int(df[required].isna().any(axis=1).sum())
    if bad_ohlc:
        raise ValueError(f"{bad_ohlc} rows have missing or non-numeric OHLC values.")
    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
        bad_volume = int(df["volume"].isna().sum())
        if bad_volume:
            raise ValueError(f"{bad_volume} rows have missing or non-numeric Volume values.")
        if (df["volume"] < 0).any():
            raise ValueError("Volume cannot be negative.")
    duplicate_count = int(df["timestamp"].duplicated(keep=False).sum())
    if duplicate_count:
        raise ValueError(f"Duplicate timestamps detected in {duplicate_count} rows; upload was rejected.")
    df = df.sort_values("timestamp").reset_index(drop=True)
    expected_interval_seconds = INTERVAL_SECONDS.get(interval)
    if expected_interval_seconds and len(df) > 1:
        median_interval_seconds = float(df.timestamp.diff().dropna().dt.total_seconds().median())
        lower_bound = expected_interval_seconds * 0.75
        upper_bound = expected_interval_seconds * 1.5
        if not lower_bound <= median_interval_seconds <= upper_bound:
            actual_minutes = round(median_interval_seconds / 60, 2)
            expected_minutes = round(expected_interval_seconds / 60, 2)
            raise ValueError(
                f"Selected interval is {interval}, but median timestamp spacing is "
                f"{actual_minutes} minutes (expected about {expected_minutes} minutes). "
                "Check the interval selector and source file."
            )
    invalid = ((df.high < df.low) | (df.high < df.open) | (df.high < df.close) |
               (df.low > df.open) | (df.low > df.close) |
               (df[required] <= 0).any(axis=1))
    if invalid.any():
        raise ValueError(f"{int(invalid.sum())} rows contain impossible OHLC relationships or non-positive prices.")
    if len(df) < 60:
        raise ValueError("At least 60 valid candles are required.")
    return df

def persist_market_data():
    if DATA.empty:
        return
    records = DATA.copy()
    records["timestamp"] = records["timestamp"].astype(str)
    candles_json = records.to_json(orient="records")
    symbol = DATA_INFO.get("symbol", "XAU/USD")
    interval = DATA_INFO.get("interval", "1day")
    saved_at = now_iso()
    with db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS market_datasets(
            symbol TEXT NOT NULL, interval TEXT NOT NULL, info_json TEXT NOT NULL,
            quality_json TEXT NOT NULL, candles_json TEXT NOT NULL, saved_at TEXT NOT NULL,
            PRIMARY KEY(symbol, interval))""")
        c.execute("""INSERT OR REPLACE INTO market_dataset
            (id,symbol,info_json,quality_json,candles_json,saved_at)
            VALUES(1,?,?,?,?,?)""",
            (symbol, json.dumps(DATA_INFO), json.dumps(DATA_QUALITY), candles_json, saved_at))
        c.execute("""INSERT OR REPLACE INTO market_datasets
            (symbol,interval,info_json,quality_json,candles_json,saved_at)
            VALUES(?,?,?,?,?,?)""",
            (symbol, interval, json.dumps(DATA_INFO), json.dumps(DATA_QUALITY), candles_json, saved_at))

def save_timeframe_dataset(symbol, interval, frame, info, quality):
    records = frame.copy()
    records["timestamp"] = records["timestamp"].astype(str)
    with db() as c:
        c.execute("""INSERT OR REPLACE INTO market_datasets
            (symbol,interval,info_json,quality_json,candles_json,saved_at)
            VALUES(?,?,?,?,?,?)""",
            (symbol, interval, json.dumps(info), json.dumps(quality),
             records.to_json(orient="records"), now_iso()))

def ensure_market_data():
    global DATA, DATA_INFO, DATA_QUALITY
    if not DATA.empty:
        return True
    with db() as c:
        row = c.execute("SELECT * FROM market_dataset WHERE id=1").fetchone()
    if not row:
        return False
    try:
        frame = pd.DataFrame(json.loads(row["candles_json"]))
        DATA_INFO = json.loads(row["info_json"])
        DATA = normalize_data(frame, DATA_INFO.get("interval", "1day"))
        DATA_QUALITY = json.loads(row["quality_json"])
        return not DATA.empty
    except Exception:
        DATA = pd.DataFrame()
        DATA_INFO, DATA_QUALITY = {}, {}
        return False

def inspect_data(df, interval="1day"):
    deltas = df.timestamp.diff().dropna()
    expected_seconds = INTERVAL_SECONDS.get(interval)
    gap_count = None
    gap_examples = []
    median_minutes = None
    if len(deltas):
        median_minutes = round(float(deltas.dt.total_seconds().median()) / 60, 2)
        if expected_seconds:
            seconds = deltas.dt.total_seconds()
            gap_positions = [pos for pos, value in enumerate(seconds.tolist(), start=1)
                             if value > expected_seconds * 1.5]
            gap_count = len(gap_positions)
            gap_examples = [{"from": str(df.timestamp.iloc[pos-1]),
                             "to": str(df.timestamp.iloc[pos]),
                             "gap_hours": round(float(seconds.iloc[pos-1]) / 3600, 2)}
                            for pos in gap_positions[:10]]
    return {"rows": len(df), "missing_values": int(df[["open","high","low","close"]].isna().sum().sum()),
            "duplicate_timestamps": int(df.timestamp.duplicated().sum()), "interval": interval,
            "median_interval_minutes": median_minutes,
            "large_interval_gaps": gap_count,
            "gap_examples": gap_examples,
            "status": "BASIC_CHECK_PASSED" if len(df) >= 60 else "INSUFFICIENT_DATA",
            "caveat": "Gap counts are indicative only; weekend closures, holidays, provider omissions and session breaks cannot be distinguished without the provider's trading calendar."}

def enrich(df):
    x = df.copy()
    x["ma20"] = x.close.rolling(20).mean()
    x["ma50"] = x.close.rolling(50).mean()
    x["ema20"] = x.close.ewm(span=20, adjust=False).mean()
    x["ema50"] = x.close.ewm(span=50, adjust=False).mean()
    x["ema200"] = x.close.ewm(span=200, adjust=False).mean()
    delta = x.close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    x["rsi"] = 100 - 100/(1+rs)
    x.loc[(loss == 0) & (gain > 0), "rsi"] = 100
    x.loc[(loss == 0) & (gain == 0), "rsi"] = 50
    e12 = x.close.ewm(span=12, adjust=False).mean()
    e26 = x.close.ewm(span=26, adjust=False).mean()
    x["macd"] = e12-e26
    x["macd_signal"] = x.macd.ewm(span=9, adjust=False).mean()
    tr = pd.concat([x.high-x.low, (x.high-x.close.shift()).abs(), (x.low-x.close.shift()).abs()], axis=1).max(axis=1)
    x["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    return x

def detect_events(df):
    x = enrich(df)
    events = []
    for i in range(50, len(x)-12):
        r, p = x.iloc[i], x.iloc[i-1]
        found = []
        if pd.notna(r.ma20) and pd.notna(r.ma50) and pd.notna(p.ma20) and pd.notna(p.ma50):
            if r.ma20 > r.ma50 and p.ma20 <= p.ma50: found.append(("MA20/MA50 Bullish","LONG"))
            if r.ma20 < r.ma50 and p.ma20 >= p.ma50: found.append(("MA20/MA50 Bearish","SHORT"))
        if pd.notna(r.rsi) and pd.notna(p.rsi):
            if r.rsi >= 30 and p.rsi < 30: found.append(("RSI Oversold Recovery","LONG"))
            if r.rsi <= 70 and p.rsi > 70: found.append(("RSI Overbought Rejection","SHORT"))
        body = abs(r.close-r.open)
        lower = min(r.open,r.close)-r.low
        upper = r.high-max(r.open,r.close)
        if lower > body*2 and upper < body*.8: found.append(("Hammer","LONG"))
        if upper > body*2 and lower < body*.8: found.append(("Shooting Star","SHORT"))
        if r.close > r.open and p.close < p.open and r.close >= p.open and r.open <= p.close:
            found.append(("Bullish Engulfing","LONG"))
        if r.close < r.open and p.close > p.open and r.open >= p.close and r.close <= p.open:
            found.append(("Bearish Engulfing","SHORT"))
        for pattern, side in found:
            events.append({"index":i,"pattern":pattern,"side":side})
    return events

def simulate_event(df, event, total_cost_r):
    # Signal is known only after candle i closes; hypothetical entry is next candle open.
    i = event["index"]
    if i + 1 >= len(df):
        raise ValueError("No next candle is available for a realistic entry.")
    signal_row = df.iloc[i]
    entry_row = df.iloc[i + 1]
    atr = signal_row.atr if "atr" in signal_row and pd.notna(signal_row.atr) and signal_row.atr > 0 else signal_row.close*.005
    risk, entry, side = float(atr), float(entry_row.open), event["side"]
    stop = entry-risk if side=="LONG" else entry+risk
    target = entry+4*risk if side=="LONG" else entry-4*risk
    end = min(i+10, len(df)-1)
    exit_price, reason, exit_index = float(df.iloc[end].close), "TIMEOUT", end
    # Evaluate the entry candle too. If both levels occur in one OHLC candle,
    # retain the conservative stop-first assumption because intrabar order is unknown.
    for j in range(i+1,end+1):
        candle = df.iloc[j]
        stop_hit = candle.low <= stop if side=="LONG" else candle.high >= stop
        target_hit = candle.high >= target if side=="LONG" else candle.low <= target
        if stop_hit:
            exit_price, reason, exit_index = stop, "STOP_FIRST" if target_hit else "STOP", j
            break
        if target_hit:
            exit_price, reason, exit_index = target, "TARGET", j
            break
        exit_price = float(candle.close)
    gross = (exit_price-entry)*(1 if side=="LONG" else -1)/risk
    return {**event,"entry_index":i+1,"exit_index":exit_index,"entry":entry,"stop":stop,"target":target,
            "exit_price":exit_price,"result":reason,"gross_r":gross,
            "cost_r":float(total_cost_r),"net_r":gross-float(total_cost_r)}

def max_drawdown_r(rows):
    # Drawdown must follow event chronology, not strategy grouping or DB order.
    ordered = sorted(rows, key=lambda r: (r.get("index", r.get("event_time", 0)), r.get("strategy", "")))
    curve, peak, worst = 0.0, 0.0, 0.0
    for r in ordered:
        curve += float(r["net_r"])
        peak = max(peak, curve)
        worst = min(worst, curve-peak)
    return round(abs(worst), 3)

def stats(rows):
    wins = sum(r["result"]=="TARGET" for r in rows)
    losses = sum(r["result"] in ("STOP","STOP_FIRST") for r in rows)
    timeouts = sum(r["result"]=="TIMEOUT" for r in rows)
    resolved = wins+losses
    net = sum(float(r["net_r"]) for r in rows)
    gross = sum(float(r["gross_r"]) for r in rows)
    resolved_net = sum(float(r["net_r"]) for r in rows if r["result"] != "TIMEOUT")
    resolved_average = resolved_net/resolved if resolved else None
    p = wins/resolved if resolved else 0
    if resolved:
        z=1.96; den=1+z*z/resolved
        center=(p+z*z/(2*resolved))/den
        half=z*math.sqrt(p*(1-p)/resolved+z*z/(4*resolved*resolved))/den
        ci=[round(max(0,center-half)*100,2),round(min(1,center+half)*100,2)]
    else: ci=[0,0]
    return {"events":len(rows),"trades":resolved,"resolved_trades":resolved,"wins":wins,"losses":losses,
            "timeouts":timeouts,"win_rate_pct":round(p*100,2) if resolved else None,
            "accuracy_pct":round(p*100,2) if resolved else None,
            "average_r":round(net/len(rows),3) if rows else 0,
            "net_total_r":round(net,3),"gross_total_r":round(gross,3),
            "max_drawdown_r":max_drawdown_r(rows),"accuracy_95_ci_pct":ci,
            "timeout_net_r":round(sum(r["net_r"] for r in rows if r["result"]=="TIMEOUT"),3),
            "resolved_net_r":round(resolved_net,3),
            "resolved_average_r":round(resolved_average,3) if resolved_average is not None else None,
            "win_rate_denominator":"wins + losses; timeouts excluded",
            "net_r_scope":"resolved and timeout outcomes combined",
            "qualification_performance_scope":"combined average R plus resolved-only checks"}

CANDIDATES = [
 ("MA crossover","MA20/MA50 Bullish","LONG","MA20 crosses above MA50"),
 ("MA crossover short","MA20/MA50 Bearish","SHORT","MA20 crosses below MA50"),
 ("RSI oversold recovery","RSI Oversold Recovery","LONG","RSI crosses back above 30 after being below 30"),
 ("RSI overbought rejection","RSI Overbought Rejection","SHORT","RSI crosses back below 70 after being above 70"),
 ("Hammer reversal","Hammer","LONG","Hammer candle shape"),
 ("Shooting-star reversal","Shooting Star","SHORT","Shooting-star candle shape"),
 ("Bullish engulfing","Bullish Engulfing","LONG","Bullish engulfing candle"),
 ("Bearish engulfing","Bearish Engulfing","SHORT","Bearish engulfing candle"),
 ("Trend-filtered hammer","Hammer","LONG","Hammer with close above MA50"),
 ("Trend-filtered shooting star","Shooting Star","SHORT","Shooting star with close below MA50"),
]
PAPER_STRATEGIES = {x[0]:(x[1],x[2]) for x in CANDIDATES}

def qualifies(oos, positive_folds):
    checks = {
        "minimum_100_resolved_oos": oos["resolved_trades"] >= MIN_OOS_RESOLVED,
        "positive_combined_average_r": oos["average_r"] > 0,
        "positive_resolved_net_r": oos["resolved_net_r"] > 0,
        "positive_resolved_average_r": (oos["resolved_average_r"] is not None and oos["resolved_average_r"] > 0),
        "drawdown_at_most_20R": oos["max_drawdown_r"] <= MAX_DRAWDOWN_R,
        "walk_forward_consistency": positive_folds >= MIN_POSITIVE_WF_FOLDS,
    }
    return all(checks.values()), checks

def split_walk_forward(rows, edges):
    """Assign each eligible OOS event to exactly one fold by signal index.

    A trade remains attributed to the fold containing its signal even when
    its 10-candle outcome resolves after that fold's calendar boundary.
    """
    folds = []
    for k in range(len(edges)-1):
        lo, hi = edges[k], edges[k+1]
        folds.append([r for r in rows if lo <= r["index"] < hi])
    return folds


def run_analysis():
    global REPORT
    if not ensure_market_data(): raise HTTPException(400,"Load historical market data first.")
    x = enrich(DATA)
    events = detect_events(DATA)
    costs = get_costs()
    tested = [simulate_event(x,e,costs["total_cost_r"]) for e in events]
    n=len(DATA); split=int(n*.7)
    candidates=[]
    edges=[split,split+(n-split)//3,split+2*(n-split)//3,n]
    for label,pattern,side,rule in CANDIDATES:
        base=[t for t in tested if t["pattern"]==pattern and t["side"]==side]
        if label=="Trend-filtered hammer":
            base=[t for t in base if pd.notna(x.iloc[t["index"]].ma50) and x.iloc[t["index"]].close>x.iloc[t["index"]].ma50]
        if label=="Trend-filtered shooting star":
            base=[t for t in base if pd.notna(x.iloc[t["index"]].ma50) and x.iloc[t["index"]].close<x.iloc[t["index"]].ma50]
        oos=[t for t in base if t["index"]>=split and t["index"]+10<n]
        ins=[t for t in base if t["index"]+10<split]
        folds=[]
        for k,fr in enumerate(split_walk_forward(oos, edges)):
            lo,hi=edges[k],edges[k+1]
            fs=stats(fr)
            folds.append({"fold":k+1,"start":str(DATA.timestamp.iloc[lo]),"end":str(DATA.timestamp.iloc[hi-1]),**fs})
        positive_folds=sum(1 for f in folds if f["resolved_net_r"]>0 and f["resolved_average_r"] is not None and f["resolved_average_r"]>0 and f["resolved_trades"]>=20)
        os=stats(oos); passed,checks=qualifies(os,positive_folds)
        if os["resolved_trades"]<MIN_OOS_RESOLVED: status="INSUFFICIENT_SAMPLE"
        elif passed: status="RESEARCH_PASS"
        else: status="NOT_QUALIFIED"
        candidates.append({"name":label,"rule":rule,"overall":stats(base),"in_sample":stats(ins),
            "out_of_sample":os,"walk_forward_folds":folds,"positive_walk_forward_folds":positive_folds,
            "qualification_checks":checks,"qualified":passed,"status":status,
            "ranking_group":"QUALIFIED" if passed else "EXPLORATORY"})
    candidates.sort(key=lambda c:(c["qualified"],c["out_of_sample"]["average_r"],
                                  c["out_of_sample"]["resolved_net_r"],c["out_of_sample"]["resolved_trades"]),reverse=True)
    for rank,item in enumerate(candidates,1): item["rank"]=rank
    oos_all=[t for t in tested if t["index"]>=split and t["index"]+10<n]
    ins_all=[t for t in tested if t["index"]+10<split]
    pass_count=sum(c["qualified"] for c in candidates)
    REPORT={"version":APP_VERSION,"generated_at":now_iso(),
      "qualification_rules":{"minimum_oos_resolved_trades":MIN_OOS_RESOLVED,"minimum_oos_average_r_exclusive":0.0,"combined_average_r_includes_timeouts_and_costs":True,
        "positive_resolved_net_r_required":True,"positive_resolved_average_r_required":True,
        "maximum_oos_drawdown_r":MAX_DRAWDOWN_R,"minimum_positive_walk_forward_folds":MIN_POSITIVE_WF_FOLDS,
        "minimum_resolved_trades_per_positive_fold":20},
      "data":{"rows":n,"start":str(DATA.timestamp.min()),"end":str(DATA.timestamp.max()),"symbol":DATA_INFO.get("symbol","XAU/USD")},
      "overall":stats(tested),"in_sample":stats(ins_all),"out_of_sample":stats(oos_all),
      "top_10_candidates":candidates,"research_pass_count":pass_count,
      "research_status":"RESEARCH_PASS_AVAILABLE" if pass_count else "NO_STRATEGY_MEETS_RESEARCH_THRESHOLD",
      "ranking_method":"A pass requires >=100 resolved OOS outcomes, positive combined OOS average R after timeout mark-to-market and costs, positive resolved-only OOS Net R and average R, <=20R drawdown, and at least 2 of 3 positive walk-forward folds with >=20 resolved outcomes each. Candidates are ranked by combined OOS average R, with the remaining rules used as qualification checks and tie-breakers.",
      "limitations":["Historical data only; not a forecast or financial advice.","No live orders or broker connection.",
        "Entry is modeled at the next candle open after the signal candle closes.",
        "OHLC cannot reveal intrabar sequence; stop is assumed first if both stop and target touch.",
        "Walk-forward folds partition eligible OOS events by signal date; a trade outcome may resolve after its fold boundary. Fold totals reconcile to aggregate OOS, and folds are not independent of aggregate OOS.",
        "Timeouts are excluded from win-rate denominator and are shown separately; combined Net R includes timeout mark-to-market outcomes.",
        "Qualification requires positive combined average R after timeout estimates and costs, plus positive resolved-only Net R and resolved-only average R; timeout outcomes cannot offset resolved losses for the resolved-only checks.",
        "Costs are abstract R deductions, not broker fee estimates.","Overlapping signals are not independent observations.",
        "Win rate is descriptive only and is not a qualification threshold or a guarantee of future results.","No strategy is qualified when sample or validation requirements are unmet."]}
    return REPORT

@app.get("/",response_class=HTMLResponse)
def home():
    path=os.path.join(STATIC_DIR,"index.html")
    if not os.path.exists(path): return HTMLResponse("<h1>AI HUNTER LAB</h1><p>static/index.html missing</p>",status_code=500)
    with open(path,encoding="utf-8") as f: return HTMLResponse(f.read())

@app.get("/api/status")
def status():
    ensure_market_data()
    return {"status":"connected","backend_version":APP_VERSION,"mode":"EDUCATIONAL SIMULATION ONLY",
            "data_loaded":not DATA.empty,"data_rows":len(DATA),"symbol":DATA_INFO.get("symbol","XAU/USD"),
            "data_info":DATA_INFO,"cost_model":get_costs(),"qualification_rules":{"min_oos_trades":MIN_OOS_RESOLVED,
            "min_average_r_exclusive":0.0,"combined_average_r_includes_timeouts_and_costs":True,"max_drawdown_r":MAX_DRAWDOWN_R}}

@app.get("/api/settings/costs")
def costs_get(): return get_costs()

@app.post("/api/settings/costs")
def costs_set(settings:CostSettings):
    with db() as c:
        for k,v in settings.model_dump().items():
            c.execute("INSERT OR REPLACE INTO app_settings(key,value) VALUES(?,?)",(k,str(v)))
    return {"saved":True,**get_costs(),"note":"Rerun research after changing simulation costs."}

LIVE_QUOTE_CACHE = {"quote": None, "cached_at": None}
LIVE_QUOTE_CACHE_TTL_SECONDS = 30
LIVE_QUOTE_COOLDOWN_UNTIL = 0.0

@app.get("/api/market/live")
async def live_market_quote(symbol: str = "XAU/USD"):
    """Cached, read-only quote endpoint with provider rate-limit protection."""
    global LIVE_QUOTE_COOLDOWN_UNTIL
    symbol = str(symbol).strip().upper()
    if symbol not in {"XAU/USD"}:
        raise HTTPException(400, "Live observation currently supports XAU/USD only.")
    if not API_KEY:
        raise HTTPException(400, "Market data provider key is not configured on the server.")

    now = datetime.now(timezone.utc).timestamp()
    cached = LIVE_QUOTE_CACHE.get("quote")
    cached_at = LIVE_QUOTE_CACHE.get("cached_at")
    if cached and cached_at and now - cached_at < LIVE_QUOTE_CACHE_TTL_SECONDS:
        return {**cached, "cache_status": "CACHED", "cached_at": datetime.fromtimestamp(cached_at, timezone.utc).isoformat()}

    if now < LIVE_QUOTE_COOLDOWN_UNTIL:
        retry_after = max(1, int(LIVE_QUOTE_COOLDOWN_UNTIL - now))
        raise HTTPException(
            429,
            "Provider rate limit reached. Please wait before requesting another quote.",
            headers={"Retry-After": str(retry_after)},
        )

    try:
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.get(
                "https://api.twelvedata.com/quote",
                params={"symbol": symbol, "apikey": API_KEY, "format": "JSON"},
            )
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After", "60")
                try:
                    retry_seconds = max(60, min(900, int(retry_after)))
                except (TypeError, ValueError):
                    retry_seconds = 60
                LIVE_QUOTE_COOLDOWN_UNTIL = now + retry_seconds
                raise HTTPException(
                    429,
                    "Provider rate limit reached. Please wait before requesting another quote.",
                    headers={"Retry-After": str(retry_seconds)},
                )
            response.raise_for_status()
            body = response.json()
        if body.get("status") == "error" or "close" not in body:
            message = str(body.get("message", "Provider returned no quote."))
            if "429" in message or "rate limit" in message.lower():
                LIVE_QUOTE_COOLDOWN_UNTIL = now + 60
                raise HTTPException(429, "Provider rate limit reached. Please wait before requesting another quote.", headers={"Retry-After": "60"})
            raise HTTPException(502, "Provider did not return a valid quote. Please try again later.")
        quote = {
            "symbol": symbol,
            "price": float(body["close"]),
            "open": float(body["open"]) if body.get("open") not in (None, "") else None,
            "high": float(body["high"]) if body.get("high") not in (None, "") else None,
            "low": float(body["low"]) if body.get("low") not in (None, "") else None,
            "previous_close": float(body["previous_close"]) if body.get("previous_close") not in (None, "") else None,
            "change": float(body["change"]) if body.get("change") not in (None, "") else None,
            "percent_change": float(body["percent_change"]) if body.get("percent_change") not in (None, "") else None,
            "timestamp": body.get("datetime"),
            "market_open": body.get("is_market_open"),
            "provider": "Twelve Data",
            "mode": "READ_ONLY_LIVE_MARKET_OBSERVATION",
            "disclaimer": "Informational market data only; no signals, orders, or trading execution.",
            "cache_status": "FRESH",
        }
        LIVE_QUOTE_CACHE["quote"] = quote
        LIVE_QUOTE_CACHE["cached_at"] = now
        LIVE_QUOTE_COOLDOWN_UNTIL = 0.0
        return {**quote, "cached_at": datetime.fromtimestamp(now, timezone.utc).isoformat()}
    except HTTPException:
        raise
    except httpx.HTTPStatusError as exc:
        raise HTTPException(502, "Market data provider request failed. Please try again later.") from exc
    except Exception as exc:
        raise HTTPException(502, "Live quote unavailable. Please try again later.") from exc

@app.post("/api/market/load")
async def market_load(payload:dict):
    global DATA,DATA_INFO,DATA_QUALITY,REPORT
    symbol=str(payload.get("symbol","XAU/USD")).upper()
    interval=str(payload.get("interval","1day"))
    if interval not in SUPPORTED_INTERVALS:
        raise HTTPException(400, "Unsupported interval. Choose a supported Twelve Data timeframe.")
    period=str(payload.get("period","2y"))
    default_sizes={"1y":365,"2y":730,"5y":1825}
    outputsize=int(payload.get("outputsize") or (int(period) if period.isdigit() else default_sizes.get(period,730)))
    outputsize=max(60,min(outputsize,5000))
    if not API_KEY: raise HTTPException(400,"TWELVE_DATA_API_KEY is not configured on the server.")
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r=await client.get("https://api.twelvedata.com/time_series",params={"symbol":symbol,"interval":interval,
                "outputsize":outputsize,"apikey":API_KEY,"format":"JSON","timezone":"UTC"})
            r.raise_for_status(); body=r.json()
        if "values" not in body: raise ValueError(body.get("message","Provider returned no values."))
        DATA=normalize_data(pd.DataFrame(body["values"]), interval)
        DATA_INFO={"symbol":symbol,"interval":interval,"provider":"Twelve Data","loaded_at":now_iso(),"start":DATA.timestamp.iloc[0].isoformat(),"end":DATA.timestamp.iloc[-1].isoformat(),"timezone":"UTC"}
        DATA_QUALITY=inspect_data(DATA,interval); REPORT={}
        persist_market_data()
        return {"loaded":True,"rows":len(DATA),"data_info":DATA_INFO,"data_quality":DATA_QUALITY}
    except Exception as e: raise HTTPException(502,f"Market data load failed: {e}")

@app.post("/api/market/load-all")
async def market_load_all(payload:dict):
    """Fetch and persist a bounded historical sample for every supported provider interval."""
    symbol=str(payload.get("symbol","XAU/USD")).strip().upper()
    outputsize=max(60,min(int(payload.get("outputsize",5000)),5000))
    if not API_KEY:
        raise HTTPException(400,"TWELVE_DATA_API_KEY is not configured on the server.")
    results=[]
    async with httpx.AsyncClient(timeout=45) as client:
        for interval in SUPPORTED_INTERVALS:
            try:
                response=await client.get("https://api.twelvedata.com/time_series",params={
                    "symbol":symbol,"interval":interval,"outputsize":outputsize,
                    "apikey":API_KEY,"format":"JSON","timezone":"UTC"})
                response.raise_for_status()
                body=response.json()
                if "values" not in body:
                    raise ValueError(body.get("message","Provider returned no values."))
                frame=normalize_data(pd.DataFrame(body["values"]),interval)
                info={"symbol":symbol,"interval":interval,"provider":"Twelve Data",
                      "loaded_at":now_iso(),"timezone":"UTC",
                      "start":frame.timestamp.iloc[0].isoformat(),"end":frame.timestamp.iloc[-1].isoformat()}
                quality=inspect_data(frame,interval)
                save_timeframe_dataset(symbol,interval,frame,info,quality)
                results.append({"interval":interval,"status":"LOADED","rows":len(frame),
                    "start":frame.timestamp.iloc[0].isoformat(),"end":frame.timestamp.iloc[-1].isoformat()})
            except Exception as exc:
                results.append({"interval":interval,"status":"UNAVAILABLE","error":str(exc)[:240]})
    return {"symbol":symbol,"provider":"Twelve Data","requested_intervals":len(SUPPORTED_INTERVALS),
            "loaded_intervals":sum(1 for item in results if item["status"]=="LOADED"),
            "results":results,"note":"Coverage depends on the instrument and provider plan. Intraday history is often shorter than daily, weekly or monthly history. No missing candles are generated."}

@app.get("/api/market/timeframes")
def market_timeframes(symbol:str="XAU/USD"):
    with db() as c:
        rows=c.execute("SELECT interval,info_json,quality_json,saved_at FROM market_datasets WHERE symbol=? ORDER BY interval",
                       (symbol.strip().upper(),)).fetchall()
    items=[]
    for row in rows:
        info=json.loads(row["info_json"])
        quality=json.loads(row["quality_json"])
        items.append({"interval":row["interval"],"rows":quality.get("rows"),
            "start":info.get("start"),"end":info.get("end"),"saved_at":row["saved_at"]})
    return {"symbol":symbol.strip().upper(),"datasets":items}

@app.post("/api/market/activate")
async def market_activate(payload:dict):
    global DATA,DATA_INFO,DATA_QUALITY,REPORT
    symbol=str(payload.get("symbol","XAU/USD")).strip().upper()
    interval=str(payload.get("interval",""))
    if interval not in SUPPORTED_INTERVALS:
        raise HTTPException(400,"Unsupported interval.")
    with db() as c:
        row=c.execute("SELECT * FROM market_datasets WHERE symbol=? AND interval=?",
                      (symbol,interval)).fetchone()
    if not row:
        raise HTTPException(404,"This timeframe has not been downloaded yet.")
    DATA=pd.DataFrame(json.loads(row["candles_json"]))
    DATA["timestamp"]=pd.to_datetime(DATA["timestamp"],utc=True)
    DATA=normalize_data(DATA,interval)
    DATA_INFO=json.loads(row["info_json"])
    DATA_QUALITY=json.loads(row["quality_json"])
    REPORT={}
    persist_market_data()
    return {"loaded":True,"rows":len(DATA),"data_info":DATA_INFO,"data_quality":DATA_QUALITY}

@app.post("/api/upload")
async def upload(file:UploadFile=File(...), interval:str=Form("4h"), symbol:str=Form("XAU/USD")):
    global DATA,DATA_INFO,DATA_QUALITY,REPORT
    if interval not in SUPPORTED_INTERVALS:
        raise HTTPException(400, "Unsupported upload interval. Choose one of the listed timeframes.")
    raw=await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Upload exceeds the 50 MB application limit.")
    try:
        filename=(file.filename or "").lower()
        if filename.endswith((".xlsx",".xls")):
            frame=pd.read_excel(io.BytesIO(raw))
        elif filename.endswith(".csv"):
            frame=pd.read_csv(io.BytesIO(raw))
        else:
            raise ValueError("Only CSV and XLSX files are supported.")
        normalized=normalize_data(frame, interval)
        DATA=normalized
        DATA_INFO={"symbol":symbol.strip() or "XAU/USD","interval":interval,"provider":"User upload","filename":file.filename,"timezone":"UTC"}
        DATA_QUALITY=inspect_data(DATA,interval); REPORT={}
        persist_market_data()
        return {"loaded":True,"rows":len(DATA),"data_quality":DATA_QUALITY,"data_info":DATA_INFO}
    except HTTPException:
        raise
    except Exception as e: raise HTTPException(400,str(e))

@app.get("/api/data-quality")
def data_quality(): return {"loaded":False,"status":"NO_DATA"} if DATA.empty else {"loaded":True,**DATA_QUALITY}

@app.get("/api/market/search")
def market_search(q:str="gold"):
    return {"query":q,"results":[{"symbol":"XAU/USD","instrument_name":"Gold / US Dollar","exchange":"FOREX"}]}

@app.get("/api/technical")
def technical():
    if DATA.empty: raise HTTPException(400,"Load historical data first.")
    x=enrich(DATA); r=x.iloc[-1]
    def val(v): return round(float(v),5) if pd.notna(v) else None
    close=val(r.close); ema20=val(r.ema20); ema50=val(r.ema50)
    trend="BULLISH" if close and ema20 and ema50 and close>ema20>ema50 else "BEARISH" if close and ema20 and ema50 and close<ema20<ema50 else "MIXED"
    return {"as_of":str(r.timestamp),"symbol":DATA_INFO.get("symbol","XAU/USD"),"close":close,"trend_state":trend,
      "ema20":ema20,"ema50":ema50,"ema200":val(r.ema200),"rsi14":val(r.rsi),"macd":val(r.macd),
      "macd_signal":val(r.macd_signal),"atr14":val(r.atr),"note":"Descriptive historical indicators only; not a trade instruction."}

@app.get("/api/news")
async def news():
    global NEWS_CACHE
    q='(gold OR XAUUSD OR "Federal Reserve" OR Fed OR inflation OR CPI OR PCE OR NFP OR dollar)'
    try:
        async with httpx.AsyncClient(timeout=18,headers={"User-Agent":"AI-HUNTER-LAB/9.0"}) as client:
            r=await client.get("https://api.gdeltproject.org/api/v2/doc/doc",params={"query":q,"mode":"ArtList","format":"json","maxrecords":20,"timespan":"7d","sort":"HybridRel"})
            r.raise_for_status(); body=r.json()
        articles=body.get("articles",[]) if isinstance(body,dict) else []
        headlines=[{"title":str(a.get("title","")).strip(),"url":a.get("url"),"source":a.get("domain","Unknown"),"published":a.get("seendate")} for a in articles[:20] if a.get("title")]
        NEWS_CACHE={"status":"ok" if headlines else "No recent headlines","provider":"GDELT","timespan":"7d","fetched_at":now_iso(),"count":len(headlines),"headlines":headlines}
        return NEWS_CACHE
    except Exception as e:
        return {**NEWS_CACHE,"status":"STALE CACHE" if NEWS_CACHE.get("headlines") else "News unavailable","provider_error":str(e)[:200]}

@app.get("/api/fundamental")
async def fundamental():
    return {"market":"Gold / XAUUSD","news":await news(),"macro_watchlist":[
      {"factor":"US Dollar","note":"Relationship with gold varies over time."},
      {"factor":"Treasury and real yields","note":"Can influence the opportunity cost of holding gold."},
      {"factor":"Federal Reserve","note":"Policy expectations can affect rates and currency markets."},
      {"factor":"Inflation and employment","note":"Data surprises can affect volatility and rate expectations."}],
      "disclaimer":"Context checklist only; not a directional market call."}

@app.post("/api/scan")
def scan(): return {"status":"completed","report":run_analysis(),"data_quality":DATA_QUALITY}

@app.get("/api/research")
def research(): return REPORT if REPORT else run_analysis()

@app.get("/api/ranker")
def ranker():
    r=REPORT if REPORT else run_analysis()
    return {"ranking_method":r["ranking_method"],"research_status":r["research_status"],
            "research_pass_count":r["research_pass_count"],"top_10":r["top_10_candidates"],
            "qualification_rules":r["qualification_rules"]}

@app.get("/api/signals")
def signals(): return {"enabled":False,"mode":"SIMULATION ONLY","message":"Live trade signals and order execution are disabled."}

@app.get("/api/report")
def report(): return REPORT if REPORT else run_analysis()

@app.get("/api/report.csv")
def report_csv():
    r=REPORT if REPORT else run_analysis()
    rows=[]
    for c in r["top_10_candidates"]:
        rows.append({"rank":c["rank"],"strategy":c["name"],"status":c["status"],**c["out_of_sample"]})
    out=io.StringIO()
    if rows:
        w=csv.DictWriter(out,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return StreamingResponse(iter([out.getvalue()]),media_type="text/csv",
      headers={"Content-Disposition":"attachment; filename=ai_hunter_research_v9.csv"})

@app.get("/api/report.pdf")
def report_pdf():
    r=REPORT if REPORT else run_analysis()
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        b=io.BytesIO(); p=canvas.Canvas(b,pagesize=A4); y=800
        p.setFont("Helvetica-Bold",15); p.drawString(40,y,"AI HUNTER LAB v9.0 - RESEARCH REPORT"); y-=30
        p.setFont("Helvetica",9)
        lines=[f"Generated: {r['generated_at']}",f"Rows: {r['data']['rows']}",
          f"OOS resolved events: {r['out_of_sample']['resolved_trades']}",
          f"Qualified strategies: {r['research_pass_count']}",
          "Qualification: >=100 resolved OOS; combined average R > 0 (timeouts + costs);",
          "positive resolved-only Net R and average R; <=20R drawdown;",
          "at least 2 of 3 positive walk-forward folds.",
          "No strategy pass is a forecast or assurance of future performance."]
        for line in lines: p.drawString(40,y,line); y-=17
        p.save(); b.seek(0)
        return StreamingResponse(b,media_type="application/pdf",headers={"Content-Disposition":"attachment; filename=ai_hunter_research_v9.pdf"})
    except Exception as e: raise HTTPException(500,f"PDF export unavailable: {e}")

@app.get("/api/paper-trades")
def paper_list():
    with db() as c: rows=c.execute("SELECT * FROM paper_trades ORDER BY id DESC").fetchall()
    return {"trades":[dict(x) for x in rows],"mode":"VIRTUAL ONLY"}

@app.post("/api/paper-trades")
def paper_create(t:PaperTrade):
    side=t.side.upper()
    if side not in ("BUY","SELL","LONG","SHORT"): raise HTTPException(400,"Side must be BUY/SELL or LONG/SHORT.")
    with db() as c:
        cur=c.execute("INSERT INTO paper_trades(symbol,side,entry,stop,target,quantity,notes,created_at) VALUES(?,?,?,?,?,?,?,?)",
          (t.symbol,side,t.entry,t.stop,t.target,t.quantity,t.notes,now_iso()))
        trade_id=cur.lastrowid
    return {"created":True,"id":trade_id,"mode":"VIRTUAL ONLY"}

@app.post("/api/paper-trades/{trade_id}/close")
def paper_close(trade_id:int,payload:CloseTrade):
    with db() as c:
        row=c.execute("SELECT * FROM paper_trades WHERE id=?",(trade_id,)).fetchone()
        if not row: raise HTTPException(404,"Practice record not found.")
        if row["status"]!="OPEN": raise HTTPException(400,"Record already closed.")
        direction=1 if row["side"] in ("BUY","LONG") else -1
        pnl=(payload.exit_price-row["entry"])*direction*row["quantity"]
        c.execute("UPDATE paper_trades SET status='CLOSED',closed_at=?,exit_price=?,pnl=? WHERE id=?",(now_iso(),payload.exit_price,pnl,trade_id))
    return {"closed":True,"hypothetical_pnl":round(pnl,4),"mode":"VIRTUAL ONLY"}

@app.delete("/api/paper-trades/{trade_id}")
def paper_delete(trade_id:int):
    with db() as c: cur=c.execute("DELETE FROM paper_trades WHERE id=?",(trade_id,))
    if not cur.rowcount: raise HTTPException(404,"Record not found.")
    return {"deleted":True}

@app.get("/api/paper-trades.csv")
def paper_csv():
    with db() as c: rows=[dict(x) for x in c.execute("SELECT * FROM paper_trades ORDER BY id DESC").fetchall()]
    out=io.StringIO()
    if rows:
        w=csv.DictWriter(out,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return StreamingResponse(iter([out.getvalue()]),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=practice_journal.csv"})

def signal_group_counts(records):
    """Count unique candle/direction groups and groups containing multiple patterns."""
    patterns_by_candle_direction = {}
    pattern_events = set()
    for record in records:
        group = (record["index"], record["side"])
        pattern = record["pattern"]
        patterns_by_candle_direction.setdefault(group, set()).add(pattern)
        pattern_events.add((record["index"], pattern, record["side"]))
    return {
        "unique_candle_direction_groups": len(patterns_by_candle_direction),
        "unique_pattern_events": len(pattern_events),
        "duplicate_strategy_records": len(records) - len(pattern_events),
        "same_candle_multi_pattern_groups": sum(
            1 for patterns in patterns_by_candle_direction.values() if len(patterns) > 1
        ),
    }



def unique_signal_group_records(records):
    """Return one representative per candle+direction group.

    Strategy rows in a group should describe the same simulated trade. If
    their outcome fingerprints disagree, exclude that group from the
    deduplicated summary rather than choosing a potentially misleading row.
    """
    groups = {}
    conflicts = set()
    for record in records:
        key = (int(record["index"]), str(record["side"]))
        fingerprint = (
            record["result"],
            round(float(record["entry"]), 10),
            round(float(record["stop"]), 10),
            round(float(record["target"]), 10),
            round(float(record["exit_price"]), 10),
            round(float(record["net_r"]), 10),
        )
        if key not in groups:
            groups[key] = (record, fingerprint)
        elif groups[key][1] != fingerprint:
            conflicts.add(key)
    unique = [groups[key][0] for key in sorted(groups) if key not in conflicts]
    return unique, len(conflicts)


def paper_sample_assessment(result):
    """A descriptive sample-size screen, never a profitability qualification."""
    resolved = int(result.get("resolved_trades", result.get("trades", 0)) or 0)
    minimum = MIN_OOS_RESOLVED
    return {
        "resolved": resolved,
        "minimum_for_screening": minimum,
        "status": "SCREEN_SIZE_MET" if resolved >= minimum else "BELOW_SCREEN_SIZE",
        "note": "100 resolved outcomes is a screening threshold only; it does not establish reliability or future performance.",
    }

def research_quality_diagnostics(result):
    """Explain historical sample and outcome limitations without grading a strategy as tradable."""
    resolved = int(result.get("resolved_trades", result.get("trades", 0)) or 0)
    events = int(result.get("events", 0) or 0)
    timeouts = int(result.get("timeouts", 0) or 0)
    resolved_net = result.get("resolved_net_r")
    average = result.get("resolved_average_r")
    drawdown = result.get("max_drawdown_r")
    ci = result.get("accuracy_95_ci_pct") or [None, None]
    timeout_share = round(timeouts / events * 100, 2) if events else None
    findings = []
    if resolved < MIN_OOS_RESOLVED:
        findings.append(f"Small resolved sample: {resolved}/{MIN_OOS_RESOLVED}; results are highly uncertain.")
    else:
        findings.append(f"Resolved sample screen met ({resolved}); this count alone does not establish reliability.")
    if resolved_net is not None and float(resolved_net) < 0:
        findings.append("Resolved-only Net R is negative in this historical sample.")
    elif resolved_net is not None and float(resolved_net) == 0:
        findings.append("Resolved-only Net R is zero; no positive resolved outcome is demonstrated.")
    if average is not None and float(average) < 0:
        findings.append("Average R per resolved outcome is negative.")
    if timeout_share is not None and timeout_share >= 50:
        findings.append(f"Timeout-heavy sample: {timeout_share}% of recorded events timed out; keep timeout estimates separate.")
    if drawdown is not None and float(drawdown) > MAX_DRAWDOWN_R:
        findings.append(f"Observed drawdown ({float(drawdown):.2f}R) exceeds the {MAX_DRAWDOWN_R:g}R research screening reference.")
    if ci and ci[0] is not None and ci[1] is not None:
        findings.append(f"Approximate 95% win-rate interval: {ci[0]}%–{ci[1]}%; wide intervals indicate uncertainty.")
    return {
        "status": "INSUFFICIENT_SAMPLE" if resolved < MIN_OOS_RESOLVED else "REVIEW_REQUIRED",
        "resolved_sample": resolved,
        "minimum_for_screening": MIN_OOS_RESOLVED,
        "timeout_share_pct": timeout_share,
        "win_rate_95_ci_pct": ci,
        "findings": findings,
        "note": "Descriptive historical diagnostics only; not a recommendation, prediction, or proof of future performance.",
    }


def discovery_consistency_diagnostics(in_sample, out_of_sample):
    """Compare resolved-only direction across chronological splits; never ranks candidates."""
    ins_n = int(in_sample.get("resolved_trades", 0) or 0)
    oos_n = int(out_of_sample.get("resolved_trades", 0) or 0)
    ins_r = float(in_sample.get("resolved_net_r", 0) or 0)
    oos_r = float(out_of_sample.get("resolved_net_r", 0) or 0)
    if oos_n < MIN_OOS_RESOLVED:
        status = "INSUFFICIENT_HOLDOUT_SAMPLE"
        explanation = "Holdout resolved sample is below the screening count; consistency cannot be assessed confidently."
    elif (ins_r > 0 and oos_r < 0) or (ins_r < 0 and oos_r > 0):
        status = "DIRECTION_MISMATCH"
        explanation = "Resolved-only result changes sign between training and holdout; this is a stability warning."
    elif ins_r <= 0 and oos_r <= 0:
        status = "NON_POSITIVE_BOTH_SPLITS"
        explanation = "Resolved-only Net R is non-positive in both chronological splits."
    else:
        status = "EXPLORATORY_ALIGNMENT"
        explanation = "Resolved-only direction aligns across these splits, but this is not independent validation or proof of reliability."
    return {
        "status": status,
        "training_resolved_net_r": round(ins_r, 3),
        "holdout_resolved_net_r": round(oos_r, 3),
        "training_resolved_count": ins_n,
        "holdout_resolved_count": oos_n,
        "explanation": explanation,
    }


def strategy_unique_signal_audit(records, strategy_names):
    """Break each strategy's unique candle+direction signals into exclusive and shared groups.

    A group is shared when another strategy in the current replay selection
    emitted the same candle+direction. Outcomes are summarized separately;
    this is descriptive overlap analysis, not a combined portfolio.
    """
    strategies_by_group = {}
    for record in records:
        key = (int(record["index"]), str(record["side"]))
        strategies_by_group.setdefault(key, set()).add(str(record["strategy"]))

    audit = {}
    for name in strategy_names:
        strategy_rows = [r for r in records if r["strategy"] == name]
        unique_rows, conflicts = unique_signal_group_records(strategy_rows)
        exclusive = []
        shared = []
        for row in unique_rows:
            key = (int(row["index"]), str(row["side"]))
            if len(strategies_by_group.get(key, set())) > 1:
                shared.append(row)
            else:
                exclusive.append(row)
        audit[name] = {
            "unique_signal_count": len(unique_rows),
            "exclusive_signal_count": len(exclusive),
            "shared_signal_count": len(shared),
            "conflicting_groups_excluded": conflicts,
            "exclusive_stats": stats(exclusive),
            "shared_stats": stats(shared),
            "unique_stats": stats(unique_rows),
            "shared_signal_pct": round(len(shared) / len(unique_rows) * 100, 2) if unique_rows else None,
            "scope_note": "Overlap is measured only against the strategies included in this replay selection.",
        }
    return audit



def temporal_overlap_audit(records):
    """Compare unique signal groups whose full 10-candle outcome windows overlap."""
    unique, conflicts = unique_signal_group_records(records)
    ordered = sorted(unique, key=lambda row: int(row["index"]))
    active = []
    overlapping_ids = set()
    overlap_pairs = 0
    for current in ordered:
        start = int(current.get("entry_index", int(current["index"]) + 1))
        end = int(current["index"]) + 10
        active = [(row, row_start, row_end) for row, row_start, row_end in active
                  if row_end >= start]
        for previous, previous_start, previous_end in active:
            if previous_start <= end and start <= previous_end:
                overlapping_ids.add(id(previous))
                overlapping_ids.add(id(current))
                overlap_pairs += 1
        active.append((current, start, end))
    overlapping = [row for row in unique if id(row) in overlapping_ids]
    non_overlapping = [row for row in unique if id(row) not in overlapping_ids]
    return {
        "window_candles": 10,
        "grouping": "one representative per signal candle + direction; conflicting groups excluded",
        "unique_signal_groups": len(unique),
        "overlapping_groups": len(overlapping),
        "non_overlapping_groups": len(non_overlapping),
        "overlap_pair_count": overlap_pairs,
        "conflicting_groups_excluded": conflicts,
        "overlapping_stats": stats(overlapping),
        "non_overlapping_stats": stats(non_overlapping),
        "note": "A group is overlapping when its next-entry-to-10th-outcome-candle window shares at least one candle with another group. Descriptive historical comparison only; groups may still be statistically dependent.",
    }



def paper_research_audit(records, fold_count=3):
    """Add descriptive chronological folds and abstract cost stress scenarios.

    Fold assignment is by signal candle. Outcomes may finish after a fold's
    signal-date range; this is not a refitted or independent walk-forward test.
    Cost values are hypothetical R deductions per event, not broker estimates.
    """
    unique, conflicts = unique_signal_group_records(records)
    ordered = sorted(unique, key=lambda row: (int(row["index"]), str(row["side"])))
    folds = []
    if ordered:
        for fold_no in range(fold_count):
            lo = fold_no * len(ordered) // fold_count
            hi = (fold_no + 1) * len(ordered) // fold_count
            subset = ordered[lo:hi]
            if not subset:
                continue
            fold_stats = stats(subset)
            folds.append({
                "fold": fold_no + 1,
                "first_signal_index": int(subset[0]["index"]),
                "last_signal_index": int(subset[-1]["index"]),
                **fold_stats,
            })

    cost_scenarios = []
    for assumed_cost_r in (0.0, 0.25, 0.5, 1.0):
        adjusted = []
        for row in ordered:
            copy = dict(row)
            copy["net_r"] = float(copy.get("gross_r", copy["net_r"])) - assumed_cost_r
            adjusted.append(copy)
        resolved = [row for row in adjusted if row["result"] != "TIMEOUT"]
        timeouts = [row for row in adjusted if row["result"] == "TIMEOUT"]
        resolved_net = sum(float(row["net_r"]) for row in resolved)
        cost_scenarios.append({
            "assumed_cost_per_event_r": assumed_cost_r,
            "resolved_outcomes": len(resolved),
            "resolved_net_r": round(resolved_net, 3),
            "resolved_average_r": round(resolved_net / len(resolved), 3) if resolved else None,
            "timeout_net_r_estimate": round(sum(float(row["net_r"]) for row in timeouts), 3),
        })

    return {
        "unique_signal_groups": len(ordered),
        "conflicting_groups_excluded": conflicts,
        "chronological_signal_date_folds": folds,
        "fold_method_note": "Unique candle+direction groups are split into chronological blocks by signal index. Outcomes can finish after a block boundary; no model is refitted. This is a descriptive stability audit, not independent walk-forward validation.",
        "cost_sensitivity": cost_scenarios,
        "cost_method_note": "Illustrative deductions of 0R, 0.25R, 0.5R and 1R per event. These are abstract stress assumptions, not broker fee or slippage estimates. Timeout estimates remain separate from resolved performance.",
    }


def paper_allowed(name,event,x):
    pattern,side=PAPER_STRATEGIES[name]
    if event["pattern"]!=pattern or event["side"]!=side: return False
    row=x.iloc[event["index"]]
    if name=="Trend-filtered hammer": return bool(pd.notna(row.ma50) and row.close>row.ma50)
    if name=="Trend-filtered shooting star": return bool(pd.notna(row.ma50) and row.close<row.ma50)
    return True

@app.post("/api/paper-auto/run")
def paper_auto_run(payload:PaperReplayRequest):
    if DATA.empty: raise HTTPException(400,"Load historical data before replay.")
    requested=payload.strategy.strip() or "all"
    if requested!="all" and requested not in PAPER_STRATEGIES: raise HTTPException(400,"Unknown strategy.")
    x=enrich(DATA); events=detect_events(DATA); names=list(PAPER_STRATEGIES) if requested=="all" else [requested]
    selected=[]
    for e in events:
        for name in names:
            if paper_allowed(name,e,x): selected.append((name,e))
    selected=selected[-payload.limit:]
    costs=get_costs(); records=[]
    for name,e in selected:
        s=simulate_event(x,e,costs["total_cost_r"])
        records.append({**s,"strategy":name,"event_time":str(DATA.timestamp.iloc[e["index"]])})
    wins=sum(r["result"]=="TARGET" for r in records); losses=sum(r["result"] in ("STOP","STOP_FIRST") for r in records)
    timeouts=sum(r["result"]=="TIMEOUT" for r in records)
    group_counts=signal_group_counts(records)
    overall_stats=stats(records)
    per_strategy={name:stats([r for r in records if r["strategy"]==name]) for name in names}
    for result in per_strategy.values():
        result["sample_size_assessment"] = paper_sample_assessment(result)
        result["quality_diagnostics"] = research_quality_diagnostics(result)
    strategy_audit = strategy_unique_signal_audit(records, names)
    for name, result in per_strategy.items():
        result["unique_signal_audit"] = strategy_audit[name]
    unique_records, conflicting_groups = unique_signal_group_records(records)
    unique_stats = stats(unique_records)
    temporal_overlap = temporal_overlap_audit(records)
    research_audit = paper_research_audit(records)
    unique_analysis = {
        "grouping": "one record per signal candle + direction",
        "unique_signal_groups": len(unique_records) + conflicting_groups,
        "included_groups": len(unique_records),
        "excluded_conflicting_groups": conflicting_groups,
        "stats": unique_stats,
        "sample_size_assessment": paper_sample_assessment(unique_stats),
        "note": "Deduplicated descriptive view: one representative outcome per candle and direction. Conflicting groups are excluded. This is not a strategy portfolio or proof of independent observations."
    }
    report_data={"mode":"HISTORICAL PAPER REPLAY ONLY","strategy":requested,"symbol":DATA_INFO.get("symbol","XAU/USD"),
      "candles":len(DATA),"events":len(records),"wins":wins,"losses":losses,"timeouts":timeouts,
      "resolved_trades":wins+losses,"win_rate_pct":round(wins/(wins+losses)*100,2) if wins+losses else None,
      "net_r":round(sum(r["net_r"] for r in records),3),
      "resolved_net_r":overall_stats["resolved_net_r"],
      "resolved_average_r":overall_stats["resolved_average_r"],
      "timeout_net_r":overall_stats["timeout_net_r"],
      "unique_signal_groups":group_counts["unique_candle_direction_groups"],
      **group_counts,
      "overlapping_records":len(records)-group_counts["unique_candle_direction_groups"],
      "strategy_results":per_strategy,"strategy_unique_signal_audit":strategy_audit,"unique_signal_analysis":unique_analysis,"temporal_overlap_audit":temporal_overlap,"research_audit":research_audit,"cost_model":costs,
      "note":"Historical simulation only. It does not generate live instructions or place orders."}
    with db() as c:
        cur=c.execute("INSERT INTO paper_auto_runs(symbol,strategy,created_at,candle_count,event_count,wins,losses,timeouts,net_r,report_json) VALUES(?,?,?,?,?,?,?,?,?,?)",
          (report_data["symbol"],requested,now_iso(),len(DATA),len(records),wins,losses,timeouts,report_data["net_r"],json.dumps(report_data)))
        run_id=cur.lastrowid
        for r in records:
            c.execute("INSERT INTO paper_auto_records(run_id,strategy,pattern,side,event_time,entry,stop,target,exit_price,result,gross_r,cost_r,net_r) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
              (run_id,r["strategy"],r["pattern"],r["side"],r["event_time"],r["entry"],r["stop"],r["target"],r["exit_price"],r["result"],r["gross_r"],r["cost_r"],r["net_r"]))
    return {"run_id":run_id,**report_data,"records":records[-100:],"records_saved":len(records)}

@app.get("/api/paper-auto/runs")
def paper_auto_runs():
    with db() as c: rows=c.execute("SELECT id,symbol,strategy,created_at,candle_count,event_count,wins,losses,timeouts,net_r FROM paper_auto_runs ORDER BY id DESC LIMIT 20").fetchall()
    return {"runs":[dict(r) for r in rows],"mode":"HISTORICAL PAPER REPLAY ONLY"}

@app.get("/api/paper-auto/runs/{run_id}")
def paper_auto_detail(run_id:int):
    with db() as c:
        run=c.execute("SELECT * FROM paper_auto_runs WHERE id=?",(run_id,)).fetchone()
        if not run: raise HTTPException(404,"Replay not found.")
        records=c.execute("SELECT * FROM paper_auto_records WHERE run_id=? ORDER BY id",(run_id,)).fetchall()
    data=dict(run)
    try: data["report"]=json.loads(data["report_json"])
    except Exception: data["report"]={}
    return {"run":data,"records":[dict(x) for x in records],"mode":"HISTORICAL PAPER REPLAY ONLY"}

if os.path.isdir(STATIC_DIR):
    app.mount("/static",StaticFiles(directory=STATIC_DIR),name="static")


@app.get("/api/discovery")
def strategy_discovery():
    """Evaluate a pre-declared candidate grid on historical data only."""
    if not ensure_market_data():
        raise HTTPException(400, "Load historical market data first.")
    if len(DATA) < 100:
        raise HTTPException(400, "At least 100 candles are required for discovery.")
    frame = enrich(DATA)
    split = int(len(DATA) * 0.7)
    costs = get_costs()["total_cost_r"]
    results = []
    for candidate, events in discover(DATA):
        tested = [simulate_event(frame, event, costs) for event in events
                  if event["index"] + 10 < len(DATA)]
        ins = [row for row in tested if row["index"] + 10 < split]
        oos = [row for row in tested if row["index"] >= split]
        oos_stats = stats(oos)
        results.append({
            "name": candidate.name, "family": candidate.family,
            "parameters": candidate.parameters,
            "in_sample": stats(ins), "out_of_sample": oos_stats,
            "quality_diagnostics": research_quality_diagnostics(oos_stats),
            "consistency_diagnostics": discovery_consistency_diagnostics(stats(ins), oos_stats),
            "status": "INSUFFICIENT_SAMPLE" if oos_stats["resolved_trades"] < MIN_OOS_RESOLVED else "EXPLORATORY_ONLY",
        })
    results.sort(key=lambda item: (item["out_of_sample"]["resolved_net_r"],
                                   item["out_of_sample"]["resolved_trades"]), reverse=True)
    return {
        "mode": "HISTORICAL RESEARCH ONLY",
        "method": "Fixed pre-declared hypothesis grid; next-candle-open entries; existing conservative OHLC simulator.",
        "data": {"symbol": DATA_INFO.get("symbol", "XAU/USD"), "rows": len(DATA),
                 "training_rows": split, "holdout_rows": len(DATA)-split},
        "candidate_count": len(results), "candidates": results,
        "limitations": [
            "Candidate grid is pre-declared and does not learn or optimize parameters.",
            "Per-candidate diagnostics separate resolved outcomes, timeout share, confidence interval and sample limitations.",
            "Discovery candidates and Paper Lab strategies are different hypothesis sets; their raw totals are not directly comparable. Discovery uses a 70/30 chronological split while Paper Lab replays its selected scope over the loaded history.",
            "Holdout results are exploratory, not independent proof; evaluating many candidates creates multiple-testing risk.",
            "Nested walk-forward validation and overlap analysis remain necessary.",
            "Historical paper simulation only; no live instructions, orders, or profit guarantee.",
        ],
    }
