"""
AI HUNTER LAB v6.4.0
Educational market-research workspace.
Historical research and paper simulation only.
No broker execution or live trading signals.
"""

import asyncio
import csv
import io
import json
import math
import os
import sqlite3
import time
from datetime import datetime, timezone
from typing import Any, Optional

import httpx
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

APP_VERSION = "6.4.0"
app = FastAPI(title="AI HUNTER LAB", version=APP_VERSION)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
DB_PATH = os.getenv("PAPER_DB_PATH", os.path.join(BASE_DIR, "paper_trades.db"))
TWELVE_DATA_API_KEY = os.getenv("TWELVE_DATA_API_KEY", "").strip()
TWELVE_DATA_URL = "https://api.twelvedata.com"

# Qualification is an evidence label, not a prediction or recommendation.
MIN_TRADES = 20
MIN_ACCURACY = 30.0
MIN_OOS_TRADES = 20
MIN_OOS_ACCURACY = 30.0
MIN_AVERAGE_R = 0.0
RR = 4.0
HORIZON = 10
OOS_FRACTION = 0.30
WALK_FORWARD_FOLDS = 3

# Configure round-trip costs as a fraction of one initial risk unit (R).
# Example: 0.05 means 0.05R is deducted from each completed historical event.
# Zero is the default because exact broker spread/commission data is not available.
try:
    TRANSACTION_COST_R = float(os.getenv("TRANSACTION_COST_R", "0"))
except ValueError:
    TRANSACTION_COST_R = 0.0
if not math.isfinite(TRANSACTION_COST_R) or TRANSACTION_COST_R < 0:
    TRANSACTION_COST_R = 0.0

DATA: Optional[pd.DataFrame] = None
REPORT: dict[str, Any] = {}
DATA_INFO: dict[str, Any] = {}
DATA_QUALITY: dict[str, Any] = {}

NEWS_CACHE: Optional[dict[str, Any]] = None
NEWS_CACHE_TIME = 0.0
NEWS_RETRY_AFTER = 0.0
NEWS_LOCK = asyncio.Lock()
NEWS_TTL = 600
NEWS_STALE_TTL = 86400
NEWS_COOLDOWN = 60


class MarketLoadRequest(BaseModel):
    symbol: str = "XAU/USD"
    interval: str = "1day"
    outputsize: int = Field(default=500, ge=50, le=5000)


class PaperTradeRequest(BaseModel):
    symbol: str = "XAUUSD"
    side: str = "LONG"
    entry_price: float = Field(gt=0)
    quantity: float = Field(default=1, gt=0)
    notes: str = ""


class CloseTradeRequest(BaseModel):
    exit_price: float = Field(gt=0)
    notes: str = ""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _db() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=20)
    conn.row_factory = sqlite3.Row
    return conn


def _init_db() -> None:
    with _db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL,
                quantity REAL NOT NULL DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'OPEN',
                pnl REAL,
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                closed_at TEXT
            )
        """)
        conn.commit()


_init_db()


def _json_safe(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _normalize_ohlc(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        raise ValueError("No market data received.")
    df = frame.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    aliases = {
        "datetime": "date", "timestamp": "date", "time": "date",
        "adj_close": "close", "vol": "volume"
    }
    df = df.rename(columns={
        k: v for k, v in aliases.items() if k in df.columns and v not in df.columns
    })
    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing OHLC columns: " + ", ".join(missing))
    if "date" not in df.columns:
        df["date"] = df.index if isinstance(df.index, pd.DatetimeIndex) else range(len(df))
    for col in required + (["volume"] if "volume" in df.columns else []):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df = df.dropna(subset=["date"] + required).copy()
    df = df[
        (df["high"] >= df["low"])
        & (df["high"] >= df[["open", "close"]].max(axis=1))
        & (df["low"] <= df[["open", "close"]].min(axis=1))
    ]
    df = df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    if len(df) < 60:
        raise ValueError("At least 60 valid OHLC candles are required for this research.")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    return df


def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    out["MA_20"] = close.rolling(20).mean()
    out["MA_50"] = close.rolling(50).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, float("nan"))
    out["RSI"] = 100 - (100 / (1 + rs))
    prev_close = close.shift(1)
    tr = pd.concat([
        out["high"] - out["low"],
        (out["high"] - prev_close).abs(),
        (out["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    out["ATR_14"] = tr.rolling(14).mean()
    return out


def _inspect_raw_data(df: pd.DataFrame) -> dict[str, Any]:
    dates = df["date"].dropna()
    gaps = 0
    if len(dates) > 2:
        diffs = dates.sort_values().diff().dropna()
        median = diffs.median()
        if pd.notna(median) and median.total_seconds() > 0:
            gaps = int((diffs > median * 2.5).sum())
    return {
        "rows": int(len(df)),
        "missing_values": {str(k): int(v) for k, v in df.isna().sum().items()},
        "duplicate_timestamps": int(df["date"].duplicated().sum()),
        "gap_count_estimate": gaps,
        "start": _json_safe(df["date"].min()),
        "end": _json_safe(df["date"].max()),
        "status": "GOOD" if len(df) >= 100 else "LIMITED",
    }


def _detect_events(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Detect historical conditions only; this does not generate live signals."""
    d = _add_indicators(df).reset_index(drop=True)
    events: list[dict[str, Any]] = []
    for i in range(2, len(d) - HORIZON - 1):
        row, prev = d.iloc[i], d.iloc[i - 1]
        o, h, lo, c = [float(row[x]) for x in ("open", "high", "low", "close")]
        body = abs(c - o)
        upper = h - max(o, c)
        lower = min(o, c) - lo
        patterns: list[tuple[str, str]] = []

        if c > o and float(prev["close"]) < float(prev["open"]) and c >= float(prev["open"]) and o <= float(prev["close"]):
            patterns.append(("Bullish Engulfing", "LONG"))
        if c < o and float(prev["close"]) > float(prev["open"]) and c <= float(prev["open"]) and o >= float(prev["close"]):
            patterns.append(("Bearish Engulfing", "SHORT"))
        if lower > body * 2 and upper < max(body, 1e-9) and c >= o:
            patterns.append(("Hammer", "LONG"))
        if upper > body * 2 and lower < max(body, 1e-9) and c <= o:
            patterns.append(("Shooting Star", "SHORT"))

        ma20, ma50 = row["MA_20"], row["MA_50"]
        if pd.notna(ma20) and pd.notna(ma50):
            if ma20 > ma50 and c > ma20:
                patterns.append(("MA20/MA50 Bullish", "LONG"))
            elif ma20 < ma50 and c < ma20:
                patterns.append(("MA20/MA50 Bearish", "SHORT"))

        rsi = row["RSI"]
        if pd.notna(rsi) and rsi < 30:
            patterns.append(("RSI Oversold", "LONG"))
        elif pd.notna(rsi) and rsi > 70:
            patterns.append(("RSI Overbought", "SHORT"))

        for name, side in patterns:
            events.append({
                "index": i, "date": _json_safe(row["date"]),
                "pattern": name, "side": side, "entry": c
            })
    return events


def _test_event(df: pd.DataFrame, event: dict[str, Any]) -> Optional[dict[str, Any]]:
    i = int(event["index"])
    if i + HORIZON >= len(df):
        return None
    entry = float(event["entry"])
    atr = df.iloc[i].get("ATR_14")
    if pd.isna(atr) or float(atr) <= 0:
        return None

    risk = float(atr)
    side = event["side"]
    stop = entry - risk if side == "LONG" else entry + risk
    target = entry + risk * RR if side == "LONG" else entry - risk * RR
    outcome = "TIME"
    exit_price = float(df.iloc[i + HORIZON]["close"])

    for j in range(i + 1, i + HORIZON + 1):
        candle = df.iloc[j]
        if side == "LONG":
            hit_stop = float(candle["low"]) <= stop
            hit_target = float(candle["high"]) >= target
        else:
            hit_stop = float(candle["high"]) >= stop
            hit_target = float(candle["low"]) <= target

        # OHLC cannot reveal intrabar ordering; conservatively assume stop first.
        if hit_stop:
            outcome, exit_price = "LOSS", stop
            break
        if hit_target:
            outcome, exit_price = "WIN", target
            break

    if outcome == "TIME":
        gross_r = ((exit_price - entry) / risk) if side == "LONG" else ((entry - exit_price) / risk)
        outcome = "WIN" if gross_r > 0 else "LOSS" if gross_r < 0 else "FLAT"
    else:
        gross_r = RR if outcome == "WIN" else -1.0

    net_r = gross_r - TRANSACTION_COST_R
    return {
        **event, "exit": exit_price, "outcome": outcome,
        "gross_pnl_r": float(gross_r), "pnl_r": float(net_r),
        "cost_r": float(TRANSACTION_COST_R)
    }


def _wilson(successes: int, n: int) -> list[Optional[float]]:
    if n <= 0:
        return [None, None]
    z = 1.96
    p = successes / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    margin = z * math.sqrt((p * (1 - p) / n) + z * z / (4 * n * n)) / den
    return [
        round(max(0, center - margin) * 100, 2),
        round(min(1, center + margin) * 100, 2)
    ]


def _stats(trades: list[dict[str, Any]], min_trades: int = MIN_TRADES,
           min_accuracy: float = MIN_ACCURACY) -> dict[str, Any]:
    n = len(trades)
    wins = sum(1 for t in trades if t["outcome"] == "WIN")
    losses = sum(1 for t in trades if t["outcome"] == "LOSS")
    flats = sum(1 for t in trades if t["outcome"] == "FLAT")
    accuracy = wins / n * 100 if n else 0.0
    net_values = [float(t["pnl_r"]) for t in trades]
    gross_values = [float(t.get("gross_pnl_r", t["pnl_r"])) for t in trades]
    win_values = [float(t["pnl_r"]) for t in trades if t["outcome"] == "WIN"]
    loss_values = [float(t["pnl_r"]) for t in trades if t["outcome"] == "LOSS"]
    avg_r = sum(net_values) / n if n else 0.0
    qualified = (
        n >= min_trades
        and accuracy >= min_accuracy
        and avg_r > MIN_AVERAGE_R
        and wins + losses > 0
    )
    return {
        "trades": n,
        "wins": wins,
        "losses": losses,
        "flats": flats,
        "accuracy": round(accuracy, 2),
        "average_r": round(avg_r, 3),
        "gross_average_r": round(sum(gross_values) / n, 3) if n else 0.0,
        "average_win_r": round(sum(win_values) / len(win_values), 3) if win_values else 0.0,
        "average_loss_r": round(sum(loss_values) / len(loss_values), 3) if loss_values else 0.0,
        "total_r": round(sum(net_values), 3),
        "gross_total_r": round(sum(gross_values), 3),
        "total_cost_r": round(TRANSACTION_COST_R * n, 3),
        "confidence_interval_95": _wilson(wins, n),
        "qualified": bool(qualified),
        "qualification_checks": {
            "minimum_trades_met": n >= min_trades,
            "minimum_accuracy_met": accuracy >= min_accuracy,
            "positive_average_r": avg_r > MIN_AVERAGE_R,
            "minimum_trades_required": min_trades,
            "minimum_accuracy_required": min_accuracy,
            "minimum_average_r_required": MIN_AVERAGE_R
        }
    }


def _rank_patterns(patterns: list[dict[str, Any]], side: str) -> list[dict[str, Any]]:
    selected = []
    for item in patterns:
        expected_side = "LONG" if side == "BUY" else "SHORT"
        if item.get("side") != expected_side:
            continue
        oos = item["out_of_sample"]
        if oos["trades"] >= MIN_OOS_TRADES:
            selected.append(item)
    return sorted(
        selected,
        key=lambda x: (
            x["out_of_sample"]["qualified"],
            x["out_of_sample"]["average_r"],
            x["out_of_sample"]["trades"]
        ),
        reverse=True
    )[:5]


def run_research(frame: pd.DataFrame) -> dict[str, Any]:
    d = _add_indicators(_normalize_ohlc(frame))
    events = _detect_events(d)
    tested = [x for x in (_test_event(d, e) for e in events) if x is not None]

    split = max(1, int(len(d) * (1 - OOS_FRACTION)))

    # Prevent in-sample events from using candles that belong to the OOS period.
    in_sample = [
        t for t in tested
        if int(t["index"]) + HORIZON < split
    ]
    oos = [
        t for t in tested
        if int(t["index"]) >= split
    ]
    boundary_excluded = [
        t for t in tested
        if int(t["index"]) < split <= int(t["index"]) + HORIZON
    ]

    by_pattern = []
    for name in sorted({t["pattern"] for t in tested}):
        all_t = [t for t in tested if t["pattern"] == name]
        ins = [t for t in in_sample if t["pattern"] == name]
        outs = [t for t in oos if t["pattern"] == name]
        sides = sorted({t["side"] for t in all_t})
        by_pattern.append({
            "pattern": name,
            "side": sides[0] if len(sides) == 1 else "MIXED",
            "overall": _stats(all_t),
            "in_sample": _stats(ins),
            "out_of_sample": _stats(outs, MIN_OOS_TRADES, MIN_OOS_ACCURACY)
        })

    by_pattern.sort(
        key=lambda x: (
            x["out_of_sample"]["qualified"],
            x["out_of_sample"]["average_r"],
            x["out_of_sample"]["trades"]
        ),
        reverse=True
    )

    # OOS folds are non-overlapping; discard events whose evaluation horizon
    # would cross the end of their fold.
    folds = []
    oos_length = max(0, len(d) - split)
    for k in range(WALK_FORWARD_FOLDS):
        lo = split + int(oos_length * k / WALK_FORWARD_FOLDS)
        hi = split + int(oos_length * (k + 1) / WALK_FORWARD_FOLDS)
        fold = [
            t for t in oos
            if lo <= int(t["index"]) and int(t["index"]) + HORIZON < hi
        ]
        folds.append({
            "fold": k + 1,
            "start_index": lo,
            "end_index_exclusive": hi,
            **_stats(fold, MIN_OOS_TRADES, MIN_OOS_ACCURACY)
        })

    overall_stats = _stats(tested)
    in_stats = _stats(in_sample)
    oos_stats = _stats(oos, MIN_OOS_TRADES, MIN_OOS_ACCURACY)
    qualified_count = sum(1 for p in by_pattern if p["out_of_sample"]["qualified"])

    return {
        "status": "completed",
        "version": APP_VERSION,
        "mode": "HISTORICAL RESEARCH / PAPER SIMULATION ONLY",
        "data_points": int(len(d)),
        "start_date": _json_safe(d["date"].min()),
        "end_date": _json_safe(d["date"].max()),
        "total_events": len(events),
        "tested_events": len(tested),
        "boundary_excluded_events": len(boundary_excluded),
        "overall": overall_stats,
        "in_sample": in_stats,
        "out_of_sample": oos_stats,
        "walk_forward": folds,
        "patterns": by_pattern,
        "top10": by_pattern[:10],
        "buy_top5": _rank_patterns(by_pattern, "BUY"),
        "sell_top5": _rank_patterns(by_pattern, "SELL"),
        "evidence_review": {
            "pattern_rows": len(by_pattern),
            "oos_qualified_pattern_count": qualified_count,
            "oos_minimum_trades_required": MIN_OOS_TRADES,
            "oos_minimum_accuracy_required": MIN_OOS_ACCURACY,
            "qualification_basis": "OOS sample size + OOS accuracy threshold + positive net average R",
            "boundary_events_excluded_from_split": len(boundary_excluded)
        },
        "cost_model": {
            "transaction_cost_r_per_event": TRANSACTION_COST_R,
            "cost_unit": "R (fraction of initial ATR risk)",
            "status": "CONFIGURED" if TRANSACTION_COST_R > 0 else "NOT_CONFIGURED",
            "note": "This abstract R-cost is not a broker-specific spread or commission estimate."
        },
        "limitations": [
            "Historical simulation only; not a forecast or recommendation",
            "Transaction cost is an optional abstract R deduction; exact broker spread, commission and slippage are not available",
            "OHLC candles cannot reveal the order of intrabar price movement; stop-first is assumed when both levels are touched",
            "Overlapping pattern events may occur on the same candle",
            "Small out-of-sample pattern samples have wide uncertainty",
            "A qualified label is an evidence-screening result, not proof of profitability"
        ],
        "parameters": {
            "risk_reward": f"1:{RR:g}",
            "horizon_candles": HORIZON,
            "oos_fraction": OOS_FRACTION,
            "walk_forward_folds": WALK_FORWARD_FOLDS,
            "minimum_overall_trades": MIN_TRADES,
            "minimum_overall_accuracy": MIN_ACCURACY,
            "minimum_oos_trades": MIN_OOS_TRADES,
            "minimum_oos_accuracy": MIN_OOS_ACCURACY,
            "minimum_average_r": MIN_AVERAGE_R
        }
    }


# ---------------- v6.4 Evidence Quality Upgrade ----------------
def _rank_patterns(patterns: list[dict[str, Any]], side: str) -> list[dict[str, Any]]:
    """Return only OOS-qualified patterns; empty lists are valid outcomes."""
    expected_side = "LONG" if str(side).upper() == "BUY" else "SHORT"
    eligible = []
    for item in patterns:
        if item.get("side") != expected_side:
            continue
        oos = item.get("out_of_sample") or {}
        if (
            int(oos.get("trades", 0)) >= MIN_OOS_TRADES
            and bool(oos.get("qualified"))
            and float(oos.get("average_r", 0) or 0) > MIN_AVERAGE_R
        ):
            eligible.append(item)
    return sorted(
        eligible,
        key=lambda x: (
            float(x.get("out_of_sample", {}).get("average_r", 0) or 0),
            int(x.get("out_of_sample", {}).get("trades", 0)),
            float(x.get("out_of_sample", {}).get("accuracy", 0) or 0),
        ),
        reverse=True,
    )[:5]


_run_research_v63 = run_research

def run_research(frame: pd.DataFrame) -> dict[str, Any]:
    result = _run_research_v63(frame)
    patterns = result.get("patterns", [])
    for item in patterns:
        oos = item.get("out_of_sample") or {}
        n = int(oos.get("trades", 0))
        if n < MIN_OOS_TRADES:
            item["evidence_status"] = "INSUFFICIENT_OOS_SAMPLE"
            item["evidence_reason"] = f"OOS sample {n}; minimum required {MIN_OOS_TRADES}."
        elif bool(oos.get("qualified")):
            item["evidence_status"] = "OOS_SCREEN_PASSED"
            item["evidence_reason"] = "Configured OOS screening thresholds met; not proof of future performance."
        else:
            item["evidence_status"] = "OOS_SCREEN_NOT_PASSED"
            checks = oos.get("qualification_checks") or {}
            failed = [k for k, v in checks.items() if k.endswith("_met") and not v]
            item["evidence_reason"] = "Failed checks: " + (", ".join(failed) if failed else "net average R / qualification criteria")

    folds = result.get("walk_forward", [])
    fold_qualified = sum(bool(f.get("qualified")) for f in folds)
    fold_positive = sum(float(f.get("average_r", 0) or 0) > 0 for f in folds if int(f.get("trades", 0)) > 0)
    fold_negative = sum(float(f.get("average_r", 0) or 0) < 0 for f in folds if int(f.get("trades", 0)) > 0)
    usable_folds = sum(int(f.get("trades", 0)) > 0 for f in folds)
    if usable_folds == 0:
        wf_status = "INSUFFICIENT_FOLD_DATA"
    elif fold_qualified >= 2 and fold_negative == 0:
        wf_status = "MORE_CONSISTENT"
    elif fold_negative >= 2:
        wf_status = "UNSTABLE"
    else:
        wf_status = "MIXED"

    qualified_patterns = [p for p in patterns if p.get("evidence_status") == "OOS_SCREEN_PASSED"]
    costs_configured = TRANSACTION_COST_R > 0
    quality = DATA_QUALITY or _inspect_raw_data(_normalize_ohlc(frame))
    result["buy_top5"] = _rank_patterns(patterns, "BUY")
    result["sell_top5"] = _rank_patterns(patterns, "SELL")
    result["evidence_review"] = {
        **(result.get("evidence_review") or {}),
        "pattern_rows": len(patterns),
        "oos_qualified_pattern_count": len(qualified_patterns),
        "oos_minimum_trades_required": MIN_OOS_TRADES,
        "oos_minimum_accuracy_required": MIN_OOS_ACCURACY,
        "qualification_basis": "OOS sample size + OOS accuracy threshold + positive net average R",
        "overall_status": "OOS_SCREEN_PASSED" if qualified_patterns else "INSUFFICIENT_EVIDENCE",
        "note": "Screening status only. It does not establish profitability or predict future results.",
    }
    result["walk_forward_review"] = {
        "status": wf_status,
        "folds_total": len(folds),
        "folds_with_trades": usable_folds,
        "qualified_folds": fold_qualified,
        "positive_average_r_folds": fold_positive,
        "negative_average_r_folds": fold_negative,
        "note": "Fold-to-fold variation is a stability warning; small fold samples are uncertain.",
    }
    result["cost_model"] = {
        **(result.get("cost_model") or {}),
        "transaction_cost_r_per_event": TRANSACTION_COST_R,
        "status": "CONFIGURED_ABSTRACT_R_COST" if costs_configured else "NOT_CONFIGURED",
        "broker_costs_included": False,
        "note": "Abstract R deduction only. Broker-specific spread, commission, financing and slippage are not modeled.",
    }
    result["data_quality_review"] = {
        **quality,
        "gap_interpretation": "Gap estimate compares timestamps with the median observed interval. For daily market data, weekends and market holidays can contribute; verify expected trading sessions before treating gaps as missing candles.",
        "status_meaning": "GOOD here means basic row-count screening only; it does not certify complete market coverage.",
    }
    result["research_status"] = (
        "OOS_SCREEN_PASSED" if qualified_patterns else "INSUFFICIENT_EVIDENCE"
    )
    result["version"] = APP_VERSION
    result["limitations"] = list(result.get("limitations") or []) + [
        "Research status is a configurable historical screening label, not a live signal or profitability claim.",
        "Walk-forward folds can disagree; review each fold rather than relying on a single aggregate.",
        "A gap estimate based on median timestamp spacing may count expected weekends or market closures.",
        "No broker-specific spread, commission, financing or slippage model is included."
    ]
    return result

# ---------------- end v6.4 upgrade ----------------


async def _fetch_news() -> dict[str, Any]:
    global NEWS_CACHE, NEWS_CACHE_TIME, NEWS_RETRY_AFTER
    now = time.time()
    if NEWS_CACHE and now - NEWS_CACHE_TIME < NEWS_TTL:
        return {**NEWS_CACHE, "cache": "HIT"}
    if now < NEWS_RETRY_AFTER:
        if NEWS_CACHE and now - NEWS_CACHE_TIME < NEWS_STALE_TTL:
            return {**NEWS_CACHE, "cache": "STALE"}
        return {
            "status": "News temporarily unavailable",
            "provider": "GDELT public news database", "count": 0,
            "headlines": [], "cache": "EMPTY",
            "provider_error": "Provider cooldown active; try again later."
        }

    async with NEWS_LOCK:
        now = time.time()
        if NEWS_CACHE and now - NEWS_CACHE_TIME < NEWS_TTL:
            return {**NEWS_CACHE, "cache": "HIT"}
        query = 'gold OR XAUUSD OR "Federal Reserve" OR inflation'
        params = {
            "query": query, "mode": "ArtList", "format": "json",
            "maxrecords": 20, "timespan": "7d", "sort": "HybridRel"
        }
        try:
            async with httpx.AsyncClient(
                timeout=12, headers={"User-Agent": "AI-HUNTER-LAB/6.4"}
            ) as client:
                response = await client.get(
                    "https://api.gdeltproject.org/api/v2/doc/doc", params=params
                )
            if response.status_code == 429:
                NEWS_RETRY_AFTER = time.time() + NEWS_COOLDOWN
                if NEWS_CACHE and time.time() - NEWS_CACHE_TIME < NEWS_STALE_TTL:
                    return {**NEWS_CACHE, "cache": "STALE", "provider_error": "Provider rate limit (429)."}
                return {
                    "status": "News temporarily unavailable",
                    "provider": "GDELT public news database", "query": query,
                    "timespan": "Last 7 days", "fetched_at": _now_iso(),
                    "count": 0, "headlines": [], "cache": "EMPTY",
                    "provider_error": "429 Too Many Requests"
                }

            response.raise_for_status()
            try:
                payload = response.json()
            except ValueError:
                raise ValueError("News provider returned invalid JSON.")
            articles = payload.get("articles", []) if isinstance(payload, dict) else []
            positive_words = {
                "rise", "rises", "rising", "gain", "gains", "surge",
                "surges", "bullion", "record"
            }
            negative_words = {
                "fall", "falls", "falling", "drop", "drops", "decline",
                "declines", "slump", "crisis", "war", "sanction", "sanctions"
            }
            headlines = []
            for item in articles[:20]:
                title = str(item.get("title") or "").strip()
                if not title:
                    continue
                lower = title.lower()
                pos = any(w in lower for w in positive_words)
                neg = any(w in lower for w in negative_words)
                tone = (
                    "Positive keywords" if pos and not neg
                    else "Negative keywords" if neg and not pos
                    else "Mixed / neutral"
                )
                headlines.append({
                    "title": title, "url": item.get("url"),
                    "source": item.get("domain") or item.get("source") or "Unknown",
                    "published": item.get("seendate"), "tone": tone
                })
            result = {
                "status": "ok" if headlines else "No recent headlines found",
                "provider": "GDELT public news database", "query": query,
                "timespan": "Last 7 days", "fetched_at": _now_iso(),
                "count": len(headlines), "headlines": headlines, "cache": "MISS"
            }
            NEWS_CACHE, NEWS_CACHE_TIME = result, time.time()
            NEWS_RETRY_AFTER = 0
            return result
        except Exception as exc:
            NEWS_RETRY_AFTER = time.time() + NEWS_COOLDOWN
            if NEWS_CACHE and time.time() - NEWS_CACHE_TIME < NEWS_STALE_TTL:
                return {**NEWS_CACHE, "cache": "STALE", "provider_error": str(exc)[:300]}
            return {
                "status": "News temporarily unavailable",
                "provider": "GDELT public news database", "query": query,
                "timespan": "Last 7 days", "fetched_at": _now_iso(),
                "count": 0, "headlines": [], "cache": "EMPTY",
                "provider_error": str(exc)[:300]
            }


@app.get("/", response_class=HTMLResponse)
async def home():
    index = os.path.join(STATIC_DIR, "index.html")
    if os.path.isfile(index):
        with open(index, "r", encoding="utf-8") as f:
            return f.read()
    return "<h2>AI HUNTER LAB</h2><p>Static frontend not found. SIMULATION ONLY.</p>"


@app.get("/api/status")
async def api_status():
    return {
        "status": "online", "app": "AI HUNTER LAB", "version": APP_VERSION,
        "mode": "SIMULATION ONLY", "data_loaded": DATA is not None,
        "data_points": int(len(DATA)) if DATA is not None else 0,
        "timestamp": _now_iso(),
        "research_available": bool(REPORT),
        "research_status": REPORT.get("research_status", "NOT_RUN") if REPORT else "NOT_RUN",
        "data_quality_status": DATA_QUALITY.get("status", "NO_DATA") if DATA_QUALITY else "NO_DATA"
    }


@app.get("/api/market/search")
async def market_search(symbol: str = "XAU"):
    if not TWELVE_DATA_API_KEY:
        return {
            "status": "unavailable", "results": [],
            "error": "TWELVE_DATA_API_KEY is not configured."
        }
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get(
                f"{TWELVE_DATA_URL}/symbol_search",
                params={"symbol": symbol, "apikey": TWELVE_DATA_API_KEY}
            )
        r.raise_for_status()
        data = r.json()
        if data.get("status") == "error":
            return {
                "status": "error", "results": [],
                "error": data.get("message", "Provider error")
            }
        return {"status": "ok", "results": data.get("data", [])}
    except Exception as exc:
        return {"status": "error", "results": [], "error": str(exc)[:300]}


@app.post("/api/market/load")
async def market_load(req: MarketLoadRequest):
    global DATA, DATA_INFO, DATA_QUALITY, REPORT
    if not TWELVE_DATA_API_KEY:
        raise HTTPException(503, "TWELVE_DATA_API_KEY is not configured.")
    params = {
        "symbol": req.symbol, "interval": req.interval,
        "outputsize": req.outputsize, "apikey": TWELVE_DATA_API_KEY,
        "format": "JSON", "timezone": "UTC"
    }
    try:
        async with httpx.AsyncClient(timeout=25) as client:
            r = await client.get(f"{TWELVE_DATA_URL}/time_series", params=params)
        r.raise_for_status()
        payload = r.json()
        if payload.get("status") == "error" or "values" not in payload:
            raise HTTPException(
                502, payload.get("message", "Market data provider returned no values.")
            )
        DATA = _normalize_ohlc(pd.DataFrame(payload["values"]))
        DATA_INFO = {
            "symbol": req.symbol, "interval": req.interval,
            "source": "Twelve Data", "loaded_at": _now_iso(),
            "data_points": int(len(DATA))
        }
        DATA_QUALITY = _inspect_raw_data(DATA)
        REPORT = {}
        return {
            "status": "ok", "message": "Market data loaded.",
            "data_info": DATA_INFO, "data_quality": DATA_QUALITY
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"Market data load failed: {str(exc)[:300]}")


@app.get("/api/news")
async def news_feed():
    return await _fetch_news()


@app.get("/api/data-quality")
async def data_quality():
    if DATA is None:
        return {"status": "no_data", "message": "Load or upload OHLC data first."}
    return DATA_QUALITY


@app.post("/api/upload")
async def upload_data(file: UploadFile = File(...)):
    global DATA, DATA_INFO, DATA_QUALITY, REPORT
    filename = (file.filename or "").lower()
    if not filename.endswith((".csv", ".xlsx", ".xls")):
        raise HTTPException(400, "Upload a CSV or Excel OHLC file.")
    content = await file.read()
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(413, "File is larger than 20 MB.")
    try:
        raw = (
            pd.read_csv(io.BytesIO(content))
            if filename.endswith(".csv")
            else pd.read_excel(io.BytesIO(content))
        )
        DATA = _normalize_ohlc(raw)
        DATA_INFO = {
            "symbol": "Uploaded data", "source": file.filename,
            "loaded_at": _now_iso(), "data_points": int(len(DATA))
        }
        DATA_QUALITY = _inspect_raw_data(DATA)
        REPORT = {}
        return {
            "status": "ok", "message": "File uploaded and validated.",
            "data_info": DATA_INFO, "data_quality": DATA_QUALITY
        }
    except Exception as exc:
        raise HTTPException(400, f"Could not read OHLC file: {str(exc)[:300]}")


@app.post("/api/scan")
async def scan():
    global REPORT
    if DATA is None:
        raise HTTPException(400, "Load or upload OHLC data first.")
    try:
        REPORT = run_research(DATA)
        REPORT["data_info"] = DATA_INFO
        return REPORT
    except Exception as exc:
        raise HTTPException(500, f"Research scan failed: {str(exc)[:300]}")


@app.get("/api/research")
async def research():
    if DATA is None:
        return {"status": "no_data", "message": "Load or upload OHLC data, then run scan."}
    if not REPORT:
        return {"status": "not_run", "message": "Run the historical research scan first."}
    return REPORT


@app.get("/api/ranker")
async def ranker():
    global REPORT
    if DATA is None:
        return {"status": "no_data", "message": "Load or upload OHLC data first."}
    if not REPORT:
        REPORT = run_research(DATA)
        REPORT["data_info"] = DATA_INFO
    return {
        "status": "ok", "top10": REPORT.get("top10", []),
        "buy_top5": REPORT.get("buy_top5", []),
        "sell_top5": REPORT.get("sell_top5", []),
        "note": "Historical ranking only; not a live recommendation."
    }


@app.get("/api/signals")
async def signals():
    return {
        "status": "disabled", "mode": "SIMULATION ONLY",
        "message": "Live trading signals are intentionally disabled. Use historical research only."
    }


@app.get("/api/report")
async def report():
    if not REPORT:
        raise HTTPException(404, "No report available. Run /api/scan first.")
    return REPORT


@app.get("/api/report.csv")
async def report_csv():
    if not REPORT:
        raise HTTPException(404, "No report available. Run /api/scan first.")
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Pattern", "Side", "OOS Trades", "OOS Accuracy %",
        "OOS Average Net R", "OOS Total Net R", "OOS Qualified"
    ])
    for item in REPORT.get("patterns", []):
        s = item["out_of_sample"]
        writer.writerow([
            item["pattern"], item.get("side"), s["trades"], s["accuracy"],
            s["average_r"], s["total_r"], s["qualified"]
        ])
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=ai_hunter_report.csv"}
    )


@app.get("/api/report.pdf")
async def report_pdf():
    if not REPORT:
        raise HTTPException(404, "No report available. Run /api/scan first.")
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        buffer = io.BytesIO()
        pdf = canvas.Canvas(buffer, pagesize=A4)
        width, height = A4
        y = height - 48
        pdf.setFont("Helvetica-Bold", 16)
        pdf.drawString(42, y, "AI HUNTER LAB - Historical Research Report")
        y -= 28
        pdf.setFont("Helvetica", 9)
        overall = REPORT.get("overall", {})
        oos = REPORT.get("out_of_sample", {})
        lines = [
            f"Generated: {_now_iso()}",
            f"Version: {APP_VERSION} | Mode: SIMULATION ONLY",
            f"Data points: {REPORT.get('data_points', 0)}",
            f"Overall events: {overall.get('trades', 0)}",
            f"Overall accuracy: {overall.get('accuracy', 0)}%",
            f"Overall average net R: {overall.get('average_r', 0)}",
            f"OOS trades: {oos.get('trades', 0)}",
            f"OOS accuracy: {oos.get('accuracy', 0)}%",
            f"OOS average net R: {oos.get('average_r', 0)}",
            f"Qualified OOS patterns: {REPORT.get('evidence_review', {}).get('oos_qualified_pattern_count', 0)}",
            f"Configured cost: {TRANSACTION_COST_R} R per event",
            "", "Pattern results (out-of-sample):"
        ]
        for line in lines:
            pdf.drawString(42, y, str(line)[:115])
            y -= 15
        for item in REPORT.get("patterns", []):
            s = item["out_of_sample"]
            line = (
                f"{item['pattern']}: n={s['trades']}, acc={s['accuracy']}%, "
                f"avg net R={s['average_r']}, qualified={s['qualified']}"
            )
            pdf.drawString(48, y, line[:115])
            y -= 14
            if y < 70:
                pdf.showPage()
                y = height - 50
                pdf.setFont("Helvetica", 9)
        pdf.drawString(
            42, 45,
            "Historical simulation only. Costs may be incomplete. Not a forecast or recommendation."
        )
        pdf.save()
        buffer.seek(0)
        return StreamingResponse(
            buffer, media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=ai_hunter_report.pdf"}
        )
    except ImportError:
        raise HTTPException(500, "PDF export requires reportlab in requirements.txt.")


@app.post("/api/paper-trades")
async def create_paper_trade(req: PaperTradeRequest):
    side = req.side.upper()
    if side not in ("LONG", "SHORT"):
        raise HTTPException(400, "side must be LONG or SHORT.")
    with _db() as conn:
        cur = conn.execute("""
            INSERT INTO paper_trades
            (symbol, side, entry_price, quantity, status, notes, created_at)
            VALUES (?, ?, ?, ?, 'OPEN', ?, ?)
        """, (req.symbol.upper(), side, req.entry_price, req.quantity, req.notes, _now_iso()))
        conn.commit()
        trade_id = cur.lastrowid
    return {
        "status": "ok", "trade_id": trade_id,
        "message": "Paper trade recorded; no real order was placed."
    }


@app.get("/api/paper-trades")
async def list_paper_trades(status: Optional[str] = None, limit: int = 200):
    limit = max(1, min(limit, 1000))
    with _db() as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM paper_trades WHERE status=? ORDER BY id DESC LIMIT ?",
                (status.upper(), limit)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM paper_trades ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
    return {
        "status": "ok", "count": len(rows),
        "trades": [dict(r) for r in rows],
        "mode": "PAPER SIMULATION ONLY"
    }


@app.post("/api/paper-trades/{trade_id}/close")
async def close_paper_trade(trade_id: int, req: CloseTradeRequest):
    with _db() as conn:
        row = conn.execute(
            "SELECT * FROM paper_trades WHERE id=?", (trade_id,)
        ).fetchone()
        if row is None:
            raise HTTPException(404, "Paper trade not found.")
        if row["status"] != "OPEN":
            raise HTTPException(400, "Paper trade is already closed.")
        direction = 1 if row["side"] == "LONG" else -1
        pnl = (req.exit_price - row["entry_price"]) * row["quantity"] * direction
        conn.execute("""
            UPDATE paper_trades SET exit_price=?, status='CLOSED', pnl=?,
            notes=CASE WHEN notes='' THEN ? ELSE notes || ' | ' || ? END,
            closed_at=? WHERE id=?
        """, (req.exit_price, pnl, req.notes, req.notes, _now_iso(), trade_id))
        conn.commit()
    return {
        "status": "ok", "trade_id": trade_id, "pnl": round(pnl, 4),
        "message": "Paper trade closed. This did not place a real order."
    }


@app.get("/api/paper-trades.csv")
async def paper_trades_csv():
    with _db() as conn:
        rows = conn.execute("SELECT * FROM paper_trades ORDER BY id DESC").fetchall()
    output = io.StringIO()
    writer = csv.writer(output)
    if rows:
        writer.writerow(rows[0].keys())
        for row in rows:
            writer.writerow([row[k] for k in row.keys()])
    else:
        writer.writerow([
            "id", "symbol", "side", "entry_price", "exit_price",
            "quantity", "status", "pnl"
        ])
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=paper_trades.csv"}
    )


@app.get("/api/paper-trades/{trade_id}")
async def get_paper_trade(trade_id: int):
    with _db() as conn:
        row = conn.execute(
            "SELECT * FROM paper_trades WHERE id=?", (trade_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(404, "Paper trade not found.")
    return {"status": "ok", "trade": dict(row)}


if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
