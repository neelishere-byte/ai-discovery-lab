import os, io, csv, math, random
from datetime import datetime, timedelta
from typing import Optional
import httpx
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

app = FastAPI(title="AI Hunter Lab", version="2.1.0")
app.mount("/static", StaticFiles(directory="app/static"), name="static")

TWELVE_DATA_API_KEY = os.getenv("TWELVE_DATA_API_KEY", "")
DATA = {"symbol": "DEMO", "dates": [], "close": [], "source": "No dataset loaded", "quality": {}}
PORTFOLIO = {"cash": 100000.0, "quantity": 0.0, "avg_price": 0.0, "history": [], "realized_pnl": 0.0}
DEFAULT_FEE_BPS = 5.0
DEFAULT_SLIPPAGE_BPS = 5.0
ALLOWED_INTERVALS = {"1day", "1week", "1month", "1h", "4h", "1min", "5min", "15min", "30min"}

class FetchRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=80)
    interval: str = "1day"
    outputsize: int = Field(default=500, ge=80, le=5000)

class PaperOrder(BaseModel):
    action: str
    quantity: float = Field(gt=0, le=1000000)


def parse_date(value):
    value = str(value or "").strip()
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        for fmt in ("%Y/%m/%d", "%d-%m-%Y", "%m/%d/%Y", "%d/%m/%Y"):
            try:
                return datetime.strptime(value, fmt).date().isoformat()
            except ValueError:
                pass
    return None


def normalize_rows(rows):
    """Sort chronologically and keep the last valid record for each date."""
    by_date = {}
    no_date = 0
    for date, price in rows:
        if date:
            by_date[date] = price
        else:
            no_date += 1
    ordered = sorted(by_date.items(), key=lambda x: x[0])
    return [x[0] for x in ordered], [x[1] for x in ordered], no_date


def parse_csv_bytes(raw: bytes):
    try:
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        if not reader.fieldnames:
            raise ValueError("CSV header missing")
        keys = {k.lower().strip(): k for k in reader.fieldnames if k}
        if "date" not in keys or "close" not in keys:
            raise ValueError("CSV must contain Date and Close columns")
        rows, invalid = [], 0
        for row in reader:
            date = parse_date(row.get(keys["date"], ""))
            try:
                price = float(row.get(keys["close"], ""))
                if not date or not math.isfinite(price) or price <= 0:
                    invalid += 1
                    continue
                rows.append((date, price))
            except (ValueError, TypeError):
                invalid += 1
        dates, close, _ = normalize_rows(rows)
        duplicates = len(rows) - len(dates)
        if len(close) < 80:
            raise ValueError(f"Only {len(close)} unique valid rows found; at least 80 are required")
        quality = {"valid_rows": len(close), "invalid_rows": invalid, "duplicate_dates": duplicates,
                   "date_order": "ascending", "missing_dates": "Not inferred (market holidays/weekends vary)"}
        return dates, close, quality
    except UnicodeDecodeError:
        raise ValueError("Please upload a UTF-8 CSV file")


def quality_report(dates, close, source):
    gaps = sum(1 for i in range(1, len(dates)) if dates[i] <= dates[i-1]) if dates else 0
    return {"rows": len(close), "valid_dates": sum(bool(x) for x in dates), "invalid_order_pairs": gaps,
            "nonpositive_prices": sum(1 for x in close if not math.isfinite(x) or x <= 0),
            "source": source, "status": "PASS" if len(close) >= 80 and gaps == 0 else "CHECK"}


def sma(a, n):
    out = [None] * len(a); run = 0.0
    for i, v in enumerate(a):
        run += v
        if i >= n: run -= a[i-n]
        if i >= n-1: out[i] = run/n
    return out


def ema(a, n):
    out = [None] * len(a); alpha = 2/(n+1); value = None
    for i, v in enumerate(a):
        value = v if value is None else alpha*v + (1-alpha)*value
        if i >= n-1: out[i] = value
    return out


def rsi(a, n=14):
    out = [None] * len(a)
    for i in range(n, len(a)):
        changes = [a[j]-a[j-1] for j in range(i-n+1, i+1)]
        gains = sum(max(x, 0) for x in changes)/n
        losses = sum(max(-x, 0) for x in changes)/n
        out[i] = 100.0 if losses == 0 else 100-100/(1+gains/losses)
    return out


def rolling_std(a, n):
    out = [None]*len(a)
    for i in range(n-1, len(a)):
        chunk = a[i-n+1:i+1]; m = sum(chunk)/n
        out[i] = math.sqrt(sum((x-m)**2 for x in chunk)/n)
    return out


def strategy_catalog():
    catalog = []
    families = [
        ("sma_cross", "SMA crossover", [(5,20),(10,30),(20,50),(5,50),(10,50)]),
        ("ema_cross", "EMA crossover", [(5,20),(8,21),(10,30),(12,26),(20,50)]),
        ("rsi_revert", "RSI mean-reversion", [(7,25),(14,30),(14,35),(21,30),(21,35)]),
        ("momentum", "Momentum", [3,5,10,15,20]),
        ("bollinger", "Bollinger re-entry", [10,14,20,30,40]),
        ("price_sma", "Price vs SMA trend", [10,20,30,50,100]),
        ("macd", "MACD-style EMA trend", [(5,13),(8,21),(12,26),(10,30),(20,50)]),
        ("breakout", "Price-channel breakout", [10,15,20,30,50]),
    ]
    for key, label, params in families:
        for j, param in enumerate(params, 1):
            desc = f"{label}: {param[0]}/{param[1]}" if isinstance(param, tuple) else f"{label}: {param}"
            catalog.append({"id": f"{key}_{j}", "name": desc, "family": label, "parameter": param})
    return catalog

CATALOG = strategy_catalog()


def make_signals(prices, item):
    n = len(prices); key = item["id"].rsplit("_", 1)[0]; param = item["parameter"]; sig = [0]*n
    if key in ("sma_cross", "ema_cross", "macd"):
        fast, slow = param
        a = sma(prices, fast) if key == "sma_cross" else ema(prices, fast)
        b = sma(prices, slow) if key == "sma_cross" else ema(prices, slow)
        for i in range(n):
            if a[i] is not None and b[i] is not None and a[i] > b[i]: sig[i] = 1
    elif key == "rsi_revert":
        period, threshold = param; vals = rsi(prices, period)
        for i, v in enumerate(vals):
            if v is not None and v < threshold: sig[i] = 1
    elif key == "momentum":
        for i in range(param, n):
            if prices[i] > prices[i-param]: sig[i] = 1
    elif key == "bollinger":
        period = param; mid, sd = sma(prices, period), rolling_std(prices, period)
        for i in range(n):
            if mid[i] is not None and sd[i] is not None and prices[i] < mid[i]-2*sd[i]: sig[i] = 1
            elif mid[i] is not None and prices[i] > mid[i]: sig[i] = 0
    elif key == "price_sma":
        avg = sma(prices, param)
        for i in range(n):
            if avg[i] is not None and prices[i] > avg[i]: sig[i] = 1
    elif key == "breakout":
        for i in range(param, n):
            if prices[i] > max(prices[i-param:i]): sig[i] = 1
    return sig


def evaluate(prices, signals, start=0, end=None, fee_bps=DEFAULT_FEE_BPS, slippage_bps=DEFAULT_SLIPPAGE_BPS):
    end = len(prices) if end is None else end
    equity, daily, changes, position, peak, maxdd, prev_signal = 100.0, [], 0, 0, 100.0, 0.0, 0
    curve = [100.0]
    total_cost_bps = max(0.0, fee_bps) + max(0.0, slippage_bps)
    for i in range(start, end):
        target = signals[i-1] if i > start else 0
        ret = (prices[i]/prices[i-1]-1) if i > start else 0.0
        if target != prev_signal:
            changes += 1
            equity *= (1-total_cost_bps/10000)
        equity *= (1 + target*ret)
        peak = max(peak, equity)
        maxdd = max(maxdd, (peak-equity)/peak*100)
        daily.append((equity/curve[-1]-1) if curve[-1] else 0.0)
        curve.append(equity)
        prev_signal = target
    total = (equity/100-1)*100
    positive = (sum(1 for x in daily if x > 0)/len(daily)*100) if daily else 0
    return {"return_pct": total, "max_drawdown_pct": maxdd, "position_changes": changes,
            "positive_period_pct": positive, "equity_curve": curve}


@app.get("/", response_class=HTMLResponse)
async def home():
    with open("app/static/index.html", encoding="utf-8") as f: return f.read()

@app.get("/api/status")
async def status():
    return {"app":"AI Hunter Lab", "version":"2.1.0", "data_source":DATA["source"], "symbol":DATA["symbol"],
            "rows":len(DATA["close"]), "data_api_configured":bool(TWELVE_DATA_API_KEY),
            "mode":"historical research and virtual simulation only", "strategies":len(CATALOG)}

@app.get("/api/strategies")
async def strategies(): return {"count":len(CATALOG), "strategies":CATALOG}

@app.get("/api/data")
async def dataset():
    return {"symbol":DATA["symbol"], "source":DATA["source"], "dates":DATA["dates"], "close":DATA["close"], "rows":len(DATA["close"]), "quality":DATA.get("quality", {})}

@app.get("/api/quality")
async def data_quality():
    if not DATA["close"]: return {"status":"NO_DATA", "message":"Load a dataset to run validation."}
    return {**quality_report(DATA["dates"], DATA["close"], DATA["source"]), **DATA.get("quality", {})}

@app.post("/api/demo")
async def demo():
    random.seed(27); prices, dates = [], []; value = 2000.0; start = datetime(2024,1,1)
    for i in range(320):
        value *= (1 + 0.00025 + 0.012*math.sin(i/17) + random.gauss(0,0.008))
        value = max(value, 10); prices.append(round(value, 4)); dates.append((start+timedelta(days=i)).strftime("%Y-%m-%d"))
    DATA.update({"symbol":"DEMO", "dates":dates, "close":prices, "source":"Synthetic demo dataset",
                 "quality":{"valid_rows":len(prices), "invalid_rows":0, "duplicate_dates":0, "date_order":"ascending"}})
    return {"ok":True, "rows":len(prices), "symbol":"DEMO", "source":DATA["source"], "quality":DATA["quality"]}

@app.post("/api/upload")
async def upload(file: UploadFile = File(...), symbol: str = Form("UPLOADED_DATA")):
    if not file.filename.lower().endswith(".csv"): raise HTTPException(400,"Upload a CSV file")
    try: dates, close, quality = parse_csv_bytes(await file.read())
    except ValueError as e: raise HTTPException(400,str(e))
    DATA.update({"symbol":symbol[:40], "dates":dates, "close":close, "source":"User uploaded CSV", "quality":quality})
    return {"ok":True, "rows":len(close), "symbol":DATA["symbol"], "quality":quality}

@app.post("/api/fetch")
async def fetch(req: FetchRequest):
    if not TWELVE_DATA_API_KEY: raise HTTPException(400,"Twelve Data API key is not configured. Add TWELVE_DATA_API_KEY privately in Render environment variables.")
    if req.interval not in ALLOWED_INTERVALS: raise HTTPException(400,"Unsupported interval")
    params={"symbol":req.symbol.strip(), "interval":req.interval, "outputsize":req.outputsize, "apikey":TWELVE_DATA_API_KEY, "format":"JSON", "order":"ASC"}
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response=await client.get("https://api.twelvedata.com/time_series", params=params)
            response.raise_for_status(); payload=response.json()
        if "values" not in payload:
            message=payload.get("message") or payload.get("code") or "Provider returned no values"
            raise HTTPException(502,str(message))
        rows=[]; invalid=0
        for item in payload["values"]:
            date=parse_date(item.get("datetime"))
            try:
                price=float(item["close"])
                if date and math.isfinite(price) and price>0: rows.append((date,price))
                else: invalid+=1
            except (ValueError,KeyError,TypeError): invalid+=1
        dates, close, _ = normalize_rows(rows); duplicates=len(rows)-len(dates)
        if len(close)<80: raise HTTPException(502,f"Provider returned only {len(close)} unique valid rows; 80 are required")
        quality={"valid_rows":len(close), "invalid_rows":invalid, "duplicate_dates":duplicates, "date_order":"ascending"}
        DATA.update({"symbol":req.symbol.strip(), "dates":dates, "close":close, "source":"Twelve Data historical API", "quality":quality})
        return {"ok":True, "rows":len(close), "symbol":DATA["symbol"], "quality":quality}
    except httpx.HTTPError as e: raise HTTPException(502,f"Provider request failed: {e}")

@app.post("/api/discover")
async def discover(fee_bps: float = Form(DEFAULT_FEE_BPS), slippage_bps: float = Form(DEFAULT_SLIPPAGE_BPS)):
    prices=DATA["close"]
    if len(prices)<80: raise HTTPException(400,"Load at least 80 historical observations first")
    if not (0 <= fee_bps <= 100 and 0 <= slippage_bps <= 100): raise HTTPException(400,"Cost inputs must be between 0 and 100 bps")
    split=max(40,int(len(prices)*.7)); results=[]
    for item in CATALOG:
        sig=make_signals(prices,item)
        train=evaluate(prices,sig,1,split,fee_bps,slippage_bps)
        test=evaluate(prices,sig,split,len(prices),fee_bps,slippage_bps)
        results.append({"id":item["id"], "name":item["name"], "family":item["family"],
                        "discovery_n":split-1, "discovery_avg_pct":train["return_pct"],
                        "validation_n":len(prices)-split, "validation_avg_pct":test["return_pct"],
                        "validation_positive_pct":test["positive_period_pct"], "max_drawdown_pct":test["max_drawdown_pct"],
                        "position_changes":test["position_changes"], "status":"Historical holdout checked"})
    results.sort(key=lambda x:x["validation_avg_pct"],reverse=True)
    return {"symbol":DATA["symbol"], "source":DATA["source"], "rows":len(prices), "results":results,
            "costs":{"fee_bps":fee_bps,"slippage_bps":slippage_bps,"total_bps_per_change":fee_bps+slippage_bps},
            "notice":"Exploratory historical research only. Holdout results are not predictions. Multiple testing, data quality, costs and slippage can invalidate apparent patterns."}

@app.post("/api/backtest")
async def backtest(strategy: str = Form("sma_cross_1"), fee_bps: float = Form(DEFAULT_FEE_BPS), slippage_bps: float = Form(DEFAULT_SLIPPAGE_BPS)):
    prices=DATA["close"]
    if len(prices)<80: raise HTTPException(400,"Load at least 80 historical observations first")
    if not (0 <= fee_bps <= 100 and 0 <= slippage_bps <= 100): raise HTTPException(400,"Cost inputs must be between 0 and 100 bps")
    item=next((x for x in CATALOG if x["id"]==strategy),None)
    if item is None: raise HTTPException(400,"Unknown strategy. Select one of the 40 listed strategies.")
    report=evaluate(prices,make_signals(prices,item),0,len(prices),fee_bps,slippage_bps)
    return {"strategy":item["name"], "strategy_id":strategy, "rows":len(prices), **report,
            "costs":{"fee_bps":fee_bps,"slippage_bps":slippage_bps},
            "notice":f"Illustrative long/flat historical simulation. Includes {fee_bps:g} bps estimated fee + {slippage_bps:g} bps estimated slippage per position change; not a forecast."}

@app.get("/api/paper")
async def paper_state():
    last=DATA["close"][-1] if DATA["close"] else None
    market_value=last*PORTFOLIO["quantity"] if last is not None else 0
    unreal=(market_value-PORTFOLIO["avg_price"]*PORTFOLIO["quantity"]) if last is not None else 0
    return {**PORTFOLIO, "last_price":last, "market_value":market_value, "unrealized_pnl":unreal,
            "equity":PORTFOLIO["cash"]+market_value, "mode":"virtual only"}

@app.post("/api/paper")
async def paper_order(order: PaperOrder):
    if not DATA["close"]: raise HTTPException(400,"Load a dataset before virtual simulation")
    price=DATA["close"][-1]; action=order.action.lower(); qty=order.quantity
    if action not in ("buy","sell"): raise HTTPException(400,"Action must be buy or sell")
    slip=DEFAULT_SLIPPAGE_BPS/10000; fee_rate=DEFAULT_FEE_BPS/10000
    execution=price*(1+slip if action=="buy" else 1-slip)
    notional=execution*qty; fee=notional*fee_rate
    if action=="buy":
        total_cost=notional+fee
        if total_cost>PORTFOLIO["cash"]: raise HTTPException(400,"Insufficient virtual cash including estimated costs")
        total_qty=PORTFOLIO["quantity"]+qty
        PORTFOLIO["avg_price"]=(PORTFOLIO["avg_price"]*PORTFOLIO["quantity"]+total_cost)/total_qty
        PORTFOLIO["quantity"]=total_qty; PORTFOLIO["cash"]-=total_cost
        realized=0.0
    else:
        if qty>PORTFOLIO["quantity"]: raise HTTPException(400,"Cannot sell more than virtual holdings")
        proceeds=notional-fee; realized=proceeds-(PORTFOLIO["avg_price"]*qty)
        PORTFOLIO["cash"]+=proceeds; PORTFOLIO["quantity"]-=qty; PORTFOLIO["realized_pnl"]+=realized
        if PORTFOLIO["quantity"]<1e-10: PORTFOLIO["quantity"]=0.0; PORTFOLIO["avg_price"]=0.0
    PORTFOLIO["history"].append({"action":action,"quantity":qty,"reference_price":price,"execution_price":round(execution,8),
                                  "fee":round(fee,4),"slippage_bps":DEFAULT_SLIPPAGE_BPS,"realized_pnl":round(realized,4),
                                  "time":datetime.utcnow().isoformat()+"Z"})
    return await paper_state()

@app.post("/api/paper/reset")
async def reset_paper():
    PORTFOLIO.update({"cash":100000.0,"quantity":0.0,"avg_price":0.0,"history":[],"realized_pnl":0.0})
    return {"ok":True,"message":"Virtual portfolio reset"}
