import os, io, csv, math, random
from datetime import datetime, timedelta
from typing import Optional
import httpx
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="AI Hunter Lab", version="2.0.0")
app.mount("/static", StaticFiles(directory="app/static"), name="static")

TWELVE_DATA_API_KEY = os.getenv("TWELVE_DATA_API_KEY", "")
DATA = {"symbol": "DEMO", "dates": [], "close": [], "source": "No dataset loaded"}
PORTFOLIO = {"cash": 100000.0, "quantity": 0.0, "avg_price": 0.0, "history": []}
COST_BPS = 5.0

class FetchRequest(BaseModel):
    symbol: str
    interval: str = "1day"
    outputsize: int = 500

class PaperOrder(BaseModel):
    action: str
    quantity: float

def parse_csv_bytes(raw: bytes):
    try:
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        if not reader.fieldnames:
            raise ValueError("CSV header missing")
        keys = {k.lower().strip(): k for k in reader.fieldnames if k}
        if "close" not in keys:
            raise ValueError("CSV must contain a Close column")
        rows = []
        for row in reader:
            try:
                price = float(row[keys["close"]])
                if math.isfinite(price) and price > 0:
                    date = row.get(keys.get("date", ""), "") if "date" in keys else ""
                    rows.append((str(date), price))
            except (ValueError, TypeError):
                continue
        if len(rows) < 80:
            raise ValueError("At least 80 valid Close values are required")
        return [x[0] for x in rows], [x[1] for x in rows]
    except UnicodeDecodeError:
        raise ValueError("Please upload a UTF-8 CSV file")

def sma(a, n):
    out = [None] * len(a)
    run = 0.0
    for i, v in enumerate(a):
        run += v
        if i >= n: run -= a[i-n]
        if i >= n-1: out[i] = run/n
    return out

def ema(a, n):
    out = [None] * len(a)
    alpha = 2/(n+1)
    value = None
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
        chunk = a[i-n+1:i+1]
        m = sum(chunk)/n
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
            sid = f"{key}_{j}"
            if isinstance(param, tuple):
                desc = f"{label}: {param[0]}/{param[1]}"
            else:
                desc = f"{label}: {param}"
            catalog.append({"id": sid, "name": desc, "family": label, "parameter": param})
    return catalog

CATALOG = strategy_catalog()

def make_signals(prices, item):
    n = len(prices)
    key, p = item["id"].rsplit("_", 1)
    param = item["parameter"]
    sig = [0]*n
    if key in ("sma_cross", "ema_cross", "macd"):
        fast, slow = param
        a = (sma(prices, fast) if key == "sma_cross" else ema(prices, fast))
        b = (sma(prices, slow) if key == "sma_cross" else ema(prices, slow))
        for i in range(n):
            if a[i] is not None and b[i] is not None and a[i] > b[i]: sig[i] = 1
    elif key == "rsi_revert":
        period, threshold = param
        vals = rsi(prices, period)
        for i, v in enumerate(vals):
            if v is not None and v < threshold: sig[i] = 1
    elif key == "momentum":
        for i in range(param, n):
            if prices[i] > prices[i-param]: sig[i] = 1
    elif key == "bollinger":
        period = param
        mid, sd = sma(prices, period), rolling_std(prices, period)
        for i in range(n):
            if mid[i] is not None and sd[i] is not None and prices[i] < mid[i]-2*sd[i]:
                sig[i] = 1
            elif mid[i] is not None and prices[i] > mid[i]:
                sig[i] = 0
    elif key == "price_sma":
        avg = sma(prices, param)
        for i in range(n):
            if avg[i] is not None and prices[i] > avg[i]: sig[i] = 1
    elif key == "breakout":
        period = param
        for i in range(period, n):
            if prices[i] > max(prices[i-period:i]): sig[i] = 1
    return sig

def evaluate(prices, signals, start=0, end=None):
    end = len(prices) if end is None else end
    # Signals are applied on the following observation to avoid same-bar look-ahead.
    equity, daily, changes = 100.0, [], 0
    position = 0
    peak, maxdd = 100.0, 0.0
    prev_signal = 0
    for i in range(start, end):
        target = signals[i-1] if i > start else 0
        if target != prev_signal:
            changes += 1
            equity *= (1-COST_BPS/10000)
        ret = (prices[i]/prices[i-1]-1) if i > start else 0.0
        equity *= (1 + target*ret)
        peak = max(peak, equity)
        maxdd = max(maxdd, (peak-equity)/peak*100)
        daily.append(ret*target)
        prev_signal = target
    total = (equity/100-1)*100
    positive = (sum(1 for x in daily if x > 0)/len(daily)*100) if daily else 0
    return {"return_pct": total, "max_drawdown_pct": maxdd, "position_changes": changes,
            "positive_period_pct": positive, "equity_curve": [100.0] if not daily else curve_from(prices, signals, start, end)}

def curve_from(prices, signals, start, end):
    curve, equity, prev = [100.0], 100.0, 0
    for i in range(start+1, end):
        target = signals[i-1]
        if target != prev: equity *= (1-COST_BPS/10000)
        equity *= (1+target*(prices[i]/prices[i-1]-1))
        curve.append(equity)
        prev = target
    return curve

@app.get("/", response_class=HTMLResponse)
async def home():
    with open("app/static/index.html", encoding="utf-8") as f:
        return f.read()

@app.get("/api/status")
async def status():
    return {"app":"AI Hunter Lab","version":"2.0.0","data_source":DATA["source"],"symbol":DATA["symbol"],
            "rows":len(DATA["close"]),"data_api_configured":bool(TWELVE_DATA_API_KEY),
            "mode":"historical research and virtual simulation only","strategies":len(CATALOG)}

@app.get("/api/strategies")
async def strategies():
    return {"count":len(CATALOG),"strategies":CATALOG}

@app.get("/api/data")
async def dataset():
    return {"symbol":DATA["symbol"],"source":DATA["source"],"dates":DATA["dates"],"close":DATA["close"],"rows":len(DATA["close"])}

@app.post("/api/demo")
async def demo():
    random.seed(27)
    prices, dates = [], []
    value = 2000.0
    start = datetime(2024,1,1)
    for i in range(320):
        value *= (1 + 0.00025 + 0.012*math.sin(i/17) + random.gauss(0,0.008))
        value = max(value, 10)
        prices.append(round(value, 4))
        dates.append((start+timedelta(days=i)).strftime("%Y-%m-%d"))
    DATA.update({"symbol":"DEMO","dates":dates,"close":prices,"source":"Synthetic demo dataset"})
    return {"ok":True,"rows":len(prices),"symbol":"DEMO","source":DATA["source"]}

@app.post("/api/upload")
async def upload(file: UploadFile = File(...), symbol: str = Form("UPLOADED_DATA")):
    if not file.filename.lower().endswith(".csv"): raise HTTPException(400,"Upload a CSV file")
    try: dates, close = parse_csv_bytes(await file.read())
    except ValueError as e: raise HTTPException(400,str(e))
    DATA.update({"symbol":symbol[:40],"dates":dates,"close":close,"source":"User uploaded CSV"})
    return {"ok":True,"rows":len(close),"symbol":DATA["symbol"]}

@app.post("/api/fetch")
async def fetch(req: FetchRequest):
    if not TWELVE_DATA_API_KEY: raise HTTPException(400,"Twelve Data API key is not configured. Add TWELVE_DATA_API_KEY in Render environment variables.")
    if not req.symbol.strip(): raise HTTPException(400,"Symbol is required")
    params={"symbol":req.symbol.strip(),"interval":req.interval,"outputsize":min(max(req.outputsize,80),5000),"apikey":TWELVE_DATA_API_KEY,"format":"JSON"}
    try:
        async with httpx.AsyncClient(timeout=25) as client:
            response=await client.get("https://api.twelvedata.com/time_series",params=params)
            response.raise_for_status(); payload=response.json()
        if "values" not in payload: raise HTTPException(502,payload.get("message","Provider returned no values"))
        vals=list(reversed(payload["values"])); dates=[]; close=[]
        for x in vals:
            try: dates.append(x.get("datetime","")); close.append(float(x["close"]))
            except (ValueError,KeyError,TypeError): pass
        if len(close)<80: raise HTTPException(502,"Provider returned fewer than 80 valid rows")
        DATA.update({"symbol":req.symbol.strip(),"dates":dates,"close":close,"source":"Twelve Data historical API"})
        return {"ok":True,"rows":len(close),"symbol":DATA["symbol"]}
    except httpx.HTTPError as e: raise HTTPException(502,f"Provider request failed: {e}")

@app.post("/api/discover")
async def discover():
    prices=DATA["close"]
    if len(prices)<80: raise HTTPException(400,"Load at least 80 historical observations first")
    split=max(40,int(len(prices)*.7))
    results=[]
    for item in CATALOG:
        sig=make_signals(prices,item)
        train=evaluate(prices,sig,1,split)
        test=evaluate(prices,sig,split,len(prices))
        results.append({"id":item["id"],"name":item["name"],"family":item["family"],
                        "discovery_n":split-1,"discovery_avg_pct":train["return_pct"],
                        "validation_n":len(prices)-split,"validation_avg_pct":test["return_pct"],
                        "validation_positive_pct":test["positive_period_pct"],
                        "max_drawdown_pct":test["max_drawdown_pct"],
                        "status":"Historical holdout checked"})
    results.sort(key=lambda x:x["validation_avg_pct"],reverse=True)
    return {"symbol":DATA["symbol"],"source":DATA["source"],"rows":len(prices),"results":results,
            "notice":"Exploratory historical research only. Holdout results are not predictions. Multiple testing, data quality, costs and slippage can invalidate apparent patterns."}

@app.post("/api/backtest")
async def backtest(strategy: str = Form("sma_cross_1")):
    prices=DATA["close"]
    if len(prices)<80: raise HTTPException(400,"Load at least 80 historical observations first")
    item=next((x for x in CATALOG if x["id"]==strategy),None)
    if item is None: raise HTTPException(400,"Unknown strategy. Select one of the 40 listed strategies.")
    sig=make_signals(prices,item)
    report=evaluate(prices,sig)
    return {"strategy":item["name"],"strategy_id":strategy,"rows":len(prices),**report,
            "notice":f"Illustrative long/flat historical simulation. Estimated {COST_BPS:.0f} bps per position change; no guarantee of future results."}

@app.get("/api/paper")
async def paper_state():
    last=DATA["close"][-1] if DATA["close"] else None
    unreal=(last-PORTFOLIO["avg_price"])*PORTFOLIO["quantity"] if last and PORTFOLIO["quantity"] else 0
    return {**PORTFOLIO,"last_price":last,"unrealized_pnl":unreal,"mode":"virtual only"}

@app.post("/api/paper")
async def paper_order(order: PaperOrder):
    if not DATA["close"]: raise HTTPException(400,"Load a dataset before virtual simulation")
    if order.quantity<=0: raise HTTPException(400,"Quantity must be positive")
    price=DATA["close"][-1]; action=order.action.lower()
    if action=="buy":
        cost=price*order.quantity
        if cost>PORTFOLIO["cash"]: raise HTTPException(400,"Insufficient virtual cash")
        total=PORTFOLIO["quantity"]+order.quantity
        PORTFOLIO["avg_price"]=(PORTFOLIO["avg_price"]*PORTFOLIO["quantity"]+cost)/total
        PORTFOLIO["quantity"]=total; PORTFOLIO["cash"]-=cost
    elif action=="sell":
        if order.quantity>PORTFOLIO["quantity"]: raise HTTPException(400,"Cannot sell more than virtual holdings")
        PORTFOLIO["cash"]+=price*order.quantity; PORTFOLIO["quantity"]-=order.quantity
        if PORTFOLIO["quantity"]==0: PORTFOLIO["avg_price"]=0
    else: raise HTTPException(400,"Action must be buy or sell")
    PORTFOLIO["history"].append({"action":action,"quantity":order.quantity,"price":price,"time":datetime.utcnow().isoformat()+"Z"})
    return await paper_state()

@app.post("/api/paper/reset")
async def reset_paper():
    PORTFOLIO.update({"cash":100000.0,"quantity":0.0,"avg_price":0.0,"history":[]})
    return {"ok":True,"message":"Virtual portfolio reset"}
