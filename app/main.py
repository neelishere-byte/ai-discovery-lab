import os, io, csv, statistics
from datetime import datetime
from typing import Optional
import httpx
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="AI Discovery Lab", version="1.0.0")
app.mount("/static", StaticFiles(directory="app/static"), name="static")

TWELVE_DATA_API_KEY = os.getenv("TWELVE_DATA_API_KEY", "")
# Optional: reserved for a future hosted language-model research assistant.
AI_API_KEY = os.getenv("AI_API_KEY", "")

class FetchRequest(BaseModel):
    symbol: str
    interval: str = "1day"
    outputsize: int = 500

class PaperOrder(BaseModel):
    action: str
    quantity: float

DATA = {"symbol": "DEMO", "dates": [], "close": [], "source": "Synthetic demo"}
PORTFOLIO = {"cash": 100000.0, "quantity": 0.0, "avg_price": 0.0, "history": []}

def parse_csv_bytes(raw: bytes):
    try:
        text = raw.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            raise ValueError("CSV header missing")
        keys = {k.lower().strip(): k for k in reader.fieldnames}
        if "close" not in keys:
            raise ValueError("CSV must contain a Close column")
        rows = []
        for row in reader:
            try:
                price = float(row[keys["close"]])
                if price > 0:
                    date = row.get(keys.get("date", ""), "") if "date" in keys else ""
                    rows.append((str(date), price))
            except (ValueError, TypeError):
                continue
        if len(rows) < 40:
            raise ValueError("At least 40 valid Close values are required")
        return [r[0] for r in rows], [r[1] for r in rows]
    except UnicodeDecodeError:
        raise ValueError("Please upload a UTF-8 CSV file")

@app.get("/", response_class=HTMLResponse)
async def home():
    with open("app/static/index.html", encoding="utf-8") as f:
        return f.read()

@app.get("/api/status")
async def status():
    return {
        "app": "AI Discovery Lab",
        "version": "1.0.0",
        "data_source": DATA["source"],
        "symbol": DATA["symbol"],
        "rows": len(DATA["close"]),
        "data_api_configured": bool(TWELVE_DATA_API_KEY),
        "ai_api_configured": bool(AI_API_KEY),
        "mode": "historical research and paper simulation only"
    }

@app.post("/api/upload")
async def upload(file: UploadFile = File(...), symbol: str = Form("UPLOADED_DATA")):
    global DATA
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Upload a CSV file")
    raw = await file.read()
    try:
        dates, close = parse_csv_bytes(raw)
    except ValueError as e:
        raise HTTPException(400, str(e))
    DATA = {"symbol": symbol[:40], "dates": dates, "close": close, "source": "User uploaded CSV"}
    return {"ok": True, "rows": len(close), "symbol": DATA["symbol"]}

@app.post("/api/fetch")
async def fetch(req: FetchRequest):
    global DATA
    if not TWELVE_DATA_API_KEY:
        raise HTTPException(400, "Twelve Data API key is not configured. Add it as TWELVE_DATA_API_KEY in hosting environment variables.")
    if not req.symbol.strip():
        raise HTTPException(400, "Symbol is required")
    params = {"symbol": req.symbol.strip(), "interval": req.interval, "outputsize": min(max(req.outputsize, 40), 5000), "apikey": TWELVE_DATA_API_KEY, "format": "JSON"}
    try:
        async with httpx.AsyncClient(timeout=25) as client:
            response = await client.get("https://api.twelvedata.com/time_series", params=params)
            response.raise_for_status()
            payload = response.json()
        if "values" not in payload:
            raise HTTPException(502, payload.get("message", "Data provider did not return values"))
        vals = list(reversed(payload["values"]))
        dates, close = [], []
        for item in vals:
            try:
                dates.append(item.get("datetime", ""))
                close.append(float(item["close"]))
            except (ValueError, KeyError):
                continue
        if len(close) < 40:
            raise HTTPException(502, "Provider returned fewer than 40 valid rows")
        DATA = {"symbol": req.symbol.strip(), "dates": dates, "close": close, "source": "Twelve Data historical API"}
        return {"ok": True, "rows": len(close), "symbol": req.symbol, "source": DATA["source"]}
    except httpx.HTTPError as e:
        raise HTTPException(502, f"Market data provider request failed: {str(e)}")

def sma(values, n, i):
    if i + 1 < n: return None
    return sum(values[i-n+1:i+1]) / n

def rsi(values, i, n=14):
    if i < n: return None
    changes = [values[j] - values[j-1] for j in range(i-n+1, i+1)]
    gains = sum(max(x, 0) for x in changes) / n
    losses = sum(max(-x, 0) for x in changes) / n
    if losses == 0: return 100.0
    return 100 - 100 / (1 + gains/losses)

def avg(xs):
    return sum(xs)/len(xs) if xs else None

@app.post("/api/discover")
async def discover():
    prices = DATA["close"]
    if len(prices) < 40:
        raise HTTPException(400, "Load at least 40 historical observations first")
    split = int(len(prices) * .7)
    hypotheses = [
        ("MA10 above MA30", lambda i: (sma(prices,10,i) is not None and sma(prices,30,i) is not None and sma(prices,10,i) > sma(prices,30,i))),
        ("MA10 below MA30", lambda i: (sma(prices,10,i) is not None and sma(prices,30,i) is not None and sma(prices,10,i) < sma(prices,30,i))),
        ("RSI below 30", lambda i: (rsi(prices,i) is not None and rsi(prices,i) < 30)),
        ("RSI above 70", lambda i: (rsi(prices,i) is not None and rsi(prices,i) > 70)),
        ("Positive 5-observation momentum", lambda i: i >= 5 and prices[i] > prices[i-5]),
        ("Negative 5-observation momentum", lambda i: i >= 5 and prices[i] < prices[i-5]),
        ("Large daily move > 1%", lambda i: i >= 1 and abs(prices[i]/prices[i-1]-1) > .01),
    ]
    results = []
    for name, rule in hypotheses:
        discovery, validation = [], []
        for i in range(30, len(prices)-1):
            if rule(i):
                ret = prices[i+1]/prices[i]-1
                (discovery if i < split else validation).append(ret)
        if len(discovery) >= 5:
            results.append({
                "rule": name, "discovery_n": len(discovery),
                "discovery_avg_pct": avg(discovery)*100,
                "validation_n": len(validation),
                "validation_avg_pct": avg(validation)*100 if validation else None,
                "validation_positive_pct": sum(x > 0 for x in validation)/len(validation)*100 if validation else None,
                "status": "Unseen-period checked" if len(validation) >= 5 else "Insufficient validation sample"
            })
    results.sort(key=lambda x: x["validation_avg_pct"] if x["validation_avg_pct"] is not None else -999, reverse=True)
    return {"symbol": DATA["symbol"], "source": DATA["source"], "rows": len(prices), "split_index": split, "results": results,
            "notice": "Exploratory research only. Multiple testing, small samples, data snooping, costs and slippage can invalidate apparent patterns."}

@app.post("/api/backtest")
async def backtest(strategy: str = Form("ma")):
    p = DATA["close"]
    if len(p) < 40: raise HTTPException(400, "Load historical data first")
    cash, qty, pos = 100.0, 0.0, 0
    curve, switches = [], 0
    peak, maxdd = 100.0, 0.0
    for i in range(len(p)):
        signal = 0
        if strategy == "ma":
            a,b=sma(p,10,i),sma(p,30,i)
            if a is not None and b is not None: signal=1 if a>b else -1
        elif strategy == "rsi":
            value=rsi(p,i)
            if value is not None: signal=1 if value<30 else (-1 if value>70 else 0)
        elif strategy == "momentum":
            if i>=10: signal=1 if p[i]>p[i-10] else -1
        if signal != pos:
            if pos == 1 and qty:
                cash += qty*p[i]; qty=0; switches += 1
            if signal == 1 and cash:
                qty=cash/p[i]; cash=0
            pos=signal
        equity=cash+qty*p[i]
        curve.append(equity)
        peak=max(peak,equity)
        maxdd=max(maxdd,(peak-equity)/peak*100)
    ret=(curve[-1]/100-1)*100
    return {"strategy":strategy,"rows":len(p),"return_pct":ret,"max_drawdown_pct":maxdd,"position_changes":switches,"equity_curve":curve,
            "notice":"Illustrative long/flat simulation. No fees, spread, slippage, taxes or execution constraints included."}

@app.get("/api/paper")
async def paper_state():
    last = DATA["close"][-1] if DATA["close"] else None
    unreal = (last-PORTFOLIO["avg_price"])*PORTFOLIO["quantity"] if last and PORTFOLIO["quantity"] else 0
    return {**PORTFOLIO, "last_price":last, "unrealized_pnl":unreal, "mode":"virtual only"}

@app.post("/api/paper")
async def paper_order(order: PaperOrder):
    if not DATA["close"]: raise HTTPException(400,"Load a dataset before paper simulation")
    if order.quantity <= 0: raise HTTPException(400,"Quantity must be positive")
    price=DATA["close"][-1]
    action=order.action.lower()
    if action=="buy":
        cost=price*order.quantity
        if cost>PORTFOLIO["cash"]: raise HTTPException(400,"Insufficient virtual cash")
        total=PORTFOLIO["quantity"]+order.quantity
        PORTFOLIO["avg_price"]=(PORTFOLIO["avg_price"]*PORTFOLIO["quantity"]+cost)/total
        PORTFOLIO["quantity"]=total; PORTFOLIO["cash"]-=cost
    elif action=="sell":
        if order.quantity>PORTFOLIO["quantity"]: raise HTTPException(400,"Cannot sell more than virtual holdings")
        PORTFOLIO["cash"]+=price*order.quantity
        PORTFOLIO["quantity"]-=order.quantity
        if PORTFOLIO["quantity"]==0: PORTFOLIO["avg_price"]=0
    else: raise HTTPException(400,"Action must be buy or sell")
    PORTFOLIO["history"].append({"action":action,"quantity":order.quantity,"price":price,"time":datetime.utcnow().isoformat()+"Z"})
    return await paper_state()

@app.post("/api/paper/reset")
async def reset_paper():
    PORTFOLIO.update({"cash":100000.0,"quantity":0.0,"avg_price":0.0,"history":[]})
    return {"ok":True,"message":"Virtual portfolio reset"}
