import io, os
from datetime import datetime, timedelta
import pandas as pd
import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

app = FastAPI(title="AI HUNTER LAB", version="3.2.0")
DATA = None
REPORT = []
BASE = "https://api.twelvedata.com"

# Ranker settings. These are research assumptions, not guarantees.
MIN_TRADES = 20
MIN_ACCURACY = 85.0
RR = 2.0
HORIZON = 5

def tidy(df):
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.rename(columns={"timestamp":"date","datetime":"date","time":"date",
                            "o":"open","h":"high","l":"low","c":"close"})
    if not all(c in df.columns for c in ["open","high","low","close"]):
        raise ValueError("OHLC columns required: Date, Open, High, Low, Close.")
    if "date" not in df:
        df["date"] = range(1, len(df) + 1)
    for c in ["open","high","low","close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open","high","low","close"])
    df = df[(df.high >= df.low) & (df.close > 0)].reset_index(drop=True)
    if len(df) < 30:
        raise ValueError("At least 30 valid candles are required for scanning and research.")
    return df

def swings(s, high=True):
    a = s.tolist()
    out = []
    for i in range(3, len(a)-3):
        w = a[i-3:i+4]
        if (high and a[i] == max(w)) or ((not high) and a[i] == min(w)):
            out.append((i, a[i]))
    return out

def detect(df):
    hi, lo = swings(df.high), swings(df.low, False)
    out = []

    def add(name, i, note, score):
        out.append({"pattern":name, "candle":int(i), "date":str(df.iloc[i].date),
                    "match_score":score, "detail":note})

    for (i,a),(j,b) in zip(hi,hi[1:]):
        if j-i >= 5 and abs(a-b)/max(abs(a),abs(b),1e-9) < .025:
            add("Double Top",j,"Two nearby swing highs.",85)
    for (i,a),(j,b) in zip(lo,lo[1:]):
        if j-i >= 5 and abs(a-b)/max(abs(a),abs(b),1e-9) < .025:
            add("Double Bottom",j,"Two nearby swing lows.",85)

    for seq,name,inverse in [(hi,"Head & Shoulders",False),(lo,"Inverse Head & Shoulders",True)]:
        for k in range(len(seq)-2):
            (i,a),(j,b),(m,c) = seq[k:k+3]
            shoulders = abs(a-c)/max(abs(a),abs(c),1e-9) < .06
            middle = (b < a*.985 and b < c*.985) if inverse else (b > a*1.015 and b > c*1.015)
            if j-i >= 3 and m-j >= 3 and shoulders and middle:
                add(name,m,"Three swing points with a prominent middle peak/trough.",82)

    for i in range(1,len(df)):
        o,h,l,c = [float(df.iloc[i][x]) for x in ("open","high","low","close")]
        po,pc = float(df.iloc[i-1].open),float(df.iloc[i-1].close)
        body = abs(c-o)
        rng = max(h-l,1e-9)
        lower = min(o,c)-l
        upper = h-max(o,c)
        if body/rng < .12:
            add("Doji",i,"Open and close are close together.",70)
        if c>o and pc<po and c>=po and o<=pc:
            add("Bullish Engulfing",i,"Current body covers previous bearish body.",75)
        if c<o and pc>po and o>=pc and c<=po:
            add("Bearish Engulfing",i,"Current body covers previous bullish body.",75)
        if lower>body*2 and upper<max(body,1e-9)*.7:
            add("Hammer-like Candle",i,"Long lower wick and small body.",68)
        if upper>body*2 and lower<max(body,1e-9)*.7:
            add("Shooting-star-like Candle",i,"Long upper wick and small body.",68)

    out.sort(key=lambda x:x["candle"])
    return out[-500:]

def atr_series(df, period=14):
    prev = df.close.shift(1)
    tr = pd.concat([(df.high-df.low).abs(),
                    (df.high-prev).abs(),
                    (df.low-prev).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()

# Setup definitions are deliberately transparent and rule-based.
BUY_SETUPS = [
    "Bullish Engulfing", "Double Bottom", "Hammer + Confirmation",
    "Inverse Head & Shoulders", "Bullish Breakout + Retest"
]
SELL_SETUPS = [
    "Bearish Engulfing", "Double Top", "Shooting Star + Confirmation",
    "Head & Shoulders", "Bearish Breakdown + Retest"
]

def build_setup_events(df):
    """Return candidate pattern events. A separate next-candle break confirms them."""
    events = {name: [] for name in BUY_SETUPS + SELL_SETUPS}
    hi, lo = swings(df.high), swings(df.low, False)

    for i in range(2, len(df)-2):
        r = df.iloc[i]
        p = df.iloc[i-1]
        o,h,l,c = map(float, (r.open,r.high,r.low,r.close))
        po,pc = float(p.open),float(p.close)
        body = abs(c-o)
        rng = max(h-l, 1e-9)
        lower = min(o,c)-l
        upper = h-max(o,c)

        if c > o and pc < po and c >= po and o <= pc:
            events["Bullish Engulfing"].append(i)
        if c < o and pc > po and o >= pc and c <= po:
            events["Bearish Engulfing"].append(i)
        if lower > body*2 and upper < max(body,1e-9)*.7:
            events["Hammer + Confirmation"].append(i)
        if upper > body*2 and lower < max(body,1e-9)*.7:
            events["Shooting Star + Confirmation"].append(i)

    # Swing-based formations: the last swing is the pattern candle.
    for (i,a),(j,b) in zip(hi,hi[1:]):
        if j-i >= 5 and abs(a-b)/max(abs(a),abs(b),1e-9) < .025:
            events["Double Top"].append(j)
    for (i,a),(j,b) in zip(lo,lo[1:]):
        if j-i >= 5 and abs(a-b)/max(abs(a),abs(b),1e-9) < .025:
            events["Double Bottom"].append(j)

    for seq, name, inverse in [(hi,"Head & Shoulders",False),(lo,"Inverse Head & Shoulders",True)]:
        for k in range(len(seq)-2):
            (i,a),(j,b),(m,c) = seq[k:k+3]
            shoulders = abs(a-c)/max(abs(a),abs(c),1e-9) < .06
            middle = (b < a*.985 and b < c*.985) if inverse else (b > a*1.015 and b > c*1.015)
            if j-i >= 3 and m-j >= 3 and shoulders and middle:
                events[name].append(m)

    # Breakout/retest candidates: price closes beyond a prior 20-bar level,
    # then returns near that level on the following candle.
    for i in range(21, len(df)-2):
        prior_high = float(df.high.iloc[i-20:i].max())
        prior_low = float(df.low.iloc[i-20:i].min())
        tol = max(float(atr_series(df).iloc[i])*.25, 1e-9)
        if float(df.close.iloc[i]) > prior_high and abs(float(df.low.iloc[i+1])-prior_high) <= tol:
            events["Bullish Breakout + Retest"].append(i)
        if float(df.close.iloc[i]) < prior_low and abs(float(df.high.iloc[i+1])-prior_low) <= tol:
            events["Bearish Breakdown + Retest"].append(i)

    return {k: sorted(set(v)) for k,v in events.items()}

def evaluate_event(df, atr, signal_i, side):
    """
    Signal candle is followed by a confirmation candle closing beyond the
    signal candle extreme. Entry is at the next candle open.
    Conservative rule: if SL and TP are touched in one candle, count a loss.
    """
    confirm_i = signal_i + 1
    entry_i = signal_i + 2
    if entry_i >= len(df) or pd.isna(atr.iloc[confirm_i]):
        return None
    confirm = df.iloc[confirm_i]
    signal = df.iloc[signal_i]
    if side == "BUY" and float(confirm.close) <= float(signal.high):
        return None
    if side == "SELL" and float(confirm.close) >= float(signal.low):
        return None

    entry = float(df.open.iloc[entry_i])
    vol = float(atr.iloc[confirm_i])
    if not pd.notna(vol) or vol <= 0:
        return None

    if side == "BUY":
        stop = min(float(signal.low), float(confirm.low)) - .10*vol
        risk = entry-stop
        if risk <= 0: return None
        target = entry + RR*risk
    else:
        stop = max(float(signal.high), float(confirm.high)) + .10*vol
        risk = stop-entry
        if risk <= 0: return None
        target = entry - RR*risk

    end_i = min(len(df)-1, entry_i+HORIZON-1)
    outcome = "OPEN"
    exit_price = float(df.close.iloc[end_i])
    for k in range(entry_i, end_i+1):
        bar = df.iloc[k]
        if side == "BUY":
            hit_sl = float(bar.low) <= stop
            hit_tp = float(bar.high) >= target
        else:
            hit_sl = float(bar.high) >= stop
            hit_tp = float(bar.low) <= target
        if hit_sl and hit_tp:
            outcome, exit_price = "LOSS", stop
            break
        if hit_sl:
            outcome, exit_price = "LOSS", stop
            break
        if hit_tp:
            outcome, exit_price = "WIN", target
            break
    if outcome == "OPEN":
        move = (exit_price-entry) if side=="BUY" else (entry-exit_price)
        outcome = "WIN" if move > 0 else "LOSS"
    return {"side":side, "signal_date":str(df.date.iloc[signal_i]),
            "confirmation_date":str(df.date.iloc[confirm_i]),
            "entry_date":str(df.date.iloc[entry_i]), "entry":round(entry,6),
            "stop_loss":round(stop,6), "target":round(target,6),
            "outcome":outcome, "exit_date":str(df.date.iloc[end_i])}

def make_ranker(df):
    events = build_setup_events(df)
    atr = atr_series(df)
    definitions = [(x,"BUY") for x in BUY_SETUPS] + [(x,"SELL") for x in SELL_SETUPS]
    rankings = []
    latest_signals = []
    for name,side in definitions:
        trades = []
        for i in events.get(name,[]):
            result = evaluate_event(df,atr,i,side)
            if result:
                trades.append(result)
        wins = sum(t["outcome"]=="WIN" for t in trades)
        total = len(trades)
        accuracy = round(100*wins/total,2) if total else None
        qualified = total >= MIN_TRADES and accuracy is not None and accuracy >= MIN_ACCURACY
        rankings.append({"setup":name,"side":side,"trades_tested":total,
                         "wins":wins,"losses":total-wins,"accuracy":accuracy,
                         "qualified":qualified,
                         "status":"QUALIFIED" if qualified else
                                 ("NEED MORE DATA" if total < MIN_TRADES else "BELOW 85%")})

        # Current signal: latest event with a valid next-candle confirmation.
        for i in reversed(events.get(name,[])):
            # Only emit a fresh candidate when the most recent candle is the
            # confirmation candle; the next candle has not yet opened.
            if i+1 != len(df)-1:
                continue
            confirm, signal = df.iloc[i+1], df.iloc[i]
            confirmed = (float(confirm.close)>float(signal.high)) if side=="BUY" else (float(confirm.close)<float(signal.low))
            if confirmed:
                latest_signals.append({"setup":name,"side":side,
                    "signal_date":str(df.date.iloc[i]),"confirmation_date":str(df.date.iloc[i+1]),
                    "entry_reference":round(float(df.close.iloc[i+1]),6),
                    "status":"PAPER SIGNAL CANDIDATE — wait for next candle open"})
                break

    rankings.sort(key=lambda x: (x["qualified"], x["accuracy"] or -1, x["trades_tested"]), reverse=True)
    buy = [x for x in rankings if x["side"]=="BUY" and x["qualified"]][:5]
    sell = [x for x in rankings if x["side"]=="SELL" and x["qualified"]][:5]
    return {"minimum_trades":MIN_TRADES,"minimum_accuracy":MIN_ACCURACY,
            "risk_reward":f"1:{RR}","holding_horizon_candles":HORIZON,
            "buy_top5":buy,"sell_top5":sell,
            "all_setups":rankings,"latest_confirmed_candidates":latest_signals,
            "notice":"Historical paper research only. Accuracy is not a forecast. Costs, spread, slippage and gaps are not included."}

def api_key():
    k = os.getenv("TWELVE_DATA_API_KEY","").strip()
    if not k:
        raise HTTPException(503,"Set TWELVE_DATA_API_KEY in Render Environment Variables.")
    return k

@app.get("/",response_class=HTMLResponse)
def home():
    p = os.path.join(os.path.dirname(__file__),"static","index.html")
    if not os.path.exists(p):
        raise HTTPException(500,"app/static/index.html missing")
    return open(p,encoding="utf-8").read()

@app.get("/api/status")
def status():
    return {"status":"online","version":"3.2.0",
            "api_key_configured":bool(os.getenv("TWELVE_DATA_API_KEY")),
            "ranker":"enabled","minimum_accuracy":MIN_ACCURACY}

@app.get("/api/market/search")
async def search_symbol(q:str, market:str="All"):
    params = {"symbol":q.strip(),"apikey":api_key()}
    if not q.strip():
        raise HTTPException(400,"Enter a company name or symbol.")
    async with httpx.AsyncClient(timeout=25) as c:
        r = await c.get(BASE+"/symbol_search",params=params)
    d = r.json()
    if r.status_code!=200 or d.get("status")=="error":
        raise HTTPException(502,d.get("message","Symbol search unavailable."))
    results = []
    for x in d.get("data",[])[:40]:
        typ = (str(x.get("instrument_type",""))+" "+str(x.get("type",""))).lower()
        sym = str(x.get("symbol","")).upper()
        if "crypto" in typ: cat = "Crypto"
        elif "forex" in typ or ("/" in sym and len(sym.replace("/",""))==6): cat = "Forex"
        elif "commod" in typ or sym.startswith("XAU"): cat = "Commodities"
        elif "index" in typ: cat = "Indices"
        elif "stock" in typ or "equity" in typ: cat = "Stocks"
        else: cat = "Other"
        results.append({"symbol":x.get("symbol",""),"name":x.get("instrument_name") or x.get("name") or "",
                        "exchange":x.get("exchange") or x.get("mic_code") or "",
                        "country":x.get("country") or "","category":cat})
    if market!="All":
        results = [x for x in results if x["category"]==market]
    return {"results":results,"note":"Available symbols depend on provider coverage and subscription."}

@app.post("/api/market/load")
async def load_market(body:dict):
    global DATA,REPORT
    symbol = str(body.get("symbol","")).strip()
    interval = str(body.get("interval","1day"))
    period = str(body.get("period","1y"))
    days = {"1d":1,"1m":31,"6m":183,"1y":365,"5y":1826,"10y":3652}
    valid = {"1min","5min","15min","30min","45min","1h","2h","4h","8h","1day","1week","1month"}
    if not symbol:
        raise HTTPException(400,"Select a symbol first.")
    if interval not in valid or period not in days:
        raise HTTPException(400,"Invalid interval or range.")
    end = datetime.utcnow().date()
    start = end-timedelta(days=days[period])
    params = {"symbol":symbol,"interval":interval,"start_date":str(start),"end_date":str(end),
              "outputsize":5000,"order":"ASC","apikey":api_key()}
    async with httpx.AsyncClient(timeout=40) as c:
        r = await c.get(BASE+"/time_series",params=params)
    d = r.json()
    if r.status_code!=200 or d.get("status")=="error" or not d.get("values"):
        raise HTTPException(502,d.get("message","No data returned. Check symbol, plan, history access and API credits."))
    df = tidy(pd.DataFrame(d["values"]).rename(columns={"datetime":"date"}))
    DATA = df
    REPORT = detect(df)
    counts = {}
    for p in REPORT:
        counts[p["pattern"]] = counts.get(p["pattern"],0)+1
    return {"symbol":symbol,"rows":len(df),"start":str(df.iloc[0].date),"end":str(df.iloc[-1].date),
            "patterns":REPORT,"counts":counts,"note":"Historical data loaded. Similarity score is not a prediction."}

@app.post("/api/scan")
async def scan_csv(file:UploadFile=File(...)):
    global DATA,REPORT
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400,"Upload a CSV file.")
    try:
        DATA = tidy(pd.read_csv(io.BytesIO(await file.read())))
        REPORT = detect(DATA)
        counts = {}
        for p in REPORT:
            counts[p["pattern"]] = counts.get(p["pattern"],0)+1
        return {"rows":len(DATA),"start":str(DATA.iloc[0].date),"end":str(DATA.iloc[-1].date),
                "patterns":REPORT,"counts":counts}
    except Exception as e:
        raise HTTPException(400,str(e))

@app.get("/api/ranker")
def ranker():
    if DATA is None:
        raise HTTPException(400,"Load market data or scan a CSV first.")
    return make_ranker(DATA)

@app.get("/api/signals")
def paper_signals():
    if DATA is None:
        raise HTTPException(400,"Load market data or scan a CSV first.")
    result = make_ranker(DATA)
    return {"candidates":result["latest_confirmed_candidates"],
            "notice":"Candidate signals are for paper research only. No broker orders are placed."}

@app.get("/api/report.pdf")
def report_pdf():
    if DATA is None:
        raise HTTPException(400,"Load market data or scan a CSV first.")
    b = io.BytesIO()
    doc = SimpleDocTemplate(b,pagesize=A4)
    st = getSampleStyleSheet()
    story = [Paragraph("AI HUNTER LAB — Pattern Research Report",st["Title"]),Spacer(1,10),
             Paragraph(f"Candles: {len(DATA)} | {DATA.iloc[0].date} to {DATA.iloc[-1].date}",st["Normal"]),Spacer(1,12)]
    rows = [["Pattern","Date","Score","Note"]]
    rows += [[p["pattern"],p["date"],str(p["match_score"])+"%",p["detail"]] for p in REPORT[:120]]
    if len(rows)==1:
        rows.append(["No patterns","","",""])
    t = Table(rows,repeatRows=1,colWidths=[110,85,50,245])
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#233653")),
      ("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.grey),
      ("FONTSIZE",(0,0),(-1,-1),7),("VALIGN",(0,0),(-1,-1),"TOP")]))
    story += [t,Spacer(1,12),Paragraph("Educational historical research only. Match scores are rule-based similarity scores, not probabilities, forecasts, trading signals or guarantees. Market coverage and historical depth depend on the data provider and subscription.",st["BodyText"])]
    doc.build(story)
    b.seek(0)
    return StreamingResponse(b,media_type="application/pdf",
        headers={"Content-Disposition":"attachment; filename=ai_hunter_pattern_report.pdf"})
