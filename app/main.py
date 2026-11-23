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

app = FastAPI(title="AI HUNTER LAB", version="3.1.0")
DATA = None
REPORT = []
BASE = "https://api.twelvedata.com"

def tidy(df):
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.rename(columns={"timestamp":"date","datetime":"date","time":"date",
                            "o":"open","h":"high","l":"low","c":"close"})
    if not all(c in df.columns for c in ["open","high","low","close"]):
        raise ValueError("OHLC columns required: Date, Open, High, Low, Close.")
    if "date" not in df: df["date"] = range(1,len(df)+1)
    for c in ["open","high","low","close"]: df[c] = pd.to_numeric(df[c],errors="coerce")
    df = df.dropna(subset=["open","high","low","close"])
    df = df[(df.high >= df.low) & (df.close > 0)].reset_index(drop=True)
    if len(df) < 20: raise ValueError("At least 20 valid candles are required.")
    return df

def swings(s, high=True):
    a=s.tolist(); out=[]
    for i in range(3,len(a)-3):
        w=a[i-3:i+4]
        if (high and a[i]==max(w)) or ((not high) and a[i]==min(w)): out.append((i,a[i]))
    return out

def detect(df):
    hi,lo=swings(df.high),swings(df.low,False); out=[]
    def add(name,i,note,score):
        out.append({"pattern":name,"candle":i,"date":str(df.iloc[i].date),
                    "match_score":score,"detail":note})
    for (i,a),(j,b) in zip(hi,hi[1:]):
        if j-i>=5 and abs(a-b)/max(abs(a),abs(b),1e-9)<.025: add("Double Top",j,"Two nearby swing highs.",85)
    for (i,a),(j,b) in zip(lo,lo[1:]):
        if j-i>=5 and abs(a-b)/max(abs(a),abs(b),1e-9)<.025: add("Double Bottom",j,"Two nearby swing lows.",85)
    for seq,name,inverse in [(hi,"Head & Shoulders",False),(lo,"Inverse Head & Shoulders",True)]:
        for k in range(len(seq)-2):
            (i,a),(j,b),(m,c)=seq[k:k+3]
            shoulders=abs(a-c)/max(abs(a),abs(c),1e-9)<.06
            middle=(b<a*.985 and b<c*.985) if inverse else (b>a*1.015 and b>c*1.015)
            if j-i>=3 and m-j>=3 and shoulders and middle: add(name,m,"Three swing points with a prominent middle peak/trough.",82)
    for i in range(1,len(df)):
        o,h,l,c=[float(df.iloc[i][x]) for x in ("open","high","low","close")]
        po,pc=float(df.iloc[i-1].open),float(df.iloc[i-1].close)
        body=abs(c-o); rng=max(h-l,1e-9); lower=min(o,c)-l; upper=h-max(o,c)
        if body/rng<.12: add("Doji",i,"Open and close are close together.",70)
        if c>o and pc<po and c>=po and o<=pc: add("Bullish Engulfing",i,"Current body covers previous bearish body.",75)
        if c<o and pc>po and o>=pc and c<=po: add("Bearish Engulfing",i,"Current body covers previous bullish body.",75)
        if lower>body*2 and upper<max(body,1e-9)*.7: add("Hammer-like Candle",i,"Long lower wick and small body.",68)
        if upper>body*2 and lower<max(body,1e-9)*.7: add("Shooting-star-like Candle",i,"Long upper wick and small body.",68)
    out.sort(key=lambda x:x["candle"])
    return out[-500:]

def api_key():
    k=os.getenv("TWELVE_DATA_API_KEY","").strip()
    if not k: raise HTTPException(503,"Set TWELVE_DATA_API_KEY in Render Environment Variables.")
    return k

@app.get("/",response_class=HTMLResponse)
def home():
    p=os.path.join(os.path.dirname(__file__),"static","index.html")
    if not os.path.exists(p): raise HTTPException(500,"app/static/index.html missing")
    return open(p,encoding="utf-8").read()

@app.get("/api/status")
def status():
    return {"status":"online","version":"3.1.0","api_key_configured":bool(os.getenv("TWELVE_DATA_API_KEY"))}

@app.get("/api/market/search")
async def search_symbol(q:str, market:str="All"):
    params={"symbol":q.strip(),"apikey":api_key()}
    if not q.strip(): raise HTTPException(400,"Enter a company name or symbol.")
    async with httpx.AsyncClient(timeout=25) as c: r=await c.get(BASE+"/symbol_search",params=params)
    d=r.json()
    if r.status_code!=200 or d.get("status")=="error": raise HTTPException(502,d.get("message","Symbol search unavailable."))
    results=[]
    for x in d.get("data",[])[:40]:
        typ=(str(x.get("instrument_type",""))+" "+str(x.get("type",""))).lower()
        sym=str(x.get("symbol","")).upper()
        if "crypto" in typ: cat="Crypto"
        elif "forex" in typ or ("/" in sym and len(sym.replace("/",""))==6): cat="Forex"
        elif "commod" in typ or sym.startswith("XAU"): cat="Commodities"
        elif "index" in typ: cat="Indices"
        elif "stock" in typ or "equity" in typ: cat="Stocks"
        else: cat="Other"
        results.append({"symbol":x.get("symbol",""),"name":x.get("instrument_name") or x.get("name") or "",
                        "exchange":x.get("exchange") or x.get("mic_code") or "",
                        "country":x.get("country") or "","category":cat})
    if market!="All":
        matching=[x for x in results if x["category"]==market]
        results=matching
    return {"results":results,"note":"Available symbols depend on provider coverage and subscription."}

@app.post("/api/market/load")
async def load_market(body:dict):
    global DATA,REPORT
    symbol=str(body.get("symbol","")).strip()
    interval=str(body.get("interval","1day"))
    period=str(body.get("period","1y"))
    days={"1d":1,"1m":31,"6m":183,"1y":365,"5y":1826,"10y":3652}
    valid={"1min","5min","15min","30min","45min","1h","2h","4h","8h","1day","1week","1month"}
    if not symbol: raise HTTPException(400,"Select a symbol first.")
    if interval not in valid or period not in days: raise HTTPException(400,"Invalid interval or range.")
    end=datetime.utcnow().date(); start=end-timedelta(days=days[period])
    params={"symbol":symbol,"interval":interval,"start_date":str(start),"end_date":str(end),
            "outputsize":5000,"order":"ASC","apikey":api_key()}
    async with httpx.AsyncClient(timeout=40) as c: r=await c.get(BASE+"/time_series",params=params)
    d=r.json()
    if r.status_code!=200 or d.get("status")=="error" or not d.get("values"):
        raise HTTPException(502,d.get("message","No data returned. Check symbol, plan, history access and API credits."))
    df=tidy(pd.DataFrame(d["values"]).rename(columns={"datetime":"date"}))
    DATA=df; REPORT=detect(df); counts={}
    for p in REPORT: counts[p["pattern"]]=counts.get(p["pattern"],0)+1
    return {"symbol":symbol,"rows":len(df),"start":str(df.iloc[0].date),"end":str(df.iloc[-1].date),
            "patterns":REPORT,"counts":counts,"note":"Historical data loaded. Similarity score is not a prediction."}

@app.post("/api/scan")
async def scan_csv(file:UploadFile=File(...)):
    global DATA,REPORT
    if not file.filename.lower().endswith(".csv"): raise HTTPException(400,"Upload a CSV file.")
    try:
        DATA=tidy(pd.read_csv(io.BytesIO(await file.read()))); REPORT=detect(DATA)
        counts={}
        for p in REPORT: counts[p["pattern"]]=counts.get(p["pattern"],0)+1
        return {"rows":len(DATA),"start":str(DATA.iloc[0].date),"end":str(DATA.iloc[-1].date),
                "patterns":REPORT,"counts":counts}
    except Exception as e: raise HTTPException(400,str(e))

@app.get("/api/report.pdf")
def report_pdf():
    if DATA is None: raise HTTPException(400,"Load market data or scan a CSV first.")
    b=io.BytesIO(); doc=SimpleDocTemplate(b,pagesize=A4); st=getSampleStyleSheet()
    story=[Paragraph("AI HUNTER LAB — Pattern Research Report",st["Title"]),Spacer(1,10),
           Paragraph(f"Candles: {len(DATA)} | {DATA.iloc[0].date} to {DATA.iloc[-1].date}",st["Normal"]),Spacer(1,12)]
    rows=[["Pattern","Date","Score","Note"]]
    rows += [[p["pattern"],p["date"],str(p["match_score"])+"%",p["detail"]] for p in REPORT[:120]]
    if len(rows)==1: rows.append(["No patterns","","",""])
    t=Table(rows,repeatRows=1,colWidths=[110,85,50,245])
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#233653")),
      ("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.grey),
      ("FONTSIZE",(0,0),(-1,-1),7),("VALIGN",(0,0),(-1,-1),"TOP")]))
    story += [t,Spacer(1,12),Paragraph("Educational historical research only. Match scores are rule-based similarity scores, not probabilities, forecasts, trading signals or guarantees. Market coverage and historical depth depend on the data provider and subscription.",st["BodyText"])]
    doc.build(story); b.seek(0)
    return StreamingResponse(b,media_type="application/pdf",headers={"Content-Disposition":"attachment; filename=ai_hunter_pattern_report.pdf"})
