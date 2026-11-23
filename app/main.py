import io, os, math
from datetime import datetime
from typing import Optional
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

app = FastAPI(title="AI HUNTER LAB", version="3.0.0")
DATA = None
LAST_REPORT = []

def clean_data(df):
    df.columns = [str(c).strip().lower() for c in df.columns]
    aliases = {"timestamp":"date","datetime":"date","time":"date",
               "o":"open","h":"high","l":"low","c":"close","vol":"volume"}
    df = df.rename(columns=aliases)
    required = ["open","high","low","close"]
    if not all(c in df.columns for c in required):
        raise ValueError("CSV mein Date, Open, High, Low, Close columns zaroori hain.")
    if "date" not in df.columns:
        df["date"] = range(1, len(df)+1)
    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=required).copy()
    df = df[(df["high"] >= df["low"]) & (df["close"] > 0)]
    df = df.reset_index(drop=True)
    if len(df) < 20:
        raise ValueError("Kam se kam 20 valid candles upload karein.")
    return df

def pivots(series, left=3, right=3, high=True):
    vals = series.tolist()
    out=[]
    for i in range(left, len(vals)-right):
        window=vals[i-left:i+right+1]
        if high and vals[i] == max(window):
            out.append((i, vals[i]))
        if not high and vals[i] == min(window):
            out.append((i, vals[i]))
    return out

def scan_patterns(df):
    highs=pivots(df.high, high=True)
    lows=pivots(df.low, high=False)
    found=[]
    def add(name, idx, detail, score):
        found.append({"pattern":name,"candle":int(idx),
                      "date":str(df.iloc[idx]["date"]),
                      "price":round(float(df.iloc[idx]["close"]),5),
                      "match_score":int(max(1,min(99,score))),
                      "detail":detail})
    # Double top / bottom from nearby swing points
    for (i,a),(j,b) in zip(highs, highs[1:]):
        if j-i >= 5 and abs(a-b)/max(a,b) < .025:
            add("Double Top", j, "Do swing highs lagbhag ek level par mile.", 85)
    for (i,a),(j,b) in zip(lows, lows[1:]):
        if j-i >= 5 and abs(a-b)/max(a,b) < .025:
            add("Double Bottom", j, "Do swing lows lagbhag ek level par mile.", 85)
    # Head and shoulders: three peaks, middle highest, shoulders similar
    for k in range(len(highs)-2):
        (i,a),(j,b),(m,c)=highs[k:k+3]
        if j-i>=3 and m-j>=3 and b>a*1.015 and b>c*1.015 and abs(a-c)/max(a,c)<.06:
            add("Head & Shoulders",m,"Teen swing highs: beech wala peak bada, shoulders kareeb.",82)
    # Inverse H&S
    for k in range(len(lows)-2):
        (i,a),(j,b),(m,c)=lows[k:k+3]
        if j-i>=3 and m-j>=3 and b<a*.985 and b<c*.985 and abs(a-c)/max(a,c)<.06:
            add("Inverse Head & Shoulders",m,"Teen swing lows: beech wala low gehra.",82)
    # Candlestick patterns
    for i in range(1,len(df)):
        o,h,l,c=[float(df.iloc[i][x]) for x in ("open","high","low","close")]
        po,pc=float(df.iloc[i-1].open),float(df.iloc[i-1].close)
        body=abs(c-o); rng=max(h-l,1e-9); lower=min(o,c)-l; upper=h-max(o,c)
        if body/rng < .12:
            add("Doji",i,"Open aur close ek doosre ke kareeb.",70)
        if c>o and pc<po and c>=po and o<=pc:
            add("Bullish Engulfing",i,"Current green body pichhli red body ko cover karta hai.",75)
        if c<o and pc>po and o>=pc and c<=po:
            add("Bearish Engulfing",i,"Current red body pichhli green body ko cover karta hai.",75)
        if lower > body*2 and upper < max(body,1e-9)*.7:
            add("Hammer-like Candle",i,"Lambi lower wick aur chhota real body.",68)
        if upper > body*2 and lower < max(body,1e-9)*.7:
            add("Shooting-star-like Candle",i,"Lambi upper wick aur chhota real body.",68)
    # Local support/resistance clusters
    for label, pts in (("Resistance Zone",highs),("Support Zone",lows)):
        buckets={}
        for idx,p in pts:
            key=round(p, -int(max(0, math.floor(math.log10(abs(p) or 1))-1)))
            buckets.setdefault(key,[]).append(idx)
        for level, ids in buckets.items():
            if len(ids)>=3:
                add(label,ids[-1],f"Milte-julte price zone par {len(ids)} swing points.",72)
    found.sort(key=lambda x:x["candle"])
    return found[-250:]

@app.get("/", response_class=HTMLResponse)
def home():
    path=os.path.join(os.path.dirname(__file__),"static","index.html")
    if os.path.exists(path):
        return open(path,encoding="utf-8").read()
    return HTMLResponse("<h1>AI HUNTER LAB</h1><p>index.html missing</p>",status_code=500)

@app.get("/api/status")
def status():
    return {"status":"online","version":"3.0.0","mode":"educational pattern research only",
            "rows":0 if DATA is None else len(DATA)}

@app.post("/api/scan")
async def scan(file: UploadFile = File(...)):
    global DATA, LAST_REPORT
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400,"Please upload CSV file.")
    try:
        raw=await file.read()
        df=clean_data(pd.read_csv(io.BytesIO(raw)))
        DATA=df
        LAST_REPORT=scan_patterns(df)
        counts={}
        for x in LAST_REPORT: counts[x["pattern"]]=counts.get(x["pattern"],0)+1
        return {"rows":len(df),"start":str(df.iloc[0]["date"]),"end":str(df.iloc[-1]["date"]),
                "patterns":LAST_REPORT,"counts":counts,
                "note":"Pattern match score is not a probability or future-performance estimate."}
    except Exception as e:
        raise HTTPException(400,str(e))

@app.get("/api/report.pdf")
def pdf_report():
    if DATA is None:
        raise HTTPException(400,"Pehle CSV scan karein.")
    buff=io.BytesIO()
    doc=SimpleDocTemplate(buff,pagesize=A4)
    styles=getSampleStyleSheet()
    story=[Paragraph("AI HUNTER LAB — Pattern Research Report",styles["Title"]),
           Spacer(1,10),
           Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",styles["Normal"]),
           Paragraph(f"Rows scanned: {len(DATA)} | From {DATA.iloc[0]['date']} to {DATA.iloc[-1]['date']}",styles["Normal"]),
           Spacer(1,12),
           Paragraph("Detected patterns",styles["Heading2"])]
    rows=[["Pattern","Date","Match score","Description"]]
    for x in LAST_REPORT[:100]:
        rows.append([x["pattern"],x["date"],str(x["match_score"])+"%",x["detail"]])
    if len(rows)==1: rows.append(["No patterns detected","","",""])
    t=Table(rows,repeatRows=1,colWidths=[105,75,65,245])
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#233653")),
                           ("TEXTCOLOR",(0,0),(-1,0),colors.white),
                           ("GRID",(0,0),(-1,-1),.4,colors.grey),
                           ("FONTSIZE",(0,0),(-1,-1),7),
                           ("VALIGN",(0,0),(-1,-1),"TOP"),
                           ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.whitesmoke])]))
    story += [t,Spacer(1,12),Paragraph("Important: Historical chart-pattern matching is educational research. Match score is a rule-based similarity score, not a probability, forecast, trading signal, or guarantee. Data quality and market coverage depend on the uploaded CSV source.",styles["BodyText"])]
    doc.build(story)
    buff.seek(0)
    return StreamingResponse(buff,media_type="application/pdf",
        headers={"Content-Disposition":"attachment; filename=ai_hunter_pattern_report.pdf"})
