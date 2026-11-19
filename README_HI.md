# AI Hunter Lab — Strategy Research Upgrade

## Is package mein kya hai?
- 30+ research strategy/hypothesis definitions, 5 research groups
- CSV historical data upload (`Date`, `Close`; optional `Open`, `High`, `Low`, `Volume`)
- 20+ rule-based indicator/pattern scans (data availability ke hisaab se)
- Historical backtest, estimated costs, drawdown aur chronological holdout test
- Synthetic demo dataset; API key zaroori nahi
- Responsive dashboard

## Deploy
1. ZIP extract karke isi existing GitHub repository `ai-discovery-lab` mein files ko same paths par replace karein.
2. Render par existing `aihunterlab` service hi rakhein; nayi service na banayein.
3. Sab files commit hone ke baad latest commit deploy karein.
4. Health check: `/api/health`

## CSV
Minimum 80 daily rows recommended. Required: `Date`, `Close`. Optional: `Open`, `High`, `Low`, `Volume`.
Demo data synthetic hai, live market data nahi.

## Important
Ye educational historical research aur virtual simulation software hai. Ye broker se connect nahi hota, real orders place nahi karta, live feed guarantee nahi karta, aur profit guarantee nahi deta. Strategy labels rule-based hypotheses hain, autonomous trained AI nahi. Historical results future results ki guarantee nahi hain. Costs/slippage assumptions illustrative hain.
