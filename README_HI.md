# AI Discovery Lab — Integrated project

Yeh ek integrated web application hai; alag-alag demo files nahi.

## Features
- Mobile/desktop web dashboard
- Historical CSV upload
- Optional Twelve Data historical data API integration
- Pattern discovery with 70% discovery / 30% later unseen-period check
- Historical MA / RSI / momentum simulation
- Virtual-only paper portfolio
- CSV report export
- Docker deployment setup

## Important limitations
- Research and paper simulation only. No broker connection, no live orders, no real-money execution.
- Research engine abhi transparent rule-based hypothesis scanner hai, autonomous general-purpose AI model nahi.
- No TradingView account connection. TradingView chart/data access is not automatically provided by a normal website API key. Data provider symbol coverage and API limits depend on the provider.
- Demo data is not bundled; upload your own historical CSV or configure Twelve Data.
- Backtests omit costs, slippage, spreads, taxes and execution effects. They are not investment advice or profit predictions.

## Run locally
1. Install Python 3.11+
2. In this folder run:
   `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and add your Twelve Data API key if using provider data.
4. Load environment variables, then run:
   `uvicorn app.main:app --host 0.0.0.0 --port 8000`
5. Open `http://localhost:8000`

## Hosting
The project includes a Dockerfile and `render.yaml` for a Docker-capable hosting service.
1. Create a private Git repository and upload this project.
2. Create a new Web Service from that repository on your chosen host.
3. Set `TWELVE_DATA_API_KEY` in the host's private Environment Variables panel.
4. Deploy. The host will build the Docker image and serve the website.
5. Never paste API keys into chat, source code, or the public repository.

## API key
The app's historical fetch endpoint expects a Twelve Data API key. Obtain it directly from the provider and check its current plan, market coverage, terms and quotas before use. The application still works with CSV uploads without that key.

## CSV format
Required headers: `Date,Close`
Example:
`2025-01-01,2650.25`
`2025-01-02,2662.10`

## Reset
The paper portfolio is stored in server memory and resets if the service restarts. This is a prototype deployment configuration; persistent multi-user accounts/database are not included.
