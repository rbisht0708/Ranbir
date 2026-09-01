"""RANBIR AI Trading Copilot — backend API.

    uvicorn app.main:app --reload

Endpoints:
    GET  /health
    GET  /analyze/{symbol}      -> full decision-engine output (BUY/SELL/WAIT/NO_TRADE)
    GET  /regime/{symbol}       -> just the market regime read
    POST /train                 -> (re)train the ML confirmation model
    POST /backtest/{symbol}     -> walk-forward backtest over synthetic/CSV history

All routes are thin wrappers around `app.copilot.RanbirCopilot` — the single
entrypoint that wires every engine (trend/structure/volume/momentum/smart
money/regime/ML/risk/decision) together.
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.copilot import RanbirCopilot

app = FastAPI(
    title="RANBIR AI Trading Copilot",
    description="Regime-aware multi-engine AI trading copilot backend.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

copilot = RanbirCopilot()


@app.get("/health")
def health():
    return {"status": "ok", "ml_model_trained": copilot.is_ml_ready()}


@app.get("/analyze/{symbol}")
def analyze(
    symbol: str,
    timeframe: str = Query("5m", description="1m/3m/5m/15m/1h/1d"),
    bars: int = Query(300, ge=210, le=5000),
    account_equity: float = Query(100_000.0, gt=0),
):
    try:
        return copilot.analyze(symbol, timeframe=timeframe, bars=bars, account_equity=account_equity)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/regime/{symbol}")
def regime(symbol: str, timeframe: str = Query("5m"), bars: int = Query(300, ge=60, le=5000)):
    return copilot.market_regime(symbol, timeframe=timeframe, bars=bars)


@app.get("/ohlcv/{symbol}")
def ohlcv(symbol: str, timeframe: str = Query("5m"), bars: int = Query(300, ge=60, le=5000)):
    """Raw candles for the frontend chart (live-mode data source)."""
    return copilot.ohlcv(symbol, timeframe=timeframe, bars=bars)


@app.post("/train")
def train(
    symbols: list[str] = Query(default=["BTCUSDT", "ETHUSDT", "NIFTY50"]),
    bars: int = Query(4000, ge=500, le=20000),
    horizon: int = Query(6, ge=1, le=50),
):
    try:
        report = copilot.train(symbols, bars=bars, horizon=horizon)
        return {"status": "trained", "symbols": symbols, "validation_report": report}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/backtest/{symbol}")
def backtest(
    symbol: str,
    timeframe: str = Query("5m"),
    bars: int = Query(1500, ge=300, le=20000),
    tiers: list[str] = Query(default=["A+"]),
    max_hold_bars: int = Query(30, ge=1, le=500),
):
    try:
        return copilot.backtest(symbol, timeframe=timeframe, bars=bars, tiers_traded=tuple(tiers), max_hold_bars=max_hold_bars)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
