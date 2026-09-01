# RANBIR AI Trading Copilot — Backend

A regime-aware, multi-engine AI trading copilot backend. This is **Version 1
(deterministic quant core) + the ML confirmation layer**, matching the
project roadmap: get the quant engine right and usable first, then let
machine-learning models improve on top of real backtest / paper-trading data.

Design principle: the system's job is not to emit a signal on every candle —
it's to **reject bad setups** and only speak up for the highest-probability
ones. Every `/analyze` call can legitimately answer `NO_TRADE`.

## Architecture

`app/copilot.py::RanbirCopilot` is the single named entrypoint that wires
every engine together — `analyze()`, `market_regime()`, `train()`, and
`backtest()`. `main.py`'s routes are thin wrappers around it, so any other
caller (a script, a CLI, a notebook) can use the exact same class instead of
going through HTTP.

```
MARKET DATA (data/market_data.py, data/sentiment.py)
        |
QUANT ENGINES (engines/trend, structure, volume, momentum, smart_money, regime)
        |
ENSEMBLE (engines/ensemble.py)
   - weighted vote across the quant engines -> quant bias + confidence
   - ML CONFIRMATION LAYER (engines/ml_engine.py) blends in / penalizes disagreement
   - HARD FILTERS: ranging market, counter-regime, thin volume, price on top
     of a structure level -> can only discount confidence, never invent a bias
   - sentiment nudge (small, capped)
        |
RISK ENGINE (engines/risk.py)
   - ATR + structure based stop loss, multi-target take profit, position size
   - manage_open_trade(): breakeven / ATR trailing / partial-book state machine
        |
DECISION ENGINE (engines/decision.py)
   - BUY / SELL / WAIT / NO_TRADE, tiered A+ / B / NO_TRADE
        |
COPILOT ENTRYPOINT (copilot.py::RanbirCopilot)
        |
FASTAPI (main.py)
```

Each quant engine returns a `(bias, score 0-100, details)` triple
(`app/types.py::EngineResult`) so the ensemble math is uniform across all of
them:

| Engine | File | Signal |
|---|---|---|
| Trend | `engines/trend.py` | EMA20/50/200 stack + VWAP + ADX strength |
| Structure | `engines/structure.py` | HH/HL/LH/LL swings, BOS, CHoCH |
| Volume | `engines/volume.py` | Relative volume, spikes, buy/sell pressure |
| Momentum | `engines/momentum.py` | RSI, MACD histogram, ROC |
| Smart Money | `engines/smart_money.py` | Liquidity sweeps, FVGs, order blocks |
| Regime | `engines/regime.py` | TRENDING_UP/DOWN, RANGING, HIGH_VOLATILITY, BREAKOUT |
| ML Confidence | `engines/ml_engine.py` | Trained classifier's P(up)/P(down)/P(neutral) |

Ensemble weights, thresholds and risk parameters all live in one place:
`app/config.py`.

## Run it

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Train the ML confirmation model (synthetic data by default; see below)
python -m app.training.train_model --symbols BTCUSDT ETHUSDT --bars 4000

# 2. Run tests
python -m unittest discover -s tests -v

# 3. Serve
uvicorn app.main:app --reload
```

## API

- `GET /health`
- `GET /analyze/{symbol}?timeframe=5m&bars=300&account_equity=100000` — full
  decision-engine output: action, tier, confidence, per-engine breakdown, ML
  confirmation, trade plan (entry/SL/targets/position size).
- `GET /regime/{symbol}` — just the market regime read.
- `POST /train?symbols=BTCUSDT&symbols=ETHUSDT&bars=4000&horizon=6` —
  (re)trains and hot-swaps the ML model.
- `POST /backtest/{symbol}?bars=1500&tiers=A%2B&max_hold_bars=30` — simple
  walk-forward backtest (win rate, profit factor, drawdown, Sharpe).

## Data

`data/market_data.py` defines a small `MarketDataProvider` interface with two
implementations: `CSVMarketDataProvider` (real historical OHLCV) and
`SyntheticMarketDataProvider` (regime-switching random walk, used by default
since no live feed/API key is configured here). **Swap
`get_default_provider()` for a real exchange/broker feed before trusting any
output for real capital** — every engine downstream is agnostic to where the
bars came from.

`data/sentiment.py` reads the repo's `BTC_ETH_SENTIMENT.csv`
(`timestamp,BTC_sentiment,ETH_sentiment`, scores in `[-1, 1]`) and contributes
a small, capped nudge to the final confidence score — never a hard veto.

## ML model

`app/training/dataset.py` is the single source of truth for feature
engineering, shared by both training (`app/training/train_model.py`) and live
inference (`engines/ml_engine.py`), so they can't drift apart. Labels are the
forward N-bar return, thresholded into up/down/neutral (`build_labels`).
Training uses a **time-ordered split**, not a random shuffle, so reported
metrics approximate walk-forward performance rather than leaking future bars
into the training set.

The model shipped by training on synthetic data is a pipeline smoke test,
**not a trading-ready model** — its accuracy on a random walk is close to
chance by construction. Point `SyntheticMarketDataProvider` calls in
`train_model.py` at a `CSVMarketDataProvider` over real historical OHLCV
before drawing any conclusions from `/train`'s validation report.

## What's intentionally NOT here yet (see project roadmap)

- Multi-timeframe confirmation (15m direction -> 5m structure -> 1m entry)
- News-sentiment as a full NLP pipeline (currently a static CSV lookup)
- Live broker/exchange execution and continuous trade-management polling
- Walk-forward / out-of-sample testing harness beyond the single-split backtester
- Frontend dashboard (chart panel, AI signal panel, trade panel)

These are the natural Version 2+ additions once the quant core here has been
validated against real historical data.
