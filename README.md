# Ranbir
News and Volume-based Pine Script indicator for TradingView detects trading signals using news events combined with volume spikes and price-volume analysis.

## AI Trading Copilot Backend

`backend/` contains the RANBIR AI Trading Copilot backend: a regime-aware,
multi-engine architecture (trend / structure / volume / momentum / smart
money / regime quant engines, an ML confirmation layer, risk and decision
engines) exposed over FastAPI. See `backend/README.md` for architecture,
setup and API docs.

## Copilot UI

`frontend/index.html` is a standalone HTML/CSS/JS dashboard — candlestick
chart, BUY/SELL/WAIT/NO_TRADE signal with confidence and trade plan, and a
7-engine breakdown. It runs out of the box on synthetic data (open the file
in a browser, no build step), or point it at a running `backend/` instance
via the "Live API" toggle for the real engines and a trained ML model.
