"""Minimal walk-forward backtester for the Decision Engine.

Deliberately simple: replay history bar-by-bar, only ever look at data up to
the current bar (no look-ahead), open at most one position at a time, and
resolve each trade against subsequent bars' highs/lows. This is meant to
validate the signal pipeline end-to-end and produce a first read on
win-rate/profit-factor -- not to replace a proper historical/out-of-sample/
walk-forward study before anything goes near live capital.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.engines.decision import decide
from app.types import Action

WARMUP_BARS = 210  # enough history for EMA200 / ADX / ATR to stabilize


def run_backtest(
    df: pd.DataFrame,
    symbol: str,
    tiers_traded: tuple[str, ...] = ("A+",),
    max_hold_bars: int = 30,
    step: int = 1,
    account_equity: float = 100_000.0,
) -> dict:
    if len(df) <= WARMUP_BARS + max_hold_bars:
        raise ValueError("Not enough bars for a meaningful backtest; increase --bars.")

    trades = []
    i = WARMUP_BARS
    n = len(df)

    while i < n - max_hold_bars:
        window = df.iloc[: i + 1]
        result = decide(window, symbol, account_equity)

        if result["action"] in (Action.BUY, Action.SELL) and result["tier"].value in tiers_traded:
            plan = result["trade_plan"]
            entry, stop_loss, target = plan["entry"], plan["stop_loss"], plan["targets"][0]
            is_long = result["action"] == Action.BUY

            outcome = "TIMEOUT"
            exit_price = float(df["close"].iloc[min(i + max_hold_bars, n - 1)])
            exit_bar = min(i + max_hold_bars, n - 1)
            for j in range(i + 1, min(i + 1 + max_hold_bars, n)):
                bar = df.iloc[j]
                hit_stop = bar["low"] <= stop_loss if is_long else bar["high"] >= stop_loss
                hit_target = bar["high"] >= target if is_long else bar["low"] <= target
                # Conservative: if both could have triggered intrabar, assume the stop hit first.
                if hit_stop:
                    outcome, exit_price, exit_bar = "STOP", stop_loss, j
                    break
                if hit_target:
                    outcome, exit_price, exit_bar = "TARGET", target, j
                    break

            r_multiple = (exit_price - entry) / (entry - stop_loss) if is_long else (entry - exit_price) / (stop_loss - entry)
            pnl = r_multiple * plan["risk_amount"]

            trades.append(
                {
                    "entry_bar": i,
                    "exit_bar": exit_bar,
                    "action": result["action"].value,
                    "tier": result["tier"].value,
                    "confidence": result["confidence"],
                    "entry": entry,
                    "stop_loss": stop_loss,
                    "target": target,
                    "outcome": outcome,
                    "r_multiple": round(r_multiple, 3),
                    "pnl": round(pnl, 2),
                }
            )
            i = exit_bar + 1  # no overlapping trades
        else:
            i += step

    return _summarize(trades, account_equity)


def _summarize(trades: list[dict], starting_equity: float) -> dict:
    if not trades:
        return {"trade_count": 0, "message": "No qualifying signals in this window."}

    pnl_series = np.array([t["pnl"] for t in trades])
    wins = pnl_series[pnl_series > 0]
    losses = pnl_series[pnl_series <= 0]

    equity_curve = starting_equity + np.cumsum(pnl_series)
    running_max = np.maximum.accumulate(equity_curve)
    drawdowns = (equity_curve - running_max) / running_max
    max_drawdown_pct = float(drawdowns.min() * 100)

    returns = pnl_series / starting_equity
    sharpe = float(returns.mean() / returns.std() * np.sqrt(252)) if returns.std() > 0 else 0.0

    return {
        "trade_count": len(trades),
        "win_rate_pct": round(float(len(wins) / len(trades) * 100), 2),
        "profit_factor": round(float(wins.sum() / abs(losses.sum())), 3) if losses.sum() != 0 else float("inf"),
        "total_pnl": round(float(pnl_series.sum()), 2),
        "avg_r_multiple": round(float(np.mean([t["r_multiple"] for t in trades])), 3),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "sharpe_approx": round(sharpe, 3),
        "final_equity": round(float(equity_curve[-1]), 2),
        "trades": trades,
    }
