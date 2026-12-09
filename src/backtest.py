"""A simple long-or-cash strategy, compared with buying and holding the same coins."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402


def _stats(daily_returns, label, invested_share):
    equity = (1 + daily_returns).cumprod()
    n_days = len(daily_returns)
    drawdown = equity / equity.cummax() - 1
    std = daily_returns.std()
    return {
        "strategy": label,
        "total_return_pct": round(float(equity.iloc[-1] - 1) * 100, 2),
        "annualized_return_pct": round(float(equity.iloc[-1] ** (365 / n_days) - 1) * 100, 2),
        "sharpe": round(float(daily_returns.mean() / std * np.sqrt(365)) if std > 0 else 0.0, 3),
        "max_drawdown_pct": round(float(drawdown.min()) * 100, 2),
        "share_of_capital_invested_pct": round(invested_share * 100, 1),
    }, equity


def run_backtest(test, proba, label, threshold=config.THRESHOLD, fee=config.FEE):
    """Each day, put 1/N of the money in every coin whose predicted P(up) is above the threshold.

    The rest stays in cash (return 0). Trading cost = fee x change in position.
    """
    df = test[["date", "coin", "next_ret"]].copy()
    df["signal"] = (proba > threshold).astype(float)
    signal = df.pivot(index="date", columns="coin", values="signal").fillna(0.0).sort_index()
    rets = df.pivot(index="date", columns="coin", values="next_ret").fillna(0.0).sort_index()
    n_coins = signal.shape[1]
    weights = signal / n_coins
    turnover = (weights - weights.shift(1).fillna(0.0)).abs().sum(axis=1)
    net = (weights * rets).sum(axis=1) - fee * turnover
    return _stats(net, label, float(weights.sum(axis=1).mean()))


def buy_and_hold(test):
    """Split the money equally across all coins on the first test day and never trade."""
    rets = (test.pivot(index="date", columns="coin", values="next_ret")
            .fillna(0.0).sort_index())
    value = (1 + rets).cumprod().mean(axis=1)
    daily = value.pct_change()
    daily.iloc[0] = value.iloc[0] - 1
    return _stats(daily, "Buy and hold (equal weight)", 1.0)
