"""Turn raw candles into one table of features and labels (one row per coin per day).

Every feature on day t uses only information available at the close of day t.
The label on day t is 1 if the close on day t+1 is higher than the close on day t.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402


def load_prices(data_dir):
    prices = {}
    for symbol in config.COINS:
        path = data_dir / f"{symbol}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run: python src/download_data.py")
        df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
        prices[symbol] = df
    return prices


def load_fear_greed(data_dir):
    path = data_dir / "fear_greed.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python src/download_data.py")
    return pd.read_csv(path, parse_dates=["date"]).set_index("date")["value"].sort_index()


def coin_features(df, fear_greed):
    close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]
    out = pd.DataFrame(index=df.index)

    # momentum
    for n in (1, 5, 10, 30):
        out[f"mom_{n}"] = close.pct_change(n)

    # 14-day VWAP and the distance of the close from it
    typical = (high + low + close) / 3
    vwap = (typical * volume).rolling(14).sum() / volume.rolling(14).sum()
    out["vwap_gap"] = close / vwap - 1

    # Money Flow Index, 14 days
    money_flow = typical * volume
    up = money_flow.where(typical > typical.shift(1), 0.0).rolling(14).sum()
    down = money_flow.where(typical < typical.shift(1), 0.0).rolling(14).sum()
    out["mfi_14"] = 100 - 100 / (1 + up / down)

    # volume and volatility
    out["vol_ratio"] = np.log(volume / volume.rolling(20).mean())
    out["volatility_14"] = close.pct_change().rolling(14).std()

    # market mood (value for day t is published at the start of day t)
    fg = fear_greed.reindex(df.index).ffill(limit=3)
    out["fear_greed"] = fg
    out["fear_greed_chg7"] = fg - fg.shift(7)

    # label and the next-day return (used only for the label and the backtest)
    out["next_ret"] = close.shift(-1) / close - 1
    out["target"] = np.where(out["next_ret"].isna(), np.nan, (out["next_ret"] > 0).astype(float))
    return out.replace([np.inf, -np.inf], np.nan)


def build_panel(data_dir):
    """Return (modeling_table, summary_table)."""
    prices = load_prices(data_dir)
    fear_greed = load_fear_greed(data_dir)
    frames, summary = [], []
    for symbol, name in config.COINS.items():
        raw = prices[symbol]
        raw = raw[(raw["close"] > 0) & raw["close"].notna()]
        feats = coin_features(raw, fear_greed)
        feats["coin"] = name
        frames.append(feats.reset_index())
        usable = feats.dropna(subset=config.FEATURES + ["target"])
        summary.append({
            "coin": name,
            "first_date": raw.index.min().date(),
            "last_date": raw.index.max().date(),
            "raw_rows": len(raw),
            "usable_rows": len(usable),
            "share_up_days": round(float(usable["target"].mean()), 4),
        })
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.dropna(subset=config.FEATURES + ["target"]).reset_index(drop=True)
    return panel, pd.DataFrame(summary)
