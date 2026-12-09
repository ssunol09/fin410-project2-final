"""Download the raw data (run this once; the CSV files are then reused).

    python src/download_data.py

Sources (both free, no API key):
  * Yahoo Finance daily candles through the yfinance package
  * Crypto Fear & Greed Index from https://api.alternative.me/fng/
"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402


def download_prices(data_dir):
    import yfinance as yf

    data_dir.mkdir(parents=True, exist_ok=True)
    for symbol in config.COINS:
        df = yf.Ticker(symbol).history(
            start=config.START, end=config.END_EXCLUSIVE, interval="1d", auto_adjust=False
        )
        if df.empty:
            raise RuntimeError(f"No data came back for {symbol}. Check your internet and try again.")
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df.index = df.index.normalize()
        out = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        out.columns = ["open", "high", "low", "close", "volume"]
        out.index.name = "date"
        out.to_csv(data_dir / f"{symbol}.csv")
        print(f"{symbol}: {len(out)} rows, {out.index.min().date()} to {out.index.max().date()}")
        time.sleep(1)  # be polite to the server


def download_fear_greed(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    last_error = None
    for attempt in range(3):
        try:
            r = requests.get("https://api.alternative.me/fng/",
                             params={"limit": 0, "format": "json"}, timeout=30)
            r.raise_for_status()
            rows = r.json()["data"]
            break
        except Exception as e:  # network hiccup: wait and retry
            last_error = e
            time.sleep(3)
    else:
        raise RuntimeError(f"Could not download the Fear & Greed Index: {last_error}")

    fng = pd.DataFrame(rows)
    fng["date"] = pd.to_datetime(fng["timestamp"].astype(int), unit="s").dt.normalize()
    fng["value"] = fng["value"].astype(int)
    fng = fng[["date", "value"]].drop_duplicates("date").sort_values("date")
    fng = fng[fng["date"] < pd.Timestamp(config.END_EXCLUSIVE)]
    fng.to_csv(data_dir / "fear_greed.csv", index=False)
    print(f"fear_greed: {len(fng)} rows, {fng['date'].min().date()} to {fng['date'].max().date()}")


def download_all(data_dir=config.DATA_DIR):
    download_prices(data_dir)
    download_fear_greed(data_dir)


if __name__ == "__main__":
    download_all()
