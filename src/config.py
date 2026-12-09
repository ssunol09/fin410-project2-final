"""Settings used by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"

SEED = 42  # every random choice uses this number

# Yahoo Finance ticker -> short name
COINS = {
    "BTC-USD": "BTC", "ETH-USD": "ETH", "BNB-USD": "BNB", "SOL-USD": "SOL", "XRP-USD": "XRP",
    "ADA-USD": "ADA", "DOGE-USD": "DOGE", "LTC-USD": "LTC", "LINK-USD": "LINK", "AVAX-USD": "AVAX",
}

# Fixed dates, so a re-download covers the same days.
START = "2021-01-01"
END_EXCLUSIVE = "2026-12-01"  # the last candle is 2026-11-30

TEST_FRACTION = 0.20  # the newest 20% of days are the test set
PURGE_DAYS = 1        # one day left out between train and test

FEATURES = [
    "mom_1", "mom_5", "mom_10", "mom_30",  # price change over 1, 5, 10, 30 days
    "vwap_gap",         # close compared with the 14-day VWAP
    "mfi_14",           # Money Flow Index, 14 days
    "vol_ratio",        # today's volume compared with the 20-day average
    "volatility_14",    # how much the price moved day to day over 14 days
    "fear_greed",       # Fear & Greed Index (0-100)
    "fear_greed_chg7",  # change of the index over 7 days
]

# Model settings (fixed, no tuning)
LR_C = 1.0
RF_TREES = 200
RF_DEPTH = 5
RF_MIN_LEAF = 50

FEE = 0.001       # 0.1% cost each time a position changes (backtest)
THRESHOLD = 0.5   # buy a coin when the model says P(up) is above this
TARGET_AUC = 0.55 # goal from the proposal
