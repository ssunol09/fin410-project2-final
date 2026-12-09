"""Checks that the code runs from start to finish.

It makes FAKE random prices in a temporary folder (never in data/raw) and runs the pipeline on them.
The numbers it prints mean nothing. Real results come only from run_all.py on the real data.

    python tests/smoke_test.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402


def make_fake_data(folder):
    rng = np.random.default_rng(0)
    dates = pd.date_range(config.START, "2026-11-30", freq="D")
    for symbol in config.COINS:
        close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.035, len(dates))))
        pd.DataFrame({"date": dates, "open": close, "high": close * 1.01, "low": close * 0.99,
                      "close": close, "volume": rng.uniform(1e6, 5e6, len(dates))}
                     ).to_csv(folder / f"{symbol}.csv", index=False)
    pd.DataFrame({"date": dates, "value": rng.integers(5, 95, len(dates))}).to_csv(
        folder / "fear_greed.csv", index=False)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "data").mkdir()
        make_fake_data(tmp / "data")
        subprocess.run([sys.executable, str(ROOT / "run_all.py"), "--data-dir", str(tmp / "data"),
                        "--results-dir", str(tmp / "results")], check=True)
        for name in ["metrics.json", "results_table.md", "backtest_summary.csv"]:
            assert (tmp / "results" / name).exists(), f"missing {name}"
        print("\nSMOKE TEST PASSED (fake data, numbers mean nothing).")
