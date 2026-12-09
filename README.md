# Crypto Next-Day Predictor

FIN 410-001 Data Mining and Machine Learning in Finance (NJIT), Project 2 final submission.

**Team:** Sebastian Sunol (ss4924@njit.edu). I did this project alone.

## The problem

Traders look at price moves, volume and market mood to decide when to buy. I wanted to see if a model can use the same information to guess whether a coin will close higher tomorrow than today. My goal was an AUC of 0.55 or higher (0.50 is the same as flipping a coin).

## The data

| | Prices and volume | Market mood |
|---|---|---|
| Source | Yahoo Finance daily data, through the `yfinance` package: https://finance.yahoo.com | Crypto Fear & Greed Index: https://alternative.me/crypto/fear-and-greed-index/ |
| What | 10 coins: BTC, ETH, BNB, SOL, XRP, ADA, DOGE, LTC, LINK, AVAX | One score from 0 to 100 per day |
| Dates | 2021-01-01 to 2026-11-30 | same |
| Size | about 21,000 rows (one coin on one day). Exact counts are in `results/data_summary.csv` | about 2,160 days |
| License | Yahoo data is for personal and school use | Free to use with credit to alternative.me |

The downloaded files are saved in `data/raw/` so the project runs without internet. They are only here so the course can repeat my results. `python run_all.py --refresh` downloads them again.

## What I did

1. For each coin and day I calculated 10 signals: price change over 1, 5, 10 and 30 days, distance from the 14-day VWAP, Money Flow Index, volume compared with normal, volatility, and the Fear & Greed score and its 7-day change.
2. The answer to predict is 1 if tomorrow's close is higher than today's, and 0 if not.
3. I split the data by time. The oldest 80% of days are for training and the newest 20% are for testing. Nothing is shuffled, and I skip one day between them.
4. I trained two models with fixed settings: logistic regression and a random forest.
5. I measured accuracy and AUC on the test days.
6. I ran a simple backtest. Each day I put equal money in each coin the model expects to rise, keep the rest in cash, and pay a 0.1% fee on each trade. I compared that with buying all 10 coins once and holding.

## Results

Test period: 2025-09-30 to 2026-11-29 (426 days). Training period: 2021-01-31 to 2025-09-28.

| Model | Accuracy | AUC |
|---|---|---|
| Logistic regression | 0.504 | 0.505 |
| Random forest | 0.499 | 0.509 |
| Always guess the more common answer | 0.533 | 0.500 |

| Strategy | Total return % | Max drawdown % | Money invested % |
|---|---|---|---|
| Logistic regression | -64.52 | -66.68 | 52.5 |
| Random forest | -66.51 | -68.1 | 55.3 |
| Buy and hold | -63.51 | -68.37 | 100.0 |

The best model was the random forest, with an AUC of 0.509. This is only a little better than a coin flip (0.50) and below the goal of 0.55. The random forest did better than the simple logistic regression (0.509 vs 0.505).

In the backtest, the better strategy (Logistic regression) made -64.52%, while buying and holding made -63.51%. So the strategy was behind buy and hold.

More outputs are in `results/` (tables and `results/figures/`).

## How to run it (from a fresh clone)

Python 3.11 was used.

```bash
git clone <repository URL>
cd <repository folder>
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py                # takes about 1 minute
```

This one command reads the data, trains and tests the models, runs the backtest, saves everything in `results/`. You do not need to edit any code. The results table above is copied from `results/results_table.md`.

The random seed is 42 everywhere, all paths are relative, and no API keys are needed. `python tests/smoke_test.py` runs the code on fake data to check that it works (those numbers mean nothing).

## Files

- `run_all.py`: the one command that runs everything
- `src/`: the code (download, signals, models, backtest, figures)
- `data/raw/`: the downloaded data
- `results/`: saved numbers and figures
- `report/report.md`: my written report
- `slides/`: the final presentation
- `ai_log/ai_log.md`: the AI-assistance log
- `REFERENCES.md`: sources
