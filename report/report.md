# Can a Model Predict Tomorrow's Crypto Close?

Sebastian Sunol (ss4924), FIN 410-001, Project 2 report

## 1. Question

Traders use indicators and market mood to decide when to buy. I wanted to know if a model could use the same signals to predict whether a coin will close higher tomorrow. My goal was an AUC of 0.55 or higher. An AUC of 0.50 is the same as a coin flip.

## 2. Data

I used daily prices and volume for 10 large coins (BTC, ETH, BNB, SOL, XRP, ADA, DOGE, LTC, LINK, AVAX) from Yahoo Finance, and the Crypto Fear & Greed Index. The dates are 2021-01-01 to 2026-11-30. That gives 21,290 rows, where one row is one coin on one day.

## 3. Method

- **Signals (10):** price change over 1, 5, 10 and 30 days, distance from the 14-day VWAP, Money Flow Index, volume compared with the recent normal, volatility, and the Fear & Greed score and its 7-day change.
- **What I predict:** 1 if tomorrow's close is higher than today's, otherwise 0.
- **Split:** I trained on the oldest 80% of days (2021-01-31 to 2025-09-28) and tested on the newest 20% (2025-09-30 to 2026-11-29). I did not shuffle the days, because shuffling would let the model see the future. I skipped one day between train and test.
- **Models:** logistic regression as a simple baseline, and a random forest. Settings are fixed and the seed is 42.
- **Backtest:** each day I put equal money in every coin the model expects to rise and keep the rest in cash, with a 0.1% cost per trade. I compared this with buying all 10 coins once and holding.

## 4. Results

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

![ROC curves](../results/figures/02_roc.png)

The best model was the random forest with an AUC of 0.509. That is only a little better than a coin flip and below my goal of 0.55. Accuracy was about 50%, and always guessing the more common answer would have scored 53.3%.

![Backtest](../results/figures/03_backtest.png)

In the backtest, logistic regression made -64.52% and buy and hold made -63.51%, so neither strategy beat buying and holding. The whole crypto market fell during the test period, which is why every line lost money.

## 5. What worked and what did not

I did not reach my goal. The signals did not predict tomorrow's direction well in the test period. I think this makes sense: these indicators are public, so many traders already use them, and daily crypto moves are mostly noise. The ten coins also tend to move together, so I have fewer independent examples than the row count suggests. What did work is the setup. The split is in time order with no peeking, the settings are fixed, and one command (`python run_all.py`) re-runs everything and gives the same numbers.

## 6. What I learned about working with an AI coding agent

I used an AI coding agent for the code. It was fast, but it could not download the data in its own environment, so it first tested the code on fake random prices. On random prices the AUC came out close to 0.50, which is what should happen and shows the code does not use future information. I downloaded the real data and ran the project myself, and the results here come from my run. I learned to ask clearly for repeatability (fixed seeds, relative paths, one command) and to check the important parts myself: the split is in time order, and no signal uses tomorrow's price.

## 7. Limits

I tested one period of 426 days, and it was a falling market. The backtest assumes a flat 0.1% cost and trading at the daily close. The coins I picked are large ones that exist today. I did not use social media data, which was a stretch goal in my proposal. This is a class project, not trading advice.
