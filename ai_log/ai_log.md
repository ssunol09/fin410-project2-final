# AI agent log

**Tool:** Claude (Anthropic), used as a coding and writing assistant.

**How the work was split**
- **Me:** chose the project idea and scope, directed the agent, ran the code on my own computer with real data, and reviewed the results and the written work.
- **Claude:** drafted the code, README slides, and report at my direction, and tested the code on fake data.

## Workflow

| Stage | What I asked for | What the agent produced | What I did |
|---|---|---|---|
| Proposal (Oct 22) | A simple, explainable project idea about predicting crypto prices using trading signals; which coins and which indicators to use; a plan for testing the indicators | A 6-slide proposal deck with speaker notes and a plain-language explanation of the plan | Chose the idea and the coins, presented the proposal |
| Build (Dec 5) | A complete, repeatable repository that meets the Project 2 requirements, kept as simple as possible so I could use as example to create | Data download script, signal calculations, time-ordered train/test split, logistic regression and random forest, backtest, figures, `run_all.py`, smoke test | Downloaded the real data and ran `python run_all.py` on my computer; the results in this repository come from that run of code|
| Review and polish (Dec 8) | Draft with clearer ideas for the slides with speaker notes, a references page, and a plain-language walkthrough of the whole project so I can explain it | Redesigned slide draft, `REFERENCES.md`, study guide | Checked that numbers matched across the README, report, slides and saved results; uploaded the repository to GitHub |

## Prompts I gave Claude (condensed)

**Proposal stage (Oct 22)**
1. I shared the Project 2 assignment and asked for a very simple, explainable project that would fit the class and could be shared publicly.
2. I told Claude my name and UCID and that I was working alone.
3. I asked for a plain-language explanation of the whole plan so I could present it in class.
4. I asked which coins to use and how we would test the indicators.

**Final submission stage (Dec 8)**
5. I shared the final submission instructions and asked Claude to help me prepare a complete draft of everything i needed in the repository that meets the instructions.
6. I asked for a simpler version with easy wording to better understand.
7. I asked for step-by-step instructions to run it and put it on GitHub, and I followed them myself.
8. I asked for options to improve my slides, a references page, and a walkthrough of the whole project so I can easierly explain it.

## What I did
- Downloaded the real data and ran `python run_all.py` myself. The results in the repo come from my run.
- Checked the numbers in the README, report and slides against `results/metrics.json`.
- Fixed setup problems by hand: a terminal permission error, running an old copy of the project, and a GitHub upload that put the files in a nested folder.
- Edited the README and report text.

## How the results were checked
- The agent could not reach Yahoo Finance or the Fear & Greed API from its own environment, so it first tested the whole pipeline on **fake random prices**. The AUC came out near 0.50, as it should, which shows the code does not use future information.
- The agent ran the full pipeline twice on identical inputs and confirmed the output files were identical (fixed seed 42, relative paths, pinned package versions).
- I ran the download and `python run_all.py` on my own computer with real data. Every number in the README, report and slides matches `results/metrics.json`.

## Decisions I made
- Keep the scope small and the method standard: 10 large coins, 10 well-known indicators, two models with fixed settings (no tuning on the test data).
- Split by time, with no shuffling and one skipped day between train and test, to avoid data leakage.
- Report the result as it came out: the AUC of about 0.51 is below my 0.55 goal, and I kept that in the report rather than changing the setup.

## Limits of the AI's work
- It could not download the real data itself; that step and the final run were mine.
- It used standard default settings rather than searching for the best-looking ones, on purpose.
- Its explanations and code were checked against the saved results, but the project is a class exercise, not trading advice.

## What I learned
Clear requirements (fixed seeds, relative paths, one command, pinned versions) made the project repeatable. The checks that matter, like splitting by time and not using tomorrow's price, need to be understood and confirmed by the person directing the work.
