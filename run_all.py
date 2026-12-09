"""Run the whole project with one command:  python run_all.py

Steps: get data -> make signals -> split in time order -> train 2 models -> test -> backtest
-> save the results and figures.
"""
import argparse
import json
import platform
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import backtest  # noqa: E402
import config  # noqa: E402
import features  # noqa: E402
import models  # noqa: E402
import narrative  # noqa: E402
import plots  # noqa: E402

def results_table(m):
    lines = [
        f"Test period: {m['test_start']} to {m['test_end']} ({m['n_test_days']} days). "
        f"Training period: {m['train_start']} to {m['train_end']}.",
        "",
        "| Model | Accuracy | AUC |", "|---|---|---|",
        f"| Logistic regression | {m['logistic']['accuracy']:.3f} | {m['logistic']['auc']:.3f} |",
        f"| Random forest | {m['random_forest']['accuracy']:.3f} | {m['random_forest']['auc']:.3f} |",
        f"| Always guess the more common answer | {m['majority_accuracy']:.3f} | 0.500 |",
        "",
        "| Strategy | Total return % | Max drawdown % | Money invested % |", "|---|---|---|---|",
    ]
    for r in m["backtest"]:
        lines.append(f"| {r['strategy']} | {r['total_return_pct']} | {r['max_drawdown_pct']} | "
                     f"{r['share_of_capital_invested_pct']} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="download the data again first")
    parser.add_argument("--data-dir", default=str(config.DATA_DIR))
    parser.add_argument("--results-dir", default=str(config.RESULTS_DIR))
    args = parser.parse_args()
    data_dir, out = Path(args.data_dir), Path(args.results_dir)
    is_default = out == config.RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    random.seed(config.SEED)
    np.random.seed(config.SEED)

    # 1. data (downloaded only if the files are missing)
    needed = [data_dir / f"{s}.csv" for s in config.COINS] + [data_dir / "fear_greed.csv"]
    if args.refresh or not all(p.exists() for p in needed):
        import download_data
        print("Downloading data ...")
        download_data.download_all(data_dir)

    # 2. signals and split
    panel, summary = features.build_panel(data_dir)
    summary.to_csv(out / "data_summary.csv", index=False)
    print(summary.to_string(index=False))
    train, test = models.split_by_date(panel)
    print(f"\nTrain rows: {len(train)} | Test rows: {len(test)}")

    # 3. train both models, score the test days once
    X_train, y_train = train[config.FEATURES].values, train["target"].values
    X_test, y_test = test[config.FEATURES].values, test["target"].values
    logistic = models.make_logistic().fit(X_train, y_train)
    forest = models.make_forest().fit(X_train, y_train)
    p_lr, p_rf = logistic.predict_proba(X_test)[:, 1], forest.predict_proba(X_test)[:, 1]
    share_up = float(y_test.mean())

    # 4. backtest
    bt_lr, eq_lr = backtest.run_backtest(test, p_lr, "Logistic regression")
    bt_rf, eq_rf = backtest.run_backtest(test, p_rf, "Random forest")
    bt_hold, eq_hold = backtest.buy_and_hold(test)

    # 5. save numbers and figures
    metrics = {
        "seed": config.SEED,
        "train_start": str(train["date"].min().date()), "train_end": str(train["date"].max().date()),
        "test_start": str(test["date"].min().date()), "test_end": str(test["date"].max().date()),
        "n_train_rows": int(len(train)), "n_test_rows": int(len(test)),
        "n_test_days": int(test["date"].nunique()),
        "majority_accuracy": round(max(share_up, 1 - share_up), 4),
        "logistic": models.score(y_test, p_lr), "random_forest": models.score(y_test, p_rf),
        "backtest": [bt_lr, bt_rf, bt_hold],
    }
    for row in metrics["backtest"]:
        if row["strategy"].startswith("Buy and hold"):
            row["strategy"] = "Buy and hold"
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(metrics["backtest"]).to_csv(out / "backtest_summary.csv", index=False)
    table = results_table(metrics)
    (out / "results_table.md").write_text(table)
    (out / "run_info.txt").write_text(
        f"python {platform.python_version()}\nnumpy {np.__version__}\npandas {pd.__version__}\n"
        f"scikit-learn {sklearn.__version__}\nseed {config.SEED}\n")

    fig = out / "figures"
    plots.prices(features.load_prices(data_dir), config.COINS, fig / "01_prices.png")
    f1, t1 = models.roc_points(y_test, p_lr)
    f2, t2 = models.roc_points(y_test, p_rf)
    plots.roc([("Logistic regression", f1, t1, metrics["logistic"]["auc"]),
               ("Random forest", f2, t2, metrics["random_forest"]["auc"])], fig / "02_roc.png")
    plots.equity([("Logistic regression", eq_lr), ("Random forest", eq_rf), ("Buy and hold", eq_hold)],
                 fig / "03_backtest.png")

    story = narrative.describe(metrics)
    block = (table + "\n" + story["prediction"] + " " + story["models"] + "\n\n" + story["backtest"] + "\n")
    print("\n" + block)

    print(f"Done. Results are in {out}")


if __name__ == "__main__":
    main()
