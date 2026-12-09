"""Short plain sentences about the results. The wording follows the numbers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402


def describe(m):
    lr, rf = m["logistic"], m["random_forest"]
    name, best = ("logistic regression", lr) if lr["auc"] >= rf["auc"] else ("random forest", rf)
    out = {"best_name": name, "best_auc": best["auc"]}

    if best["auc"] >= config.TARGET_AUC:
        goal = f"This reaches the goal of {config.TARGET_AUC}."
    elif best["auc"] > 0.5:
        goal = (f"This is only a little better than a coin flip (0.50) and below the goal of "
                f"{config.TARGET_AUC}.")
    else:
        goal = f"This is no better than a coin flip (0.50) and below the goal of {config.TARGET_AUC}."
    out["goal_reached"] = best["auc"] >= config.TARGET_AUC
    out["prediction"] = f"The best model was the {name}, with an AUC of {best['auc']:.3f}. {goal}"

    diff = rf["auc"] - lr["auc"]
    out["models"] = (f"The random forest {'did better than' if diff > 0 else 'did not beat'} the simple "
                     f"logistic regression ({rf['auc']:.3f} vs {lr['auc']:.3f}).")

    bt = {r["strategy"]: r for r in m["backtest"]}
    hold = bt["Buy and hold"]
    strat = max([bt["Logistic regression"], bt["Random forest"]], key=lambda r: r["total_return_pct"])
    ahead = strat["total_return_pct"] > hold["total_return_pct"]
    out["backtest"] = (f"In the backtest, the better strategy ({strat['strategy']}) made "
                       f"{strat['total_return_pct']}%, while buying and holding made "
                       f"{hold['total_return_pct']}%. So the strategy was {'ahead of' if ahead else 'behind'} "
                       f"buy and hold.")
    out["backtest_ahead"] = ahead
    return out
