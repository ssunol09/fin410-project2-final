"""The three figures."""
import matplotlib

matplotlib.use("Agg")  # save to files, no window
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY, DARK = "#257de0", "#f47230", "#b5b9c0", "#333a45"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold"})


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def prices(prices_dict, coins, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    for symbol, name in coins.items():
        close = prices_dict[symbol]["close"].dropna()
        line = close / close.iloc[0] * 100
        color = BLUE if name == "BTC" else ORANGE if name == "ETH" else GREY
        ax.plot(line.index, line, color=color, lw=1.6 if color != GREY else 0.9,
                label=name if color != GREY else None)
    ax.set_yscale("log")
    ax.set_ylabel("Price (first day = 100, log scale)")
    ax.set_title("The 10 coins (grey = the other eight)")
    ax.legend(frameon=False)
    _save(fig, path)


def roc(curves, path):
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", label="Coin flip (AUC 0.50)")
    for (label, fpr, tpr, auc), color in zip(curves, [BLUE, ORANGE]):
        ax.plot(fpr, tpr, color=color, lw=1.8, label=f"{label} (AUC {auc:.3f})")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves, test days")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    _save(fig, path)


def equity(curves, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = {"Logistic regression": BLUE, "Random forest": ORANGE}
    for label, values in curves:
        ax.plot(values.index, values.values, color=colors.get(label, DARK), lw=1.8,
                ls="-" if label in colors else "--", label=label)
    ax.axhline(1, color=GREY, lw=0.8)
    ax.set_ylabel("Growth of $1")
    ax.set_title("Backtest on the test days (after 0.1% trading cost)")
    ax.legend(frameon=False)
    _save(fig, path)
