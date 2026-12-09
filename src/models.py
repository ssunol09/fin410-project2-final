"""Split the data in time order, build the two models, and score them."""
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402


def split_by_date(panel):
    """Old days go to training, the newest days go to testing. Nothing is shuffled."""
    dates = np.sort(panel["date"].unique())
    n_test = int(round(len(dates) * config.TEST_FRACTION))
    test_dates = dates[-n_test:]
    train_dates = dates[: len(dates) - n_test - config.PURGE_DAYS]
    train = panel[panel["date"].isin(train_dates)].reset_index(drop=True)
    test = panel[panel["date"].isin(test_dates)].reset_index(drop=True)
    return train, test


def make_logistic():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=config.LR_C, max_iter=1000, random_state=config.SEED))


def make_forest():
    return RandomForestClassifier(n_estimators=config.RF_TREES, max_depth=config.RF_DEPTH,
                                  min_samples_leaf=config.RF_MIN_LEAF, random_state=config.SEED,
                                  n_jobs=-1)


def score(y, proba):
    guess = (proba > config.THRESHOLD).astype(int)
    return {"accuracy": round(float(accuracy_score(y, guess)), 4),
            "auc": round(float(roc_auc_score(y, proba)), 4)}


def roc_points(y, proba):
    fpr, tpr, _ = roc_curve(y, proba)
    return fpr, tpr
