"""Metrics, cost-based threshold and feature importance."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, precision_score,
                             recall_score, roc_auc_score)

from src.config import FALSE_ALARM_COST, MISSED_FAILURE_COST, SEED


def cost(y, pred):
    missed = ((y == 1) & (pred == 0)).sum()
    false_alarms = ((y == 0) & (pred == 1)).sum()
    return int(missed * MISSED_FAILURE_COST + false_alarms * FALSE_ALARM_COST)


def best_threshold(y, scores):
    thresholds = np.quantile(scores, np.linspace(0, 1, 201))
    return min(thresholds, key=lambda t: cost(y, (scores >= t).astype(int)))


def metrics(y, scores, threshold):
    pred = (scores >= threshold).astype(int)
    return {"pr_auc": average_precision_score(y, scores),
            "roc_auc": roc_auc_score(y, scores),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred),
            "cost": cost(y, pred)}


def top_features(model, X, y, n=8):
    result = permutation_importance(model, X, y, scoring="average_precision",
                                    n_repeats=5, random_state=SEED)
    return pd.Series(result.importances_mean, index=X.columns).nlargest(n)
