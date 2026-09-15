"""Evaluation metrics for the binary direction target. Plain accuracy is
never reported on its own -- it's misleading under class imbalance
(target_direction_binary is ~65/35, see FAZ 0's target-health report).

balanced_accuracy is the primary model-selection metric (macro_f1 and MCC
are reported alongside for cross-checking, not for ranking models against
each other). Two project-specific metrics are added on top: an hour-of-day
breakdown (an average across the day can hide a model that's only good
during, say, midday) and an economic score that weights each correct/
incorrect call by how much the SMF-PTF spread was actually worth that
hour.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

# (bucket name, hours it covers) -- covers 0..23 exactly once each.
HOUR_BUCKETS = [
    ("gece_vadisi_00_06", range(0, 6)),
    ("sabah_rampasi_06_09", range(6, 9)),
    ("gun_ortasi_09_17", range(9, 17)),
    ("aksam_rampasi_17_21", range(17, 21)),
    ("gece_21_00", range(21, 24)),
]


def compute_metrics(y_true, y_pred, y_score=None) -> dict:
    """y_score: predicted probability of the positive class, for roc_auc/
    pr_auc. Optional -- some baselines (e.g. persistence) have no score.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    metrics = {
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "roc_auc": None,
        "pr_auc": None,
    }
    if y_score is not None and len(np.unique(y_true)) > 1:
        y_score = np.asarray(y_score)
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)
        metrics["pr_auc"] = average_precision_score(y_true, y_score)
    return metrics


def hourly_breakdown(y_true, y_pred, index: pd.DatetimeIndex) -> pd.DataFrame:
    """balanced_accuracy computed separately per HOUR_BUCKETS bucket --
    an overall average hides a model that's only good part of the day.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    hours = index.hour
    rows = []
    for name, hour_range in HOUR_BUCKETS:
        mask = np.isin(hours, list(hour_range))
        if mask.sum() == 0:
            continue
        rows.append({
            "bucket": name,
            "n": int(mask.sum()),
            "balanced_accuracy": balanced_accuracy_score(y_true[mask], y_pred[mask]),
        })
    return pd.DataFrame(rows)


def economic_score(y_true, y_pred, spread: pd.Series) -> float:
    """sum(|spread_t| * correct_t) / sum(|spread_t|) -- weights each hour's
    correctness by how much the SMF-PTF spread was actually worth, so
    missing a 2000 TL/MWh-spread hour counts far more than missing a 5
    TL/MWh one. `spread` must come from targets_y, NEVER from features_X.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    weights = np.abs(np.asarray(spread, dtype=float))
    correct = (y_true == y_pred).astype(float)
    denom = weights.sum()
    if denom == 0:
        return float("nan")
    return float((weights * correct).sum() / denom)
