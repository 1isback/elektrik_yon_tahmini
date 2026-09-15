"""FAZ 4 baseline ladder. Each rung must be run on the SAME walk-forward
folds so scores are directly comparable. A higher rung that can't beat a
lower one signals a real problem (usually in feature engineering, not the
model) -- see main()'s explicit check between rung 4 and rung 1.

CLI:
    python -m src.baselines
"""

from __future__ import annotations

import logging
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer

from src.data_io import load_verified
from src.metrics import compute_metrics, economic_score
from src.runtime import setup_threads
from src.splits import walk_forward_splits, validate_splits

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

RESULTS_PATH = Path("results/baselines.csv")
TARGET_COL = "target_direction_binary"


def _row(model: str, fold, m: dict, econ: float, data_version: str) -> dict:
    return {
        "model": model,
        "fold": fold,
        "balanced_acc": m["balanced_accuracy"],
        "macro_f1": m["macro_f1"],
        "mcc": m["mcc"],
        "roc_auc": m["roc_auc"],
        "economic_score": econ,
        "data_version": data_version,
        "machine": platform.node(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def run() -> pd.DataFrame:
    n_threads = setup_threads(8)

    X, x_version, _ = load_verified("features_X.parquet")
    y, y_version, _ = load_verified("targets_y.parquet")
    assert x_version == y_version, f"features_X/targets_y version mismatch: {x_version} vs {y_version}"
    X = X.set_index("Datetime").sort_index()
    y = y.set_index("Datetime").sort_index()

    folds, test_idx = walk_forward_splits(X.index)
    validate_splits(folds, test_idx)
    logger.info("Loaded data_version=%s, %d folds, n_threads=%d", x_version, len(folds), n_threads)

    rows = []
    for fold_i, (train_idx, val_idx) in enumerate(folds, 1):
        y_train = y.loc[train_idx, TARGET_COL]
        y_val = y.loc[val_idx, TARGET_COL]
        spread_val = y.loc[val_idx, "smf_ptf_spread"]

        # --- Rung 0: majority class ---
        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(np.zeros((len(y_train), 1)), y_train)
        pred0 = dummy.predict(np.zeros((len(y_val), 1)))
        m0 = compute_metrics(y_val, pred0)
        rows.append(_row("0_majority_class", fold_i, m0, economic_score(y_val, pred0, spread_val), x_version))

        # --- Rung 1: direction_lag168 (same hour last week) ---
        pred1 = X.loc[val_idx, "direction_lag168"].fillna(y_train.mode().iloc[0]).astype(int).to_numpy()
        m1 = compute_metrics(y_val, pred1)
        rows.append(_row("1_direction_lag168", fold_i, m1, economic_score(y_val, pred1, spread_val), x_version))

        # --- Rung 2: direction_lag24 (same hour yesterday) ---
        pred2 = X.loc[val_idx, "direction_lag24"].fillna(y_train.mode().iloc[0]).astype(int).to_numpy()
        m2 = compute_metrics(y_val, pred2)
        rows.append(_row("2_direction_lag24", fold_i, m2, economic_score(y_val, pred2, spread_val), x_version))

        # --- Rung 3: consensus of 1 & 2, disagreements go to lag168 ---
        # NOTE: as specified ("uyusmazlarsa lag168'i al"), this is
        # mathematically IDENTICAL to rung 1 in both branches -- when they
        # agree the shared value trivially equals lag168's value, and when
        # they disagree the tie-break explicitly picks lag168. Implemented
        # literally rather than silently "fixed"; the results below will
        # show rung 3 == rung 1 exactly, which is expected, not a bug.
        pred3 = np.where(pred1 == pred2, pred1, pred1)
        m3 = compute_metrics(y_val, pred3)
        rows.append(_row("3_consensus_1_2", fold_i, m3, economic_score(y_val, pred3, spread_val), x_version))

        # --- Rung 4: logistic regression, all features ---
        pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("qt", QuantileTransformer(output_distribution="normal")),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2000)),
        ])
        X_train, X_val = X.loc[train_idx], X.loc[val_idx]
        pipe.fit(X_train, y_train)
        pred4 = pipe.predict(X_val)
        score4 = pipe.predict_proba(X_val)[:, 1]
        m4 = compute_metrics(y_val, pred4, score4)
        rows.append(_row("4_logistic_regression", fold_i, m4, economic_score(y_val, pred4, spread_val), x_version))

        logger.info(
            "Fold %d: majority=%.4f lag168=%.4f lag24=%.4f consensus=%.4f logreg=%.4f (balanced_acc)",
            fold_i, m0["balanced_accuracy"], m1["balanced_accuracy"], m2["balanced_accuracy"],
            m3["balanced_accuracy"], m4["balanced_accuracy"],
        )

    df = pd.DataFrame(rows)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_PATH, index=False)
    logger.info("Wrote %s (%d rows)", RESULTS_PATH, len(df))
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    summary = df.groupby("model")["balanced_acc"].agg(["mean", "std"]).sort_values("mean", ascending=False)
    return summary


if __name__ == "__main__":
    results = run()
    summary = summarize(results)
    print()
    print("=== Balanced accuracy: mean +/- std across folds ===")
    print(summary)

    rung1_mean = summary.loc["1_direction_lag168", "mean"]
    rung4_mean = summary.loc["4_logistic_regression", "mean"]
    print()
    if rung4_mean <= rung1_mean:
        print(
            f"STOP: rung 4 (logistic regression, {rung4_mean:.4f}) did not beat "
            f"rung 1 (direction_lag168, {rung1_mean:.4f}). Per FAZ 4's rule, do NOT "
            "proceed to FAZ 5 -- this signals a feature engineering problem, report to the user."
        )
    else:
        print(f"OK: rung 4 ({rung4_mean:.4f}) beats rung 1 ({rung1_mean:.4f}). Proceeding to FAZ 5 is safe.")
