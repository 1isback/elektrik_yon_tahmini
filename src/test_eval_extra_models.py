"""Targeted test-set follow-up for XGBoost and CatBoost -- the two model
families from src/train_other_models.py that came out close to or above
LightGBM on CV (xgboost=0.6655, catboost=0.6621 vs lightgbm=0.6630). The
test set was already opened once in FAZ 7 (src/final_report.py); this is
a deliberate, narrow SECOND look, justified because a genuinely new CV
leader emerged after that report was written -- not a re-roll of model
selection. Every other FAZ 7 number (LightGBM, MLP, baselines) is
unchanged and NOT recomputed here.

CLI:
    python -m src.test_eval_extra_models
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from src.data_io import load_verified
from src.metrics import compute_metrics, economic_score
from src.runtime import setup_threads
from src.splits import EMBARGO_HOURS, walk_forward_splits, validate_splits
from src.train_other_models import _drop_all_nan_train_cols

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

TARGET_COL = "target_direction_binary"
N_THREADS = 8


def run() -> None:
    setup_threads(N_THREADS)
    X, x_version, x_hash = load_verified("features_X.parquet")
    y, y_version, _ = load_verified("targets_y.parquet")
    X = X.set_index("Datetime").sort_index()
    y = y.set_index("Datetime").sort_index()
    folds, test_idx = walk_forward_splits(X.index)
    validate_splits(folds, test_idx)
    pool_idx = X.index[X.index < test_idx.min()]

    eval_size = len(folds[-1][1])
    eval_idx = pool_idx[-eval_size:]
    train_idx_final = pool_idx[: -(eval_size + EMBARGO_HOURS)]

    X_train, y_train = X.loc[train_idx_final], y.loc[train_idx_final, TARGET_COL]
    X_eval, y_eval = X.loc[eval_idx], y.loc[eval_idx, TARGET_COL]
    X_test, y_test = X.loc[test_idx], y.loc[test_idx, TARGET_COL]
    spread_test = y.loc[test_idx, "smf_ptf_spread"]

    X_train_nn, X_eval_nn = _drop_all_nan_train_cols(X_train, X_eval)
    _, X_test_nn = _drop_all_nan_train_cols(X_train, X_test)

    xgb_params = optuna.load_study(study_name="xgboost_v1", storage="sqlite:///studies/xgboost_v1.db").best_params
    cat_params = optuna.load_study(study_name="catboost_v1", storage="sqlite:///studies/catboost_v1.db").best_params

    import xgboost as xgb
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    xgb_model = xgb.XGBClassifier(
        **xgb_params, tree_method="hist", n_jobs=N_THREADS, random_state=42,
        scale_pos_weight=neg / pos, eval_metric="auc", early_stopping_rounds=100,
    )
    xgb_model.fit(X_train_nn, y_train, eval_set=[(X_eval_nn, y_eval)], verbose=False)

    from catboost import CatBoostClassifier
    cat_model = CatBoostClassifier(
        **cat_params, auto_class_weights="Balanced", thread_count=N_THREADS, random_seed=42,
        verbose=False, early_stopping_rounds=100,
    )
    cat_model.fit(X_train_nn, y_train, eval_set=(X_eval_nn, y_eval))

    rows = []
    for name, model in [("xgboost", xgb_model), ("catboost", cat_model)]:
        pred = model.predict(X_test_nn)
        score = model.predict_proba(X_test_nn)[:, 1]
        m = compute_metrics(y_test, pred, score)
        econ = economic_score(y_test, pred, spread_test)
        rows.append({"model": name, "balanced_acc": m["balanced_accuracy"], "macro_f1": m["macro_f1"],
                     "mcc": m["mcc"], "roc_auc": m["roc_auc"], "economic_score": econ})
        logger.info("TEST %-10s balanced_acc=%.4f econ=%.4f", name, m["balanced_accuracy"], econ)

    df = pd.DataFrame(rows)
    # Merge with FAZ 7's existing test_comparison.csv for one combined table.
    existing_path = Path("results/test_comparison.csv")
    existing = pd.read_csv(existing_path)
    combined = pd.concat([existing[~existing["model"].isin(df["model"])], df], ignore_index=True)
    combined = combined.sort_values("balanced_acc", ascending=False)
    combined.to_csv(existing_path, index=False)
    print(combined.to_string(index=False))
    print(f"\nUpdated {existing_path}")


if __name__ == "__main__":
    run()
