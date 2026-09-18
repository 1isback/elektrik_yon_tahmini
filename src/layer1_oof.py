"""Generates out-of-fold (OOF) layer-1 (CatBoost) probability predictions
for every historical hour -- the foundation layer-2's meta-model training
set is built on. A meta-model trained on layer 1's IN-SAMPLE predictions
would just learn "trust layer 1 blindly" on the training rows where
layer 1 has already memorized the answer; it needs to see layer 1's
genuine held-out-style behavior instead, same discipline as any stacking
ensemble.

Coverage: fold 1's train range (2020, ~8265 hours) has no preceding fold
to generate an OOF prediction from -- there is nothing before it. Those
hours are left NaN here and should be excluded from layer-2 training
(this is a small, unavoidable loss: ~14% of the pool, all from the
earliest, least-relevant year).

For every fold's val range (i=1..5, including fold 1's val -- it is
legitimately out-of-fold with respect to fold 1's own train, which
precedes it): predicted by a CatBoost fit ONLY on that fold's train.
For the test range: predicted by the FINAL model fit on the near-full
pre-test pool (src/test_eval_extra_models.py's construction) -- test was
never in that model's training data, so this is equally legitimate.

CLI:
    python -m src.layer1_oof
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier

from src.data_io import load_verified
from src.runtime import setup_threads
from src.splits import EMBARGO_HOURS, walk_forward_splits, validate_splits
from src.train_other_models import _drop_all_nan_train_cols

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

TARGET_COL = "target_direction_binary"
N_THREADS = 8
OUTPUT_PATH = Path("data/processed/layer1_oof.parquet")


def run() -> pd.DataFrame:
    setup_threads(N_THREADS)
    X, x_version, _ = load_verified("features_X.parquet")
    y, y_version, _ = load_verified("targets_y.parquet")
    X = X.set_index("Datetime").sort_index()
    y = y.set_index("Datetime").sort_index()
    folds, test_idx = walk_forward_splits(X.index)
    validate_splits(folds, test_idx)

    cat_params = optuna.load_study(study_name="catboost_v1", storage="sqlite:///studies/catboost_v1.db").best_params

    oof = pd.Series(np.nan, index=X.index, name="layer1_oof_prob_yal")
    source = pd.Series("none", index=X.index, name="layer1_oof_source")

    # Every fold's val range gets a genuine OOF prediction from a model
    # trained ONLY on that fold's own (preceding) train range -- including
    # fold 1's val, which is legitimately out-of-fold with respect to
    # fold 1's train. The only range with NO OOF prediction available is
    # fold 1's TRAIN itself (2020, nothing precedes it to train on).
    for i, (train_idx, val_idx) in enumerate(folds, 1):
        X_train, X_val = _drop_all_nan_train_cols(X.loc[train_idx], X.loc[val_idx])
        model = CatBoostClassifier(
            **cat_params, auto_class_weights="Balanced", thread_count=N_THREADS,
            random_seed=42, verbose=False,
        )
        model.fit(X_train, y.loc[train_idx, TARGET_COL])
        oof.loc[val_idx] = model.predict_proba(X_val)[:, 1]
        source.loc[val_idx] = f"fold{i}_val"
        logger.info("fold %d val: %d hours predicted OOF", i, len(val_idx))

    # Test range: final model, trained on the near-full pre-test pool
    # (mirrors src/test_eval_extra_models.py exactly).
    pool_idx = X.index[X.index < test_idx.min()]
    eval_size = len(folds[-1][1])
    eval_idx = pool_idx[-eval_size:]
    train_idx_final = pool_idx[: -(eval_size + EMBARGO_HOURS)]
    X_train_final, X_test = _drop_all_nan_train_cols(X.loc[train_idx_final], X.loc[test_idx])
    _, X_eval = _drop_all_nan_train_cols(X.loc[train_idx_final], X.loc[eval_idx])
    final_model = CatBoostClassifier(
        **cat_params, auto_class_weights="Balanced", thread_count=N_THREADS,
        random_seed=42, verbose=False, early_stopping_rounds=100,
    )
    final_model.fit(X_train_final, y.loc[train_idx_final, TARGET_COL], eval_set=(X_eval, y.loc[eval_idx, TARGET_COL]))
    oof.loc[test_idx] = final_model.predict_proba(X_test)[:, 1]
    source.loc[test_idx] = "test_final_model"
    logger.info("test range: %d hours predicted (final model, genuinely held out)", len(test_idx))

    result = pd.DataFrame({"layer1_oof_prob_yal": oof, "layer1_oof_source": source})
    result.index.name = "Datetime"

    n_missing = result["layer1_oof_prob_yal"].isna().sum()
    logger.info(
        "Coverage: %d / %d hours have an OOF prediction (%d missing, all fold-1 train range as expected)",
        len(result) - n_missing, len(result), n_missing,
    )
    logger.info("Source breakdown:\n%s", source.value_counts())

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.reset_index().to_parquet(OUTPUT_PATH, index=False)
    logger.info("Wrote %s", OUTPUT_PATH)
    return result


if __name__ == "__main__":
    run()
