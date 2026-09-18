"""Trains the layer-2 meta-model (CatBoost + Optuna) on
data/processed/layer2_training.parquet.

Critical split discipline: each historical hour H appears once per lead
time (7 rows total, see src/layer2_features.py) -- a plain row-level
chronological split would let some of H's lead-time copies land in
train while others land in val/test, which is exactly the kind of
leakage the walk-forward split exists to prevent (they'd share the same
layer1_oof_prob_yal and near-identical live features). So the walk-
forward split is computed on the UNIQUE underlying hours first, and
every lead-time row for a given hour follows that hour into the same
split.

The whole point of layer 2 is to beat layer 1 alone -- the baseline
comparison here is exactly that: layer1_oof_prob_yal thresholded at 0.5,
on the SAME rows the meta-model is evaluated on.

CLI:
    python -m src.train_layer2
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from optuna.samplers import TPESampler
from sklearn.metrics import balanced_accuracy_score

from src.data_io import load_verified
from src.runtime import setup_threads
from src.splits import EMBARGO_HOURS, walk_forward_splits, validate_splits

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_PATH = Path("data/processed/layer2_training.parquet")
TARGET_COL = "target_direction_binary"
FEATURE_COLS = [
    "hours_ahead", "layer1_oof_prob_yal",
    "gip_wap_recent_mean3h", "gip_ptf_spread_recent_mean3h",
    "wind_cf_recent", "solar_cf_recent", "temp_pw_recent", "temp_pw_recent_diff3h",
    "consumption_error_recent_mean3h",
    "ariza_capacity_loss_known", "bakim_capacity_loss_known",
]
N_THREADS = 8
N_TRIALS = 40
STORAGE = "sqlite:///studies/layer2_catboost_v1.db"
STUDY_NAME = "layer2_catboost_v1"


def load_data() -> tuple[pd.DataFrame, pd.DatetimeIndex, list, pd.DatetimeIndex]:
    """IMPORTANT: the test boundary here MUST be the same one every other
    model in this project uses (src.splits.walk_forward_splits on the
    full features_X index) -- NOT recomputed on this table's unique_hours,
    which is missing fold-1's ~9465-hour OOF gap (see src/layer1_oof.py).
    Recomputing test_frac=0.15 on that shorter index silently shifts the
    test start by about 2 months (verified: 2025-10-26 instead of the
    canonical 2025-08-28), which would make every layer-2-vs-layer-1 test
    comparison invalid. Folds for CV are still built fresh here, over
    just the OOF-covered pool, since that part doesn't need to match
    anything external.
    """
    df = pd.read_parquet(DATA_PATH)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    unique_hours = pd.DatetimeIndex(sorted(df["Datetime"].unique()))

    X, _, _ = load_verified("features_X.parquet")
    full_index = pd.DatetimeIndex(sorted(pd.to_datetime(X["Datetime"])))
    _canonical_folds, test_idx = walk_forward_splits(full_index)

    pool_hours = unique_hours[unique_hours < test_idx.min()]
    folds, _empty = walk_forward_splits(pool_hours, test_frac=0.0)
    validate_splits(folds, test_idx)
    return df, unique_hours, folds, test_idx


def _fit_fold(params: dict, df: pd.DataFrame, train_hours: pd.DatetimeIndex, val_hours: pd.DatetimeIndex):
    train_mask = df["Datetime"].isin(train_hours)
    val_mask = df["Datetime"].isin(val_hours)
    X_train, y_train = df.loc[train_mask, FEATURE_COLS], df.loc[train_mask, TARGET_COL]
    X_val, y_val = df.loc[val_mask, FEATURE_COLS], df.loc[val_mask, TARGET_COL]

    model = CatBoostClassifier(**params, auto_class_weights="Balanced", thread_count=N_THREADS, random_seed=42, verbose=False)
    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    bacc = balanced_accuracy_score(y_val, pred)
    baseline_pred = (X_val["layer1_oof_prob_yal"] >= 0.5).astype(int)
    baseline_bacc = balanced_accuracy_score(y_val, baseline_pred)
    return model, bacc, baseline_bacc


def make_objective(df: pd.DataFrame, folds):
    def objective(trial: optuna.Trial) -> float:
        params = dict(
            iterations=trial.suggest_int("iterations", 100, 1500),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            depth=trial.suggest_int("depth", 3, 8),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
        )
        scores = []
        for train_hours, val_hours in folds:
            _model, bacc, _base = _fit_fold(params, df, train_hours, val_hours)
            scores.append(bacc)
        return float(np.mean(scores))

    return objective


def run() -> None:
    setup_threads(N_THREADS)
    df, unique_hours, folds, test_idx = load_data()
    logger.info("Loaded %d rows over %d unique hours, %d folds", len(df), len(unique_hours), len(folds))

    Path("studies").mkdir(exist_ok=True)
    study = optuna.create_study(
        study_name=STUDY_NAME, storage=STORAGE, load_if_exists=True,
        direction="maximize", sampler=TPESampler(seed=42),
    )
    n_done = len([t for t in study.trials if t.state.is_finished()])
    remaining = max(0, N_TRIALS - n_done)
    logger.info("%d/%d trials done, running %d more", n_done, N_TRIALS, remaining)
    if remaining > 0:
        study.optimize(make_objective(df, folds), n_trials=remaining, show_progress_bar=True)

    logger.info("Best mean balanced_accuracy: %.4f, params=%s", study.best_value, study.best_params)

    baseline_scores = []
    for train_hours, val_hours in folds:
        _model, bacc, base_bacc = _fit_fold(study.best_params, df, train_hours, val_hours)
        baseline_scores.append(base_bacc)
    logger.info("layer1-alone baseline, same folds: mean=%.4f", float(np.mean(baseline_scores)))

    # --- Test set: opened once, mirrors layer 1's own test discipline ---
    pool_hours = unique_hours[unique_hours < test_idx.min()]
    eval_size = len(folds[-1][1])
    eval_hours = pool_hours[-eval_size:]
    train_hours_final = pool_hours[: -(eval_size + EMBARGO_HOURS)]

    model, _bacc, _base = _fit_fold(study.best_params, df, train_hours_final, eval_hours)
    test_mask = df["Datetime"].isin(test_idx)
    X_test, y_test = df.loc[test_mask, FEATURE_COLS], df.loc[test_mask, TARGET_COL]
    test_pred = model.predict(X_test)
    test_bacc = balanced_accuracy_score(y_test, test_pred)
    test_baseline_pred = (X_test["layer1_oof_prob_yal"] >= 0.5).astype(int)
    test_baseline_bacc = balanced_accuracy_score(y_test, test_baseline_pred)

    logger.info("TEST (opened once): layer2_meta=%.4f  layer1_alone=%.4f", test_bacc, test_baseline_bacc)

    # Per-lead-time breakdown on test, to see where layer 2 helps most.
    for lead in sorted(df["hours_ahead"].unique()):
        lead_mask = test_mask & (df["hours_ahead"] == lead)
        if lead_mask.sum() == 0:
            continue
        yt = df.loc[lead_mask, TARGET_COL]
        pl2 = model.predict(df.loc[lead_mask, FEATURE_COLS])
        pl1 = (df.loc[lead_mask, "layer1_oof_prob_yal"] >= 0.5).astype(int)
        logger.info(
            "  lead=%2dh  n=%5d  layer2=%.4f  layer1=%.4f",
            lead, lead_mask.sum(), balanced_accuracy_score(yt, pl2), balanced_accuracy_score(yt, pl1),
        )

    Path("results").mkdir(exist_ok=True)
    study.trials_dataframe().to_csv("results/layer2_catboost_v1.csv", index=False)
    pd.DataFrame([{
        "model": "layer2_meta", "test_balanced_acc": test_bacc,
    }, {
        "model": "layer1_alone", "test_balanced_acc": test_baseline_bacc,
    }]).to_csv("results/layer2_test_comparison.csv", index=False)
    logger.info("Wrote results/layer2_catboost_v1.csv and results/layer2_test_comparison.csv")


if __name__ == "__main__":
    run()
