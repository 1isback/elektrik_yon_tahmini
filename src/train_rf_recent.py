"""Revisits RandomForest for layer 1, applying the lesson learned from
layer 2: training on RECENT data only (last ~18 months) rather than the
full 2020-2025 walk-forward history avoided a regime-shift problem
there. FAZ 8's original RandomForest run (src/train_other_models.py,
full walk-forward history) scored CV=0.6471, well behind CatBoost's
0.6630 -- this checks whether that gap was partly an artifact of
including old, less-relevant years rather than RF being inherently
weaker here.

Same memory-safety limits as the original RF run (n_estimators<=600,
max_depth<=18, n_jobs=4) -- this machine hit a real OOM kill at wider
settings (see git history around FAZ 8's model comparison).

CLI:
    python -m src.train_rf_recent
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path

import numpy as np
import optuna
from optuna.samplers import TPESampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline

from src.data_io import load_verified
from src.runtime import setup_threads
from src.splits import EMBARGO_HOURS, walk_forward_splits, validate_splits

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

TARGET_COL = "target_direction_binary"
RF_N_JOBS = 4
RECENT_MONTHS = 18
N_TRIALS = 30
STORAGE = "sqlite:///studies/rf_recent_v1.db"
STUDY_NAME = "rf_recent_v1"


def _fit_fold(params: dict, X, y, train_idx, val_idx):
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(**params, class_weight="balanced", n_jobs=RF_N_JOBS, random_state=42)),
    ])
    pipe.fit(X.loc[train_idx], y.loc[train_idx, TARGET_COL])
    pred = pipe.predict(X.loc[val_idx])
    bacc = balanced_accuracy_score(y.loc[val_idx, TARGET_COL], pred)
    del pipe
    gc.collect()
    return bacc


def make_objective(X, y, folds):
    def objective(trial: optuna.Trial) -> float:
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 600),
            max_depth=trial.suggest_int("max_depth", 3, 18),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 50),
            max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5, 0.7, 1.0]),
        )
        scores = [_fit_fold(params, X, y, tr, va) for tr, va in folds]
        return float(np.mean(scores))

    return objective


def run() -> None:
    setup_threads(8)
    X, x_version, _ = load_verified("features_X.parquet")
    y, y_version, _ = load_verified("targets_y.parquet")
    X = X.set_index("Datetime").sort_index()
    y = y.set_index("Datetime").sort_index()

    _folds_full, test_idx = walk_forward_splits(X.index)
    recent_start = test_idx.min() - __import__("pandas").DateOffset(months=RECENT_MONTHS)
    recent_idx = X.index[(X.index >= recent_start) & (X.index < test_idx.min())]
    logger.info("Recent training window: %s .. %s (%d hours)", recent_idx.min(), recent_idx.max(), len(recent_idx))

    folds, _empty = walk_forward_splits(recent_idx, n_folds=3, test_frac=0.0, embargo=EMBARGO_HOURS)
    validate_splits(folds, test_idx)

    Path("studies").mkdir(exist_ok=True)
    study = optuna.create_study(study_name=STUDY_NAME, storage=STORAGE, load_if_exists=True, direction="maximize", sampler=TPESampler(seed=42))
    n_done = len([t for t in study.trials if t.state.is_finished()])
    remaining = max(0, N_TRIALS - n_done)
    logger.info("%d/%d trials done, running %d more", n_done, N_TRIALS, remaining)
    if remaining > 0:
        study.optimize(make_objective(X, y, folds), n_trials=remaining, show_progress_bar=True)
    logger.info("Best CV (recent-data) balanced_accuracy: %.4f params=%s", study.best_value, study.best_params)

    # Final model: train on ALL of recent_idx, evaluate ONCE on the canonical test set.
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(**study.best_params, class_weight="balanced", n_jobs=RF_N_JOBS, random_state=42)),
    ])
    pipe.fit(X.loc[recent_idx], y.loc[recent_idx, TARGET_COL])
    test_pred = pipe.predict(X.loc[test_idx])
    test_bacc = balanced_accuracy_score(y.loc[test_idx, TARGET_COL], test_pred)
    logger.info("TEST (recent-data RandomForest): balanced_accuracy=%.4f", test_bacc)
    logger.info("Reference: CatBoost test=0.6668-0.6760 (see git history), full-history RF CV was 0.6471")

    Path("results").mkdir(exist_ok=True)
    study.trials_dataframe().to_csv("results/rf_recent_v1.csv", index=False)


if __name__ == "__main__":
    run()
