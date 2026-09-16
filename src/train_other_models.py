"""FAZ 8 (post-report extension): compare additional model families against
FAZ 5's LightGBM reference (mean balanced_accuracy = 0.6630 CV / 0.6668
test) on the SAME 5-fold walk-forward CV (src/splits.py). All comparison
happens on CV only -- the test set was already opened once in FAZ 7
(src/final_report.py) and is NOT reopened here. If a model here beats
LightGBM on CV, it should get its own single test-set look as a targeted
follow-up, not by re-running final_report.py wholesale.

Models: RandomForestClassifier, ExtraTreesClassifier (need median
imputation -- unlike the others, these don't accept NaN natively),
HistGradientBoostingClassifier, XGBClassifier, CatBoostClassifier (all
three handle NaN natively). Each gets its own Optuna study (sqlite,
resumable) and a moderate trial budget -- no per-round pruning here
(unlike FAZ 5's LightGBM probe-and-prune design, which was a specific
requirement of the original brief for that one model); trial counts are
kept modest instead to bound total runtime.

CLI:
    python -m src.train_other_models --model random_forest
    python -m src.train_other_models --model all
"""

from __future__ import annotations

import argparse
import gc
import logging
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from optuna.samplers import TPESampler
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline

from src.data_io import load_verified
from src.runtime import setup_threads
from src.splits import walk_forward_splits, validate_splits
from src.tracking import init_experiment, log_standard_params

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

TARGET_COL = "target_direction_binary"
N_THREADS = 8
N_TRIALS = {"random_forest": 25, "extra_trees": 25, "hist_gb": 40, "xgboost": 50, "catboost": 50}


RF_LIKE_N_JOBS = 4  # lower than N_THREADS=8: RandomForest/ExtraTrees' joblib backend
# duplicates data slices per worker, and at n_estimators/max_depth near this search
# space's upper end that spiked past 16GB RAM at n_jobs=8 (a real OOM kill was
# observed running this exact search) -- trading some speed for headroom instead.


def _rf_like_pipeline(model_cls, params: dict):
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", model_cls(**params, class_weight="balanced", n_jobs=RF_LIKE_N_JOBS, random_state=42)),
    ])


def _objective_random_forest(trial, X, y, folds):
    params = dict(
        n_estimators=trial.suggest_int("n_estimators", 100, 600),
        max_depth=trial.suggest_int("max_depth", 3, 18),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 50),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5, 0.7, 1.0]),
    )
    scores = []
    for train_idx, val_idx in folds:
        pipe = _rf_like_pipeline(RandomForestClassifier, params)
        pipe.fit(X.loc[train_idx], y.loc[train_idx, TARGET_COL])
        pred = pipe.predict(X.loc[val_idx])
        scores.append(balanced_accuracy_score(y.loc[val_idx, TARGET_COL], pred))
        del pipe, pred
        gc.collect()
    return float(np.mean(scores))


def _objective_extra_trees(trial, X, y, folds):
    params = dict(
        n_estimators=trial.suggest_int("n_estimators", 100, 600),
        max_depth=trial.suggest_int("max_depth", 3, 18),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 50),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5, 0.7, 1.0]),
    )
    scores = []
    for train_idx, val_idx in folds:
        pipe = _rf_like_pipeline(ExtraTreesClassifier, params)
        pipe.fit(X.loc[train_idx], y.loc[train_idx, TARGET_COL])
        pred = pipe.predict(X.loc[val_idx])
        scores.append(balanced_accuracy_score(y.loc[val_idx, TARGET_COL], pred))
        del pipe, pred
        gc.collect()
    return float(np.mean(scores))


def _drop_all_nan_train_cols(X_train: pd.DataFrame, X_val: pd.DataFrame):
    """HistGradientBoostingClassifier's own binning code crashes (ValueError:
    window shape cannot be larger than input array shape) on a column that's
    100% NaN in the training fold -- it doesn't defensively skip all-missing
    features the way SimpleImputer does. Several early folds here have
    kgup_rev_* entirely NaN (that data doesn't exist before 2023, see
    epias/backfill.py) since fold 1-3's train ranges end before 2023, so
    this isn't a one-off edge case -- drop whatever's all-NaN in THIS fold's
    train before fitting, consistently for both train and val.
    """
    valid_cols = X_train.columns[X_train.notna().any()]
    return X_train[valid_cols], X_val[valid_cols]


def _objective_hist_gb(trial, X, y, folds):
    params = dict(
        max_iter=trial.suggest_int("max_iter", 100, 1000),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 15, 255),
        max_depth=trial.suggest_int("max_depth", 3, 12),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 10, 200),
        l2_regularization=trial.suggest_float("l2_regularization", 1e-8, 10, log=True),
    )
    scores = []
    for train_idx, val_idx in folds:
        X_train, X_val = _drop_all_nan_train_cols(X.loc[train_idx], X.loc[val_idx])
        model = HistGradientBoostingClassifier(
            **params, class_weight="balanced", early_stopping=False, random_state=42,
        )
        model.fit(X_train, y.loc[train_idx, TARGET_COL])
        pred = model.predict(X_val)
        scores.append(balanced_accuracy_score(y.loc[val_idx, TARGET_COL], pred))
    return float(np.mean(scores))


def _objective_xgboost(trial, X, y, folds):
    import xgboost as xgb

    params = dict(
        n_estimators=trial.suggest_int("n_estimators", 300, 3000),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        max_depth=trial.suggest_int("max_depth", 3, 12),
        min_child_weight=trial.suggest_int("min_child_weight", 1, 200),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 10, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 10, log=True),
    )
    scores = []
    for train_idx, val_idx in folds:
        X_train, X_val = _drop_all_nan_train_cols(X.loc[train_idx], X.loc[val_idx])
        y_train = y.loc[train_idx, TARGET_COL]
        neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
        model = xgb.XGBClassifier(
            **params, tree_method="hist", n_jobs=N_THREADS, random_state=42,
            scale_pos_weight=neg / pos, eval_metric="auc", early_stopping_rounds=100,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y.loc[val_idx, TARGET_COL])], verbose=False)
        pred = model.predict(X_val)
        scores.append(balanced_accuracy_score(y.loc[val_idx, TARGET_COL], pred))
    return float(np.mean(scores))


def _objective_catboost(trial, X, y, folds):
    from catboost import CatBoostClassifier

    params = dict(
        iterations=trial.suggest_int("iterations", 300, 3000),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        depth=trial.suggest_int("depth", 3, 10),
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
    )
    scores = []
    for train_idx, val_idx in folds:
        X_train, X_val = _drop_all_nan_train_cols(X.loc[train_idx], X.loc[val_idx])
        model = CatBoostClassifier(
            **params, auto_class_weights="Balanced", thread_count=N_THREADS, random_seed=42,
            verbose=False, early_stopping_rounds=100,
        )
        model.fit(X_train, y.loc[train_idx, TARGET_COL], eval_set=(X_val, y.loc[val_idx, TARGET_COL]))
        pred = model.predict(X_val)
        scores.append(balanced_accuracy_score(y.loc[val_idx, TARGET_COL], pred))
    return float(np.mean(scores))


OBJECTIVES = {
    "random_forest": _objective_random_forest,
    "extra_trees": _objective_extra_trees,
    "hist_gb": _objective_hist_gb,
    "xgboost": _objective_xgboost,
    "catboost": _objective_catboost,
}


def run_model(model_name: str, X, y, folds, x_version: str, x_hash: str, n_threads: int) -> optuna.Study:
    n_trials = N_TRIALS[model_name]
    storage = f"sqlite:///studies/{model_name}_v1.db"
    study = optuna.create_study(
        study_name=f"{model_name}_v1", storage=storage, load_if_exists=True,
        direction="maximize", sampler=TPESampler(seed=42),
    )
    n_done = len([t for t in study.trials if t.state.is_finished()])
    remaining = max(0, n_trials - n_done)
    logger.info("%s: %d/%d trials done, running %d more", model_name, n_done, n_trials, remaining)

    objective = lambda trial: OBJECTIVES[model_name](trial, X, y, folds)

    init_experiment()
    import mlflow
    with mlflow.start_run(run_name=f"train_{model_name}_optuna"):
        log_standard_params(x_version, x_hash, n_threads, {"n_folds": len(folds), "embargo_hours": 240, "test_frac": 0.15})
        if remaining > 0:
            study.optimize(objective, n_trials=remaining, show_progress_bar=True)
        mlflow.log_metric("best_balanced_accuracy", study.best_value)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})

    return study


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(OBJECTIVES.keys()) + ["all"], default="all")
    args = parser.parse_args()

    n_threads = setup_threads(N_THREADS)
    X, x_version, x_hash = load_verified("features_X.parquet")
    y, y_version, _ = load_verified("targets_y.parquet")
    X = X.set_index("Datetime").sort_index()
    y = y.set_index("Datetime").sort_index()
    folds, test_idx = walk_forward_splits(X.index)
    validate_splits(folds, test_idx)

    Path("studies").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    model_names = list(OBJECTIVES.keys()) if args.model == "all" else [args.model]
    rows = []
    for name in model_names:
        study = run_model(name, X, y, folds, x_version, x_hash, n_threads)
        rows.append({"model": name, "best_balanced_acc": study.best_value, "best_params": study.best_params})
        print(f"{name}: best_balanced_acc={study.best_value:.4f} best_params={study.best_params}")

    df = pd.DataFrame(rows).sort_values("best_balanced_acc", ascending=False)
    out_path = Path("results/other_models_v1.csv")
    if out_path.exists():
        existing = pd.read_csv(out_path)
        existing = existing[~existing["model"].isin(df["model"])]
        df = pd.concat([existing, df], ignore_index=True).sort_values("best_balanced_acc", ascending=False)
    df.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")
    print(df.to_string(index=False))
    print("\nReference: LightGBM (FAZ 5) CV mean balanced_accuracy = 0.6630")


if __name__ == "__main__":
    main()
