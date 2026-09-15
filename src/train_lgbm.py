"""FAZ 5: LightGBM + Optuna hyperparameter search -- the primary reference
model. On ~211-feature, ~50K-row tabular data, gradient boosting is
expected to beat both the persistence baselines (FAZ 4) and any later
neural net (FAZ 6); FAZ 6's job is to try to beat THIS, not the other way
around.

CLI:
    python -m src.train_lgbm

Pruning note: MedianPruner(n_warmup_steps=10) only makes sense against a
per-boosting-ROUND metric (10 rounds is a sensible warmup on a search
space going up to n_estimators=3000) -- not against a per-FOLD metric,
since there are only 5 folds and warmup=10 would disable pruning
entirely. So each trial first fits fold 5 (the largest, most recent-
history train set) with a per-round pruning callback reporting AUC; a
trial that's clearly worse than the study's running median gets killed
there, before paying for the other 4 folds. A trial that survives the
probe is then fit on the remaining folds too, and the OBJECTIVE Optuna
actually optimizes is always the true mean balanced_accuracy across all
5 folds -- the probe only decides whether a trial is worth finishing.
"""

from __future__ import annotations

import logging
import platform
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sklearn.metrics import balanced_accuracy_score

from src.data_io import load_verified
from src.runtime import setup_threads
from src.splits import walk_forward_splits, validate_splits
from src.tracking import init_experiment, log_standard_params

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

STORAGE = "sqlite:///studies/lgbm_v1.db"
STUDY_NAME = "lgbm_v1"
TARGET_COL = "target_direction_binary"
N_THREADS = 8
EARLY_STOPPING_ROUNDS = 100
N_TRIALS = 100


def _pruning_callback(trial: optuna.Trial):
    def callback(env: lgb.callback.CallbackEnv) -> None:
        for dataset_name, _eval_name, value, _is_higher_better in env.evaluation_result_list:
            if dataset_name == "valid_0":
                trial.report(value, env.iteration)
                break
        if trial.should_prune():
            raise optuna.TrialPruned(f"pruned at boosting round {env.iteration}")
    callback.order = 10
    return callback


def _fit_fold(params: dict, fixed: dict, X, y, train_idx, val_idx, extra_callbacks=None):
    X_train, X_val = X.loc[train_idx], X.loc[val_idx]
    y_train, y_val = y.loc[train_idx, TARGET_COL], y.loc[val_idx, TARGET_COL]
    model = lgb.LGBMClassifier(**params, **fixed)
    callbacks = [lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)]
    if extra_callbacks:
        callbacks += extra_callbacks
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], eval_metric="auc", callbacks=callbacks)
    bacc = balanced_accuracy_score(y_val, model.predict(X_val))
    return model, bacc


def make_objective(X, y, folds):
    def objective(trial: optuna.Trial) -> float:
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 300, 3000),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 255),
            max_depth=trial.suggest_int("max_depth", 3, 12),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 200),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 10, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 10, log=True),
        )
        fixed = dict(
            n_jobs=N_THREADS, class_weight="balanced", objective="binary",
            random_state=42, subsample_freq=1, verbosity=-1,
        )

        _model, probe_bacc = _fit_fold(params, fixed, X, y, *folds[-1], extra_callbacks=[_pruning_callback(trial)])
        fold_scores = [probe_bacc]
        for train_idx, val_idx in folds[:-1]:
            _model, bacc = _fit_fold(params, fixed, X, y, train_idx, val_idx)
            fold_scores.append(bacc)

        return float(np.mean(fold_scores))

    return objective


def run() -> tuple[optuna.Study, str, str]:
    n_threads = setup_threads(N_THREADS)
    X, x_version, x_hash = load_verified("features_X.parquet")
    y, y_version, _ = load_verified("targets_y.parquet")
    assert x_version == y_version
    X = X.set_index("Datetime").sort_index()
    y = y.set_index("Datetime").sort_index()
    folds, test_idx = walk_forward_splits(X.index)
    validate_splits(folds, test_idx)

    Path("studies").mkdir(exist_ok=True)
    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=STORAGE,
        load_if_exists=True,
        direction="maximize",
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(n_warmup_steps=10),
    )
    n_done = len([t for t in study.trials if t.state.is_finished()])
    remaining = max(0, N_TRIALS - n_done)
    logger.info("Study %s: %d/%d trials already done, running %d more", STUDY_NAME, n_done, N_TRIALS, remaining)

    init_experiment()
    import mlflow
    with mlflow.start_run(run_name="train_lgbm_optuna"):
        log_standard_params(x_version, x_hash, n_threads, {"n_folds": len(folds), "embargo_hours": 240, "test_frac": 0.15})
        if remaining > 0:
            study.optimize(make_objective(X, y, folds), n_trials=remaining, show_progress_bar=True)
        mlflow.log_metric("best_balanced_accuracy", study.best_value)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})

    return study, x_version, x_hash


def report_feature_importance(study: optuna.Study, X, y, folds, top_n: int = 30) -> None:
    best_params = study.best_params
    fixed = dict(n_jobs=N_THREADS, class_weight="balanced", objective="binary", random_state=42, subsample_freq=1, verbosity=-1)
    model, bacc = _fit_fold(best_params, fixed, X, y, *folds[-1])
    logger.info("Final model (best params, fold 5): balanced_accuracy=%.4f", bacc)

    importances = (
        __import__("pandas").Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    )
    print(f"\n=== Top {top_n} features (LightGBM gain-based importance, fold 5 refit) ===")
    print(importances.head(top_n).to_string())

    if "kgup_minus_load_forecast" in importances.index:
        rank = importances.index.get_loc("kgup_minus_load_forecast") + 1
        print(f"\nkgup_minus_load_forecast rank: {rank} / {len(importances)} (importance={importances['kgup_minus_load_forecast']:.1f})")
        if rank > 10:
            print("WARNING: expected in top 10 -- check for a feature-engineering regression if this is unexpected.")


if __name__ == "__main__":
    study, x_version, x_hash = run()

    Path("results").mkdir(exist_ok=True)
    trials_df = study.trials_dataframe()
    trials_df.to_csv("results/lgbm_v1.csv", index=False)
    print(f"\nWrote results/lgbm_v1.csv ({len(trials_df)} trials)")

    print(f"\nBest value (mean balanced_accuracy across 5 folds): {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")

    X, _, _ = load_verified("features_X.parquet")
    y, _, _ = load_verified("targets_y.parquet")
    X = X.set_index("Datetime").sort_index()
    y = y.set_index("Datetime").sort_index()
    folds, test_idx = walk_forward_splits(X.index)
    report_feature_importance(study, X, y, folds)

    print("\nReminder: commit the study DB and results:")
    print('  git add studies/lgbm_v1.db results/lgbm_v1.csv && git commit -m "..."')
