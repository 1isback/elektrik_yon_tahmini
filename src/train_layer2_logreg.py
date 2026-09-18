"""Layer-2 meta-model, take 2: logistic regression instead of CatBoost.
src/train_layer2.py's CatBoost version beat the layer1-alone baseline on
CV (0.6784 vs 0.6560) but LOST to it on the real test set (0.6110 vs
0.6735) -- a flexible tree model overfit period-specific patterns in the
GIP/consumption live features that didn't hold up out of sample. A
linear model has much less room to do that; if even logistic regression
can't robustly beat layer1_oof_prob_yal alone, that's a stronger signal
the live features don't carry enough robust value in this feature
design, rather than just "the model was too flexible."

Same split discipline as train_layer2.py: walk-forward on UNIQUE hours,
every lead-time row for an hour follows it into the same split.

CLI:
    python -m src.train_layer2_logreg
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from optuna.samplers import TPESampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer

from src.runtime import setup_threads
from src.splits import EMBARGO_HOURS
from src.train_layer2 import FEATURE_COLS, TARGET_COL, load_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

N_THREADS = 8
N_TRIALS = 30
STORAGE = "sqlite:///studies/layer2_logreg_v1.db"
STUDY_NAME = "layer2_logreg_v1"


def _fit_fold(params: dict, df: pd.DataFrame, train_hours: pd.DatetimeIndex, val_hours: pd.DatetimeIndex):
    train_mask = df["Datetime"].isin(train_hours)
    val_mask = df["Datetime"].isin(val_hours)
    X_train, y_train = df.loc[train_mask, FEATURE_COLS], df.loc[train_mask, TARGET_COL]
    X_val, y_val = df.loc[val_mask, FEATURE_COLS], df.loc[val_mask, TARGET_COL]

    pipe = Pipeline([
        ("qt", QuantileTransformer(output_distribution="normal")),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, solver="liblinear", **params)),
    ])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_val)
    bacc = balanced_accuracy_score(y_val, pred)
    baseline_pred = (X_val["layer1_oof_prob_yal"] >= 0.5).astype(int)
    baseline_bacc = balanced_accuracy_score(y_val, baseline_pred)
    return pipe, bacc, baseline_bacc


def make_objective(df: pd.DataFrame, folds):
    def objective(trial: optuna.Trial) -> float:
        params = dict(
            C=trial.suggest_float("C", 1e-4, 1e2, log=True),
            penalty=trial.suggest_categorical("penalty", ["l1", "l2"]),
        )
        scores = []
        for train_hours, val_hours in folds:
            _pipe, bacc, _base = _fit_fold(params, df, train_hours, val_hours)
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
        _pipe, bacc, base_bacc = _fit_fold(study.best_params, df, train_hours, val_hours)
        baseline_scores.append(base_bacc)
    logger.info("layer1-alone baseline, same folds: mean=%.4f", float(np.mean(baseline_scores)))

    pool_hours = unique_hours[unique_hours < test_idx.min()]
    eval_size = len(folds[-1][1])
    eval_hours = pool_hours[-eval_size:]
    train_hours_final = pool_hours[: -(eval_size + EMBARGO_HOURS)]

    pipe, _bacc, _base = _fit_fold(study.best_params, df, train_hours_final, eval_hours)
    test_mask = df["Datetime"].isin(test_idx)
    X_test, y_test = df.loc[test_mask, FEATURE_COLS], df.loc[test_mask, TARGET_COL]
    test_pred = pipe.predict(X_test)
    test_bacc = balanced_accuracy_score(y_test, test_pred)
    test_baseline_pred = (X_test["layer1_oof_prob_yal"] >= 0.5).astype(int)
    test_baseline_bacc = balanced_accuracy_score(y_test, test_baseline_pred)
    logger.info("TEST (opened once): layer2_meta=%.4f  layer1_alone=%.4f", test_bacc, test_baseline_bacc)

    coefs = pd.Series(pipe.named_steps["clf"].coef_[0], index=FEATURE_COLS).sort_values(key=abs, ascending=False)
    logger.info("Logistic regression coefficients (standardized via QuantileTransformer):\n%s", coefs)

    for lead in sorted(df["hours_ahead"].unique()):
        lead_mask = test_mask & (df["hours_ahead"] == lead)
        yt = df.loc[lead_mask, TARGET_COL]
        pl2 = pipe.predict(df.loc[lead_mask, FEATURE_COLS])
        pl1 = (df.loc[lead_mask, "layer1_oof_prob_yal"] >= 0.5).astype(int)
        logger.info(
            "  lead=%2dh  n=%5d  layer2=%.4f  layer1=%.4f",
            lead, lead_mask.sum(), balanced_accuracy_score(yt, pl2), balanced_accuracy_score(yt, pl1),
        )

    Path("results").mkdir(exist_ok=True)
    study.trials_dataframe().to_csv("results/layer2_logreg_v1.csv", index=False)


if __name__ == "__main__":
    run()
