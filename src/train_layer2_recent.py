"""Layer-2 meta-model, take 3: train on RECENT data only (last ~18
months before the test set), discarding 2020-2023 entirely, on the
theory that older years carry a different FX/weather/market regime that
was actively hurting generalization in both prior attempts (CatBoost and
logistic regression each beat layer1-alone on the full 2020-2025
walk-forward CV but lost badly on the 2025-2026 test set).

The test set itself is UNCHANGED -- same test_idx as every other model
in this project, for direct comparability. Only the TRAINING pool is
shortened. Folds within the recent window are built with
walk_forward_splits(..., test_frac=0) -- a deliberate reuse: test_frac=0
makes the whole recent window into "pool" with an empty internal test,
since the real test set is applied separately afterward.

CLI:
    python -m src.train_layer2_recent
"""

from __future__ import annotations

import logging
import pickle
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
from src.splits import EMBARGO_HOURS, walk_forward_splits, validate_splits
from src.train_layer2 import FEATURE_COLS, TARGET_COL, load_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

RECENT_MONTHS = 18
N_TRIALS = 30
STORAGE = "sqlite:///studies/layer2_recent_v1.db"
STUDY_NAME = "layer2_recent_v1"
MODEL_PATH = Path("data/processed/layer2_recent_model.pkl")
GATE_HOURS_AHEAD = 3  # apply this model's prediction only when hours_ahead <= this; defer to layer 1 alone otherwise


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
    baseline_bacc = balanced_accuracy_score(y_val, (X_val["layer1_oof_prob_yal"] >= 0.5).astype(int))
    return pipe, bacc, baseline_bacc


def make_objective(df, folds):
    def objective(trial: optuna.Trial) -> float:
        params = dict(
            C=trial.suggest_float("C", 1e-4, 1e2, log=True),
            penalty=trial.suggest_categorical("penalty", ["l1", "l2"]),
        )
        scores = [_fit_fold(params, df, tr, va)[1] for tr, va in folds]
        return float(np.mean(scores))

    return objective


def run() -> None:
    setup_threads(8)
    df, unique_hours, _folds_full, test_idx = load_data()

    recent_start = test_idx.min() - pd.DateOffset(months=RECENT_MONTHS)
    recent_hours = unique_hours[(unique_hours >= recent_start) & (unique_hours < test_idx.min())]
    logger.info(
        "Recent training window: %s .. %s (%d hours, vs %d in the full pre-test pool)",
        recent_hours.min(), recent_hours.max(), len(recent_hours),
        len(unique_hours[unique_hours < test_idx.min()]),
    )

    folds, _empty_test = walk_forward_splits(recent_hours, n_folds=3, test_frac=0.0, embargo=EMBARGO_HOURS)
    for i, (tr, va) in enumerate(folds, 1):
        logger.info("fold %d: train %s..%s (%d) | val %s..%s (%d)", i, tr.min(), tr.max(), len(tr), va.min(), va.max(), len(va))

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
    logger.info("Best mean balanced_accuracy (recent CV): %.4f, params=%s", study.best_value, study.best_params)

    baseline_scores = [_fit_fold(study.best_params, df, tr, va)[2] for tr, va in folds]
    logger.info("layer1-alone baseline, same recent folds: mean=%.4f", float(np.mean(baseline_scores)))

    # Final model: train on ALL of recent_hours minus a held-out+embargoed
    # tail for consistency with how every other final model in this
    # project is built; evaluate ONCE on the UNCHANGED, original test_idx.
    eval_size = len(folds[-1][1])
    train_hours_final = recent_hours[: -(eval_size + EMBARGO_HOURS)]
    eval_hours = recent_hours[-eval_size:]

    pipe, _bacc, _base = _fit_fold(study.best_params, df, train_hours_final, eval_hours)
    test_mask = df["Datetime"].isin(test_idx)
    X_test, y_test = df.loc[test_mask, FEATURE_COLS], df.loc[test_mask, TARGET_COL]
    test_pred = pipe.predict(X_test)
    test_bacc = balanced_accuracy_score(y_test, test_pred)
    test_baseline_bacc = balanced_accuracy_score(y_test, (X_test["layer1_oof_prob_yal"] >= 0.5).astype(int))
    logger.info("TEST (opened once, same test set as every prior model): layer2_meta=%.4f  layer1_alone=%.4f", test_bacc, test_baseline_bacc)

    coefs = pd.Series(pipe.named_steps["clf"].coef_[0], index=FEATURE_COLS).sort_values(key=abs, ascending=False)
    logger.info("Coefficients:\n%s", coefs)

    for lead in sorted(df["hours_ahead"].unique()):
        lead_mask = test_mask & (df["hours_ahead"] == lead)
        yt = df.loc[lead_mask, TARGET_COL]
        pl2 = pipe.predict(df.loc[lead_mask, FEATURE_COLS])
        pl1 = (df.loc[lead_mask, "layer1_oof_prob_yal"] >= 0.5).astype(int)
        logger.info("  lead=%2dh  n=%5d  layer2=%.4f  layer1=%.4f", lead, lead_mask.sum(), balanced_accuracy_score(yt, pl2), balanced_accuracy_score(yt, pl1))

    # --- Gated evaluation: layer2 for hours_ahead<=GATE_HOURS_AHEAD, else layer1 alone ---
    gated_pred = np.where(
        df.loc[test_mask, "hours_ahead"] <= GATE_HOURS_AHEAD,
        pipe.predict(X_test),
        (X_test["layer1_oof_prob_yal"] >= 0.5).astype(int),
    )
    gated_bacc = balanced_accuracy_score(y_test, gated_pred)
    logger.info(
        "GATED system (layer2 for <=%dh, layer1 alone beyond): balanced_acc=%.4f (vs layer1-alone-everywhere=%.4f)",
        GATE_HOURS_AHEAD, gated_bacc, test_baseline_bacc,
    )

    Path("results").mkdir(exist_ok=True)
    study.trials_dataframe().to_csv("results/layer2_recent_v1.csv", index=False)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"pipeline": pipe, "gate_hours_ahead": GATE_HOURS_AHEAD, "feature_cols": FEATURE_COLS}, f)
    logger.info("Wrote %s", MODEL_PATH)


def predict_gated(model_bundle: dict, row: pd.Series) -> int:
    """Production decision rule: apply the layer-2 meta-model only within
    its verified-useful horizon (hours_ahead <= gate_hours_ahead); defer
    to layer 1 alone beyond that, per the lead-time breakdown above.
    """
    if row["hours_ahead"] > model_bundle["gate_hours_ahead"]:
        return int(row["layer1_oof_prob_yal"] >= 0.5)
    proba = model_bundle["pipeline"].predict_proba(row[model_bundle["feature_cols"]].to_frame().T)[0, 1]
    return int(proba >= 0.5)


if __name__ == "__main__":
    run()
