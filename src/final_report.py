"""FAZ 7: final report. The test set is opened here for the FIRST AND ONLY
TIME -- nothing here should ever feed back into model/hyperparameter
selection. Run this once, read the results, done.

CLI:
    python -m src.final_report
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.utils.class_weight import compute_sample_weight

import lightgbm as lgb

from src.data_io import load_verified
from src.metrics import compute_metrics, economic_score, hourly_breakdown
from src.runtime import setup_threads
from src.splits import walk_forward_splits, validate_splits
from src.train_lgbm import STORAGE as LGBM_STORAGE, STUDY_NAME as LGBM_STUDY, _fit_fold as _fit_lgbm_fold
from src.train_mlp import STORAGE as MLP_STORAGE, STUDY_NAME as MLP_STUDY

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

TARGET_COL = "target_direction_binary"
SEEDS = [0, 1, 2, 3, 4]
N_THREADS = 8


def _fit_mlp_fold(params: dict, seed: int, X, y, train_idx, val_idx):
    X_train, X_val = X.loc[train_idx], X.loc[val_idx]
    y_train, y_val = y.loc[train_idx, TARGET_COL], y.loc[val_idx, TARGET_COL]
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("qt", QuantileTransformer(output_distribution="normal")),
        ("clf", MLPClassifier(
            hidden_layer_sizes=params["hidden_layer_sizes"],
            alpha=params["alpha"],
            learning_rate_init=params["learning_rate_init"],
            batch_size=params["batch_size"],
            early_stopping=True,
            n_iter_no_change=15,
            max_iter=500,
            random_state=seed,
        )),
    ])
    sample_weight = compute_sample_weight("balanced", y_train)
    pipe.fit(X_train, y_train, clf__sample_weight=sample_weight)
    from sklearn.metrics import balanced_accuracy_score
    pred = pipe.predict(X_val)
    return pipe, balanced_accuracy_score(y_val, pred)


def seed_variance(best_lgbm_params: dict, best_mlp_params: dict, X, y, folds) -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        fixed = dict(n_jobs=N_THREADS, class_weight="balanced", objective="binary", random_state=seed, subsample_freq=1, verbosity=-1)
        fold_scores = [_fit_lgbm_fold(best_lgbm_params, fixed, X, y, tr, va)[1] for tr, va in folds]
        rows.append({"model": "lightgbm", "seed": seed, "mean_balanced_acc": float(np.mean(fold_scores))})
        logger.info("lightgbm seed=%d: mean_balanced_acc=%.4f", seed, rows[-1]["mean_balanced_acc"])

    mlp_hidden = {
        "128": (128,), "256": (256,), "256_128": (256, 128), "512_256": (512, 256), "256_128_64": (256, 128, 64),
    }[best_mlp_params["hidden_layer_sizes"]]
    mlp_params = {**best_mlp_params, "hidden_layer_sizes": mlp_hidden}
    for seed in SEEDS:
        fold_scores = [_fit_mlp_fold(mlp_params, seed, X, y, tr, va)[1] for tr, va in folds]
        rows.append({"model": "mlp", "seed": seed, "mean_balanced_acc": float(np.mean(fold_scores))})
        logger.info("mlp seed=%d: mean_balanced_acc=%.4f", seed, rows[-1]["mean_balanced_acc"])

    return pd.DataFrame(rows)


def fit_final_models(best_lgbm_params: dict, best_mlp_params: dict, X, y, pool_idx, eval_size: int, embargo: int):
    """Refit each model on nearly the full pool (everything before test),
    holding out only a small embargoed tail (eval_size rows, purged from
    training by `embargo` hours) for early stopping -- NOT the same rows
    used for training, unlike naively reusing all of pool for both. This
    maximizes how much pre-test history the final model actually trains
    on while keeping the early-stopping signal honest.
    """
    models = {}

    eval_idx = pool_idx[-eval_size:]
    train_idx_final = pool_idx[: -(eval_size + embargo)]

    y_train_full = y.loc[train_idx_final, TARGET_COL]
    X_train_full, X_eval = X.loc[train_idx_final], X.loc[eval_idx]
    y_eval = y.loc[eval_idx, TARGET_COL]

    lgbm_fixed = dict(n_jobs=N_THREADS, class_weight="balanced", objective="binary", random_state=42, subsample_freq=1, verbosity=-1)
    lgbm_model = lgb.LGBMClassifier(**best_lgbm_params, **lgbm_fixed)
    lgbm_model.fit(
        X_train_full, y_train_full, eval_set=[(X_eval, y_eval)], eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    models["lightgbm"] = lgbm_model

    mlp_hidden = {
        "128": (128,), "256": (256,), "256_128": (256, 128), "512_256": (512, 256), "256_128_64": (256, 128, 64),
    }[best_mlp_params["hidden_layer_sizes"]]
    mlp_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("qt", QuantileTransformer(output_distribution="normal")),
        ("clf", MLPClassifier(
            hidden_layer_sizes=mlp_hidden, alpha=best_mlp_params["alpha"],
            learning_rate_init=best_mlp_params["learning_rate_init"], batch_size=best_mlp_params["batch_size"],
            early_stopping=True, n_iter_no_change=15, max_iter=500, random_state=42,
        )),
    ])
    sw = compute_sample_weight("balanced", y_train_full)
    mlp_pipe.fit(X_train_full, y_train_full, clf__sample_weight=sw)
    models["mlp"] = mlp_pipe

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(np.zeros((len(y_train_full), 1)), y_train_full)
    models["majority_class"] = dummy

    logreg_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("qt", QuantileTransformer(output_distribution="normal")),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=2000)),
    ])
    logreg_pipe.fit(X_train_full, y_train_full)
    models["logistic_regression"] = logreg_pipe

    return models


def predict_model(name: str, model, X_test) -> np.ndarray:
    if name == "majority_class":
        return model.predict(np.zeros((len(X_test), 1)))
    if name in ("direction_lag168", "direction_lag24"):
        col = "direction_lag168" if name == "direction_lag168" else "direction_lag24"
        return X_test[col].to_numpy(dtype=int)
    return model.predict(X_test)


def run() -> None:
    n_threads = setup_threads(N_THREADS)
    X, x_version, x_hash = load_verified("features_X.parquet")
    y, y_version, _ = load_verified("targets_y.parquet")
    X = X.set_index("Datetime").sort_index()
    y = y.set_index("Datetime").sort_index()
    folds, test_idx = walk_forward_splits(X.index)
    validate_splits(folds, test_idx)
    pool_idx = X.index[X.index < test_idx.min()]

    lgbm_study = optuna.load_study(study_name=LGBM_STUDY, storage=LGBM_STORAGE)
    mlp_study = optuna.load_study(study_name=MLP_STUDY, storage=MLP_STORAGE)
    best_lgbm_params = lgbm_study.best_params
    best_mlp_params = mlp_study.best_params
    logger.info("Loaded best_lgbm_params=%s", best_lgbm_params)
    logger.info("Loaded best_mlp_params=%s", best_mlp_params)

    # --- 7a: seed variance (still CV-only, no test) ---
    logger.info("=== 7a: seed variance (5 seeds, 5-fold CV mean, no test) ===")
    variance_df = seed_variance(best_lgbm_params, best_mlp_params, X, y, folds)
    Path("results").mkdir(exist_ok=True)
    variance_df.to_csv("results/seed_variance.csv", index=False)
    variance_summary = variance_df.groupby("model")["mean_balanced_acc"].agg(["mean", "std"])
    logger.info("Seed variance summary:\n%s", variance_summary)

    # --- 7b: open the test set, first and only time ---
    logger.info("=== 7b: TEST SET EVALUATION (first and only time) ===")
    from src.splits import EMBARGO_HOURS
    eval_size = len(folds[-1][1])
    final_models = fit_final_models(best_lgbm_params, best_mlp_params, X, y, pool_idx, eval_size, EMBARGO_HOURS)

    X_test, y_test = X.loc[test_idx], y.loc[test_idx, TARGET_COL]
    spread_test = y.loc[test_idx, "smf_ptf_spread"]

    comparison_rows = []
    for name in ["majority_class", "direction_lag168", "direction_lag24", "logistic_regression", "mlp", "lightgbm"]:
        model = final_models.get(name)
        pred = predict_model(name, model, X_test)
        score = None
        if name in ("logistic_regression", "mlp", "lightgbm"):
            score = model.predict_proba(X_test)[:, 1]
        m = compute_metrics(y_test, pred, score)
        econ = economic_score(y_test, pred, spread_test)
        comparison_rows.append({
            "model": name, "balanced_acc": m["balanced_accuracy"], "macro_f1": m["macro_f1"],
            "mcc": m["mcc"], "roc_auc": m["roc_auc"], "economic_score": econ,
        })
        logger.info("TEST %-22s balanced_acc=%.4f econ=%.4f", name, m["balanced_accuracy"], econ)

    comparison_df = pd.DataFrame(comparison_rows).sort_values("balanced_acc", ascending=False)
    comparison_df.to_csv("results/test_comparison.csv", index=False)

    # --- monthly drift check (best model = lightgbm) ---
    lgbm_pred_test = final_models["lightgbm"].predict(X_test)
    monthly = pd.DataFrame({"y_true": y_test.to_numpy(), "y_pred": lgbm_pred_test}, index=test_idx)
    from sklearn.metrics import balanced_accuracy_score
    monthly_bacc = monthly.groupby(monthly.index.to_period("M")).apply(
        lambda g: balanced_accuracy_score(g["y_true"], g["y_pred"])
    )
    monthly_bacc.to_csv("results/test_monthly_balanced_acc.csv", header=["balanced_acc"])
    logger.info("Monthly test balanced_accuracy (concept drift check):\n%s", monthly_bacc)

    # --- confusion matrix + hourly breakdown (lightgbm) ---
    lgbm_metrics = compute_metrics(y_test, lgbm_pred_test, final_models["lightgbm"].predict_proba(X_test)[:, 1])
    hourly = hourly_breakdown(y_test, lgbm_pred_test, test_idx)
    hourly.to_csv("results/test_hourly_breakdown.csv", index=False)

    # --- top-30 feature importance (final lightgbm, fit on full pool) ---
    importances = pd.Series(final_models["lightgbm"].feature_importances_, index=X.columns).sort_values(ascending=False)
    importances.head(30).to_csv("results/final_feature_importance.csv", header=["importance"])
    kmlf_rank = importances.index.get_loc("kgup_minus_load_forecast") + 1 if "kgup_minus_load_forecast" in importances.index else None

    # --- write final_report.md ---
    lines = []
    lines.append("# FAZ 7 Final Report\n")
    lines.append(f"data_version={x_version}, data_sha256={x_hash[:16]}, n_threads={n_threads}\n")
    lines.append("\n## Seed variance (5 seeds, 5-fold CV mean, test set NOT used)\n")
    lines.append(f"```\n{variance_summary.to_string()}\n```")
    lines.append("\n\n## Test set comparison (opened once, FAZ 7 only)\n")
    lines.append(f"```\n{comparison_df.to_string(index=False)}\n```")
    lines.append("\n\n## Monthly balanced_accuracy on test (LightGBM, concept drift check)\n")
    lines.append(f"```\n{monthly_bacc.to_string()}\n```")
    lines.append("\n\n## Confusion matrix (LightGBM, test)\n")
    lines.append(f"```\n{np.array(lgbm_metrics['confusion_matrix'])}\n```\n")
    lines.append("\n## Hourly breakdown (LightGBM, test)\n")
    lines.append(f"```\n{hourly.to_string(index=False)}\n```")
    lines.append("\n\n## Top 30 feature importance (final LightGBM, full pool fit)\n")
    lines.append(f"```\n{importances.head(30).to_string()}\n```")
    if kmlf_rank:
        lines.append(f"\n\nkgup_minus_load_forecast rank: {kmlf_rank} / {len(importances)}\n")
    lines.append(f"\n\n## Final shapes\nfeatures_X: {X.shape}, targets_y: {y.shape}\n")
    lines.append(f"dtypes: {X.dtypes.value_counts().to_dict()}\n")

    Path("results/final_report.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote results/final_report.md")


if __name__ == "__main__":
    run()
