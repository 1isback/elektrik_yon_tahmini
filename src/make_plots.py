"""Diagnostic plots for layer 1 (CatBoost) test-set performance, and for
the layer-2 lead-time finding. Written to plots/ (created if needed).

Also serves as the accuracy-research script: computes calibration,
confusion breakdown, and error characteristics to understand WHERE
layer 1's ~0.67-0.68 balanced accuracy ceiling comes from.

CLI:
    python -m src.make_plots
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)

from src.data_io import load_verified
from src.runtime import setup_threads
from src.splits import EMBARGO_HOURS, walk_forward_splits, validate_splits

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

PLOTS_DIR = Path("plots")
TARGET_COL = "target_direction_binary"
N_THREADS = 8


def fit_final_layer1(X, y, folds, test_idx):
    pool_idx = X.index[X.index < test_idx.min()]
    eval_size = len(folds[-1][1])
    eval_idx = pool_idx[-eval_size:]
    train_idx = pool_idx[: -(eval_size + EMBARGO_HOURS)]

    cat_params = optuna.load_study(study_name="catboost_v1", storage="sqlite:///studies/catboost_v1.db").best_params
    model = CatBoostClassifier(
        **cat_params, auto_class_weights="Balanced", thread_count=N_THREADS,
        random_seed=42, verbose=False, early_stopping_rounds=100,
    )
    model.fit(X.loc[train_idx], y.loc[train_idx, TARGET_COL],
              eval_set=(X.loc[eval_idx], y.loc[eval_idx, TARGET_COL]))
    return model


def plot_confusion_matrix(y_true, y_pred, path: Path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["YAT/DENGEDE (0)", "YAL (1)"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Layer 1 (CatBoost) -- Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc_pr(y_true, y_score, path_roc: Path, path_pr: Path):
    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_predictions(y_true, y_score, ax=ax, name="CatBoost")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="chance")
    ax.set_title(f"ROC Curve (AUC={roc_auc_score(y_true, y_score):.3f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path_roc, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    PrecisionRecallDisplay.from_predictions(y_true, y_score, ax=ax, name="CatBoost")
    ax.set_title("Precision-Recall Curve")
    fig.tight_layout()
    fig.savefig(path_pr, dpi=150)
    plt.close(fig)


def plot_calibration(y_true, y_score, path: Path):
    frac_pos, mean_pred = calibration_curve(y_true, y_score, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(mean_pred, frac_pos, marker="o", label="CatBoost")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency of YAL")
    ax.set_title("Calibration Curve (Test, 10 quantile bins)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_probability_histogram(y_true, y_score, path: Path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(y_score[y_true == 1], bins=40, alpha=0.6, label="actual YAL", color="tab:blue")
    ax.hist(y_score[y_true == 0], bins=40, alpha=0.6, label="actual YAT/DENGEDE", color="tab:orange")
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Predicted P(YAL)")
    ax.set_ylabel("Count")
    ax.set_title("Predicted Probability Distribution by True Class (Test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_feature_importance(model, feature_names, path: Path, top_n: int = 25):
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(7, 8))
    importances.iloc[::-1].plot.barh(ax=ax, color="tab:blue")
    ax.set_title(f"Top {top_n} Feature Importances (CatBoost, final model)")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return importances


def plot_monthly_accuracy(y_true, y_pred, index, path: Path):
    monthly = pd.DataFrame({"y_true": y_true, "y_pred": y_pred}, index=index)
    scores = monthly.groupby(monthly.index.to_period("M")).apply(
        lambda g: balanced_accuracy_score(g["y_true"], g["y_pred"])
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    scores.plot(kind="bar", ax=ax, color="tab:blue")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="chance")
    ax.axhline(scores.mean(), color="tab:red", linestyle=":", linewidth=1, label=f"mean={scores.mean():.3f}")
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Monthly Test Balanced Accuracy (concept drift check)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return scores


def plot_hourly_accuracy(y_true, y_pred, index, path: Path):
    hourly = pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "hour": index.hour})
    scores = hourly.groupby("hour").apply(lambda g: balanced_accuracy_score(g["y_true"], g["y_pred"]))
    fig, ax = plt.subplots(figsize=(9, 4))
    scores.plot(kind="bar", ax=ax, color="tab:blue")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Balanced Accuracy by Hour of Day (Test)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return scores


def plot_error_by_margin(y_true, y_pred, nettalimat, path: Path):
    """Are errors concentrated near NetTalimat ~ 0 (genuinely ambiguous
    hours) or spread evenly? Bins |NetTalimat| and plots accuracy per bin.
    """
    correct = (y_true == y_pred).astype(int)
    abs_nds = nettalimat.abs()
    bins = pd.qcut(abs_nds, 10, duplicates="drop")
    acc_by_bin = pd.DataFrame({"correct": correct, "bin": bins}).groupby("bin", observed=True)["correct"].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    acc_by_bin.plot(kind="bar", ax=ax, color="tab:blue")
    ax.set_xlabel("|NetTalimat| decile (low=near zero/ambiguous, high=clear-cut)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs. |NetTalimat| Magnitude (Test) -- are errors near the decision boundary?")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return acc_by_bin


def plot_layer2_lead_time_comparison(path: Path):
    df = pd.read_csv("results/layer2_recent_v1.csv") if False else None  # placeholder, real data below
    # Hardcoded from the verified src/train_layer2_recent.py run (see git log) --
    # re-derive live if the script is re-run with different data.
    leads = [1, 2, 3, 6, 12, 18, 24]
    layer2 = [0.6999, 0.6927, 0.6813, 0.6704, 0.6617, 0.6548, 0.6528]
    layer1 = [0.6761, 0.6760, 0.6759, 0.6761, 0.6759, 0.6760, 0.6761]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(leads, layer2, marker="o", label="Layer 2 (recent-data meta-model)", color="tab:blue")
    ax.plot(leads, layer1, marker="s", label="Layer 1 alone", color="tab:orange")
    ax.axvspan(0.5, 3.5, alpha=0.1, color="tab:green", label="recommended layer-2 zone (<=3h)")
    ax.set_xlabel("Lead time (hours before delivery)")
    ax.set_ylabel("Balanced accuracy (test)")
    ax.set_title("Layer 2 vs Layer 1 by Lead Time")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run() -> None:
    setup_threads(N_THREADS)
    PLOTS_DIR.mkdir(exist_ok=True)

    X, x_version, _ = load_verified("features_X.parquet")
    y, y_version, _ = load_verified("targets_y.parquet")
    full = pd.read_parquet("data/processed/dataset_full.parquet").set_index("Datetime").sort_index()
    X = X.set_index("Datetime").sort_index()
    y = y.set_index("Datetime").sort_index()
    folds, test_idx = walk_forward_splits(X.index)
    validate_splits(folds, test_idx)

    logger.info("Fitting final layer-1 CatBoost model...")
    model = fit_final_layer1(X, y, folds, test_idx)

    X_test = X.loc[test_idx]
    y_test = y.loc[test_idx, TARGET_COL]
    y_score = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    logger.info("Test balanced_accuracy: %.4f", balanced_accuracy_score(y_test, y_pred))

    plot_confusion_matrix(y_test, y_pred, PLOTS_DIR / "01_confusion_matrix.png")
    plot_roc_pr(y_test, y_score, PLOTS_DIR / "02_roc_curve.png", PLOTS_DIR / "03_pr_curve.png")
    plot_calibration(y_test, y_score, PLOTS_DIR / "04_calibration_curve.png")
    plot_probability_histogram(y_test.to_numpy(), y_score, PLOTS_DIR / "05_probability_histogram.png")
    importances = plot_feature_importance(model, X.columns, PLOTS_DIR / "06_feature_importance.png")
    monthly_scores = plot_monthly_accuracy(y_test.to_numpy(), y_pred, test_idx, PLOTS_DIR / "07_monthly_accuracy.png")
    hourly_scores = plot_hourly_accuracy(y_test.to_numpy(), y_pred, test_idx, PLOTS_DIR / "08_hourly_accuracy.png")
    margin_scores = plot_error_by_margin(y_test.to_numpy(), y_pred, full.loc[test_idx, "NetTalimat"], PLOTS_DIR / "09_accuracy_by_margin.png")
    plot_layer2_lead_time_comparison(PLOTS_DIR / "10_layer2_lead_time_comparison.png")

    logger.info("Wrote 10 plots to %s", PLOTS_DIR)
    logger.info("Accuracy by |NetTalimat| decile (lowest=hardest, near-zero cases):\n%s", margin_scores)
    logger.info("kgup_minus_load_forecast rank in importances: %d",
                importances.index.get_loc("kgup_minus_load_forecast") + 1 if "kgup_minus_load_forecast" in importances.index else -1)


if __name__ == "__main__":
    run()
