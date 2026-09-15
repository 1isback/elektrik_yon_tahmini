"""FAZ 8 validation: leakage scan, chronological 70/15/15 split, baseline
comparison, feature importance, and a final shape/dtype/column report.

CLI:
    python -m src.validate

Reads data/processed/{dataset_full,features_X,targets_y}.parquet (see
src/build.py). Does not modify any file -- pure report, printed to
stdout and logged.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import FEATURES_PATH, FULL_DATASET_PATH, LEAKY, TARGETS_PATH, compute_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Substrings that mark a column as derived from a LEAKY (realized-only)
# source. A feature column matching one of these must also carry an
# explicit lag/roll/diff marker in its name, or it's flagged as suspected
# leakage -- a column named e.g. "gunes_urt" would never legitimately
# appear in features_X (it should be "dev_gunes_lag24" or similar).
LEAKY_SOURCE_MARKERS = ["tuketim", "consumption", "smf", "nettalimat", "nds", "_urt", "yal_yat", "yal_", "yat_"]
SAFE_NAME_MARKERS = [
    "lag", "roll", "diff", "shift", "ewm", "ratio", "run", "forecast", "planned",
    "_son_kgup", "kgup_", "same_hour",
]
# Day-ahead-known raw columns that legitimately match a LEAKY_SOURCE_MARKERS
# substring (e.g. "Tahmin_Tuketim" contains "tuketim") but are safe as-is --
# see src/market_feats.py's module docstring.
KNOWN_SAFE_RAW_COLUMNS = ["Tahmin_Tuketim", "PTF"]


def leakage_scan(feature_cols: list[str]) -> list[str]:
    suspects = []
    for col in feature_cols:
        if col in KNOWN_SAFE_RAW_COLUMNS:
            continue
        lc = col.lower()
        if any(marker in lc for marker in LEAKY_SOURCE_MARKERS) and not any(safe in lc for safe in SAFE_NAME_MARKERS):
            suspects.append(col)
    return suspects


def logistic_single_column_scan(X: pd.DataFrame, y: pd.Series, threshold: float = 0.85) -> list[str]:
    """Per-feature single-variable logistic regression accuracy against
    the binary target, fit on train rows only. Flags any column alone
    predicting at >threshold accuracy on the SAME rows (in-sample, a
    conservative/strict check -- deliberately not held out, since the
    point is just to catch a column that is essentially a copy of the
    target, which shows up identically either way).
    """
    from sklearn.linear_model import LogisticRegression

    suspects = []
    valid = y.notna()
    yv = y[valid].to_numpy()
    if len(yv) == 0 or len(np.unique(yv)) < 2:
        return suspects
    for col in X.columns:
        xv = X.loc[valid, col].to_numpy(dtype=float)
        mask = ~np.isnan(xv)
        if mask.sum() < 200:
            continue
        xv_m, yv_m = xv[mask].reshape(-1, 1), yv[mask]
        if len(np.unique(yv_m)) < 2:
            continue
        clf = LogisticRegression(max_iter=200)
        clf.fit(xv_m, yv_m)
        acc = clf.score(xv_m, yv_m)
        if acc > threshold:
            suspects.append(col)
            logger.warning("logistic_single_column_scan: %s alone predicts target at %.1f%% accuracy", col, acc * 100)
    return suspects


def _impute_median(train_X: pd.DataFrame, *other_X: pd.DataFrame):
    medians = train_X.median()
    return [frame.fillna(medians) for frame in (train_X, *other_X)]


def run() -> None:
    logger.info("Loading %s, %s, %s", FULL_DATASET_PATH, FEATURES_PATH, TARGETS_PATH)
    dataset_full = pd.read_parquet(FULL_DATASET_PATH).set_index("Datetime").sort_index()
    features_X = pd.read_parquet(FEATURES_PATH).set_index("Datetime").sort_index()
    targets_y = pd.read_parquet(TARGETS_PATH).set_index("Datetime").sort_index()

    # --- Leakage scan ---
    logger.info("=== Leakage scan ===")
    structural_leaks = [c for c in features_X.columns if c in LEAKY]
    assert not structural_leaks, f"LEAKY columns present in features_X: {structural_leaks}"
    name_suspects = leakage_scan(list(features_X.columns))
    if name_suspects:
        raise AssertionError(f"Columns look leaky by name (LEAKY source, no lag/roll marker): {name_suspects}")
    logger.info("Structural + name-based leakage scan: OK (%d feature columns checked)", features_X.shape[1])

    y_binary = targets_y["target_direction_binary"]
    logistic_suspects = logistic_single_column_scan(features_X, y_binary)
    if logistic_suspects:
        raise AssertionError(f"Single-column logistic regression suspects (>85% acc alone): {logistic_suspects}")
    logger.info("Per-feature logistic-regression leakage scan: OK")

    # --- Chronological split ---
    train_end, val_end = compute_split(features_X.index)
    logger.info("=== Chronological 70/15/15 split ===")
    logger.info("train: %s .. %s", features_X.index.min(), train_end)
    logger.info("val:   %s .. %s", train_end, val_end)
    logger.info("test:  %s .. %s", val_end, features_X.index.max())

    train_mask = features_X.index <= train_end
    val_mask = (features_X.index > train_end) & (features_X.index <= val_end)
    test_mask = features_X.index > val_end

    valid_y = y_binary.notna()
    train_idx = train_mask & valid_y
    val_idx = val_mask & valid_y
    test_idx = test_mask & valid_y

    X_train, X_val, X_test = features_X[train_idx], features_X[val_idx], features_X[test_idx]
    y_train, y_val, y_test = y_binary[train_idx], y_binary[val_idx], y_binary[test_idx]
    X_train, X_val, X_test = _impute_median(X_train, X_val, X_test)

    # --- Baselines ---
    logger.info("=== Baseline comparison (target_direction_binary) ===")
    majority_class = y_train.mode().iloc[0]
    maj_val_acc = (y_val == majority_class).mean()
    maj_test_acc = (y_test == majority_class).mean()
    logger.info("majority_class (%d): val=%.4f test=%.4f", majority_class, maj_val_acc, maj_test_acc)

    direction_lag168 = dataset_full.loc[X_val.index, "direction_lag168"] if "direction_lag168" in dataset_full else None
    if direction_lag168 is not None:
        lag168_val_acc = (dataset_full.loc[X_val.index, "direction_lag168"] == y_val).mean()
        lag168_test_acc = (dataset_full.loc[X_test.index, "direction_lag168"] == y_test).mean()
        logger.info("direction_lag168 baseline: val=%.4f test=%.4f", lag168_val_acc, lag168_test_acc)

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X_train)
    X_train_s, X_val_s, X_test_s = scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test)

    logreg = LogisticRegression(max_iter=500)
    logreg.fit(X_train_s, y_train)
    logreg_val_acc = logreg.score(X_val_s, y_val)
    logreg_test_acc = logreg.score(X_test_s, y_test)
    logger.info("full logistic regression: val=%.4f test=%.4f", logreg_val_acc, logreg_test_acc)

    # --- Feature importance ---
    logger.info("=== Feature importance (RandomForest, train split) ===")
    rf = RandomForestClassifier(n_estimators=200, max_depth=12, n_jobs=-1, random_state=0)
    rf.fit(X_train, y_train)
    importances = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    logger.info("Top 20 features:\n%s", importances.head(20).to_string())

    if "kgup_minus_load_forecast" in importances.index:
        rank = importances.index.get_loc("kgup_minus_load_forecast") + 1
        logger.info(
            "kgup_minus_load_forecast rank: %d / %d (importance=%.5f)",
            rank, len(importances), importances["kgup_minus_load_forecast"],
        )

    # --- Final report ---
    logger.info("=== Final report ===")
    logger.info("dataset_full: %d rows x %d columns", *dataset_full.shape)
    logger.info("features_X:   %d rows x %d columns", *features_X.shape)
    logger.info("targets_y:    %d rows x %d columns", *targets_y.shape)
    dtype_counts = features_X.dtypes.value_counts()
    logger.info("features_X dtypes:\n%s", dtype_counts.to_string())
    logger.info("features_X columns:\n%s", "\n".join(features_X.columns))


if __name__ == "__main__":
    run()
