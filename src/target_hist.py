"""Target-history features: lags/rolling/persistence stats of NetTalimat,
SMF, and yal_yat. The highest-signal group, and also the easiest to leak
by accident -- every single column here must be built from a series
shifted by >= MIN_LAG_HOURS before any rolling/ratio/streak logic runs.

4a produces y-side-only columns (smf_ptf_spread, target_direction_binary,
target_direction_3class) -- un-lagged, for use as targets/labels, NEVER
as features. 4b-4d produce the actual lagged/rolled features.

self_check_leakage(df, features, target_col) fits a decision-stump
(single best threshold split) per numeric feature column against a
binary target and reports any column that alone predicts the target at
>85% accuracy -- run automatically at the end of build() and logged as a
warning (not raised, since a legitimately strong feature like
kgup_minus_load_forecast might be a false positive; the module docstring
in src/kgup_feats.py already flags that one as expected to be strong).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import MIN_LAG_HOURS

logger = logging.getLogger(__name__)

DIRECTION_3CLASS_THRESHOLD_MW = 50.0


def _same_hour_prior_days_mean(series: pd.Series, n_days: int) -> pd.Series:
    key = pd.DataFrame({"hour": series.index.hour, "val": series.values}, index=series.index)
    out = pd.Series(index=series.index, dtype=float)
    for _, sub in key.groupby("hour"):
        sub_sorted = sub.sort_index()
        out.loc[sub_sorted.index] = sub_sorted["val"].shift(1).rolling(n_days, min_periods=1).mean().values
    return out


def _consecutive_run_length(flag: pd.Series) -> pd.Series:
    """Length of the current consecutive-True run ending at each row (0 if
    this row is False).
    """
    flag = flag.astype(bool)
    group_id = (flag != flag.shift()).cumsum()
    run_len = flag.groupby(group_id).cumsum()
    return run_len.where(flag, 0)


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # --- 4a: derived targets (y-side only -- never feed into features_X) ---
    out["smf_ptf_spread"] = df["SMF"] - df["PTF"]
    out["target_direction_binary"] = (df["NetTalimat"] > 0).astype(int)
    out["target_direction_3class"] = np.select(
        [df["NetTalimat"] > DIRECTION_3CLASS_THRESHOLD_MW, df["NetTalimat"] < -DIRECTION_3CLASS_THRESHOLD_MW],
        ["YAL", "YAT"],
        default="DENGE",
    )
    class_counts = pd.Series(out["target_direction_3class"]).value_counts(normalize=True) * 100
    logger.info("target_direction_3class distribution (threshold=%.0f MW):\n%s", DIRECTION_3CLASS_THRESHOLD_MW, class_counts)
    if class_counts.get("DENGE", 0) < 10:
        logger.warning(
            "DENGE class is %.1f%% (<10%%) at threshold %.0f MW -- consider a larger threshold. "
            "For comparison, EPIAS's own published DENGEDE share (yal_yat column) is %.1f%%.",
            class_counts.get("DENGE", 0), DIRECTION_3CLASS_THRESHOLD_MW,
            (df["yal_yat"] == "DENGEDE").mean() * 100,
        )

    is_yal = (df["yal_yat"] == "YAL")
    is_yat = (df["yal_yat"] == "YAT")

    # --- 4b: lags ---
    nds = df["NetTalimat"]
    smf = df["SMF"]
    spread = out["smf_ptf_spread"]
    direction = out["target_direction_binary"]

    for lag in (24, 48, 72, 168):
        if lag in (24, 48, 72):
            out[f"nds_lag{lag}"] = nds.shift(lag)
        if lag in (24, 48, 168):
            out[f"smf_lag{lag}"] = smf.shift(lag)
            out[f"spread_lag{lag}"] = spread.shift(lag)
            out[f"direction_lag{lag}"] = direction.shift(lag)
    out["nds_lag168"] = nds.shift(168)

    # --- 4c: rolling (always shift(MIN_LAG_HOURS) BEFORE the window) ---
    nds_shifted = nds.shift(MIN_LAG_HOURS)
    out["nds_roll_mean_24h_lag24"] = nds_shifted.rolling(24, min_periods=1).mean()
    out["nds_roll_mean_72h_lag24"] = nds_shifted.rolling(72, min_periods=1).mean()
    out["nds_roll_mean_168h_lag24"] = nds_shifted.rolling(168, min_periods=1).mean()
    out["nds_roll_std_24h_lag24"] = nds_shifted.rolling(24, min_periods=2).std()
    out["nds_roll_std_168h_lag24"] = nds_shifted.rolling(168, min_periods=2).std()
    out["nds_roll_min_168h_lag24"] = nds_shifted.rolling(168, min_periods=1).min()
    out["nds_roll_max_168h_lag24"] = nds_shifted.rolling(168, min_periods=1).max()
    out["nds_ewm_a03_lag24"] = nds_shifted.ewm(alpha=0.3, adjust=False).mean()
    out["nds_same_hour_mean_7d"] = _same_hour_prior_days_mean(nds, 7)
    out["nds_same_hour_mean_28d"] = _same_hour_prior_days_mean(nds, 28)

    smf_shifted = smf.shift(MIN_LAG_HOURS)
    out["smf_roll_mean_24h_lag24"] = smf_shifted.rolling(24, min_periods=1).mean()

    spread_shifted = spread.shift(MIN_LAG_HOURS)
    out["spread_roll_mean_168h_lag24"] = spread_shifted.rolling(168, min_periods=1).mean()

    # --- 4d: direction persistence (based on the real EPIAS yal_yat label) ---
    is_yal_shifted = is_yal.shift(MIN_LAG_HOURS).fillna(False)
    is_yat_shifted = is_yat.shift(MIN_LAG_HOURS).fillna(False)
    out["yal_ratio_24h_lag24"] = is_yal_shifted.rolling(24, min_periods=1).mean()
    out["yal_ratio_168h_lag24"] = is_yal_shifted.rolling(168, min_periods=1).mean()
    out["yal_ratio_same_hour_7d"] = _same_hour_prior_days_mean(is_yal.astype(float), 7)
    out["yal_ratio_same_hour_30d"] = _same_hour_prior_days_mean(is_yal.astype(float), 30)
    out["consecutive_yal_hours_lag24"] = _consecutive_run_length(is_yal).shift(MIN_LAG_HOURS)
    out["consecutive_yat_hours_lag24"] = _consecutive_run_length(is_yat).shift(MIN_LAG_HOURS)

    direction_series = df["yal_yat"]
    switched = (direction_series != direction_series.shift(1)).astype(int)
    out["direction_switch_count_prev_day"] = switched.shift(MIN_LAG_HOURS).rolling(24, min_periods=1).sum()

    self_check_leakage(out, out.columns, out["target_direction_binary"])

    return out


def self_check_leakage(df: pd.DataFrame, feature_cols, target: pd.Series, threshold: float = 0.85) -> list[str]:
    """Best-single-threshold-split accuracy per numeric feature column
    against a binary target. Flags (logs a warning for) any column that
    alone predicts the target above `threshold` -- almost certainly
    leakage for anything that isn't already known to be a strong,
    legitimate signal.
    """
    suspects = []
    valid_target = target.notna()
    y = target[valid_target].astype(int).to_numpy()
    if len(y) == 0 or y.min() == y.max():
        return suspects
    for col in feature_cols:
        if col == target.name or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        x = df.loc[valid_target, col].to_numpy(dtype=float)
        mask = ~np.isnan(x)
        if mask.sum() < 100:
            continue
        xv, yv = x[mask], y[mask]
        order = np.argsort(xv)
        yv_sorted = yv[order]
        n = len(yv_sorted)

        # prefix_pos[i] = positives among the first i elements in sorted-by-x
        # order, for every possible split position i = 0..n.
        prefix_pos = np.concatenate(([0], np.cumsum(yv_sorted)))
        prefix_neg = np.arange(n + 1) - prefix_pos
        total_pos = prefix_pos[-1]
        total_neg = n - total_pos

        # Split at i: predict 0 for the first i (sorted) points, 1 for the
        # rest (acc_a), or the reverse assignment (acc_b) -- try both
        # since we don't know which side of the threshold means "1".
        acc_a = (prefix_neg + (total_pos - prefix_pos)) / n
        acc_b = (prefix_pos + (total_neg - prefix_neg)) / n
        best_acc = max(acc_a.max(), acc_b.max())
        if best_acc > threshold:
            suspects.append(col)
            logger.warning("self_check_leakage: %s alone predicts target at %.1f%% accuracy (possible leakage)", col, best_acc * 100)
    return suspects
