"""FAZ 8: unified feature-pipeline orchestrator. Builds weather + calendar +
KGUP + target-history + market + external features in ONE pass over a
freshly-read base dataset and writes three files:

  - data/processed/dataset_full.parquet -- everything, unfiltered (base
    raw columns + every feature module's output), for inspection.
  - data/processed/features_X.parquet -- dataset_full with LEAKY columns,
    NON_FEATURE_RAW_COLUMNS, and underscore-prefixed intermediate columns
    stripped. Safe to train a model on directly.
  - data/processed/targets_y.parquet -- TARGET_COLUMNS only.

CLI:
    python -m src.build

Why this exists (see prior git history / session notes): weather.build's
`run()` regenerates its output parquet from data/birlesik_veriseti.csv +
weather columns ONLY every time it's invoked, so repeatedly running it
after other feature modules had been merged on top silently wiped them.
This orchestrator sidesteps that entirely by never writing/reading that
intermediate file -- it calls weather.build.build_weather_features()
directly and joins everything in memory in one script, so there is no
stale-overwrite hazard.
"""

from __future__ import annotations

import logging

import pandas as pd

from src import calendar_feats, external_feats, kgup_feats, market_feats, target_hist
from src.config import (
    FEATURES_PATH,
    FULL_DATASET_PATH,
    NON_FEATURE_RAW_COLUMNS,
    TARGET_COLUMNS,
    TARGETS_PATH,
    LEAKY,
    compute_split,
    load_base,
)
from weather.build import build_weather_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

BASE_DATASET_PATH = "data/birlesik_veriseti.csv"


def build_dataset_full(base_path: str = BASE_DATASET_PATH, tier: str = "free") -> pd.DataFrame:
    logger.info("Loading base dataset from %s", base_path)
    base = load_base(base_path, datetime_col="DatetimeSaat")

    train_end, val_end = compute_split(base.index)
    logger.info("Chronological split: train_end=%s val_end=%s (70/15/15)", train_end, val_end)

    logger.info("Building weather features (start=%s end=%s)", base.index.min(), base.index.max())
    weather = build_weather_features(base.index.min(), base.index.max(), train_end, tier=tier, include_wx_error=True)

    merged = base.join(weather, how="left")
    assert len(merged) == len(base), f"weather join changed row count: {len(base)} -> {len(merged)}"
    merged.index.name = "Datetime"

    modules = {
        "calendar": calendar_feats.build(merged),
        "kgup": kgup_feats.build(merged),
        "target_hist": target_hist.build(merged),
        "market": market_feats.build(merged),
        "external": external_feats.build(merged),
    }

    all_new_cols = [c for frame in modules.values() for c in frame.columns]
    dupes = {c for c in all_new_cols if all_new_cols.count(c) > 1}
    assert not dupes, f"Feature modules produced overlapping column names: {dupes}"
    overlap_with_merged = set(all_new_cols) & set(merged.columns)
    assert not overlap_with_merged, f"Feature modules collide with base/weather columns: {overlap_with_merged}"

    dataset_full = merged
    for name, frame in modules.items():
        assert len(frame) == len(merged), f"{name} module changed row count"
        dataset_full = dataset_full.join(frame, how="left")

    logger.info("dataset_full: %d rows x %d columns", *dataset_full.shape)
    return dataset_full


def split_features_targets(dataset_full: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    underscore_cols = [c for c in dataset_full.columns if c.startswith("_")]
    exclude = set(LEAKY) | set(NON_FEATURE_RAW_COLUMNS) | set(underscore_cols)
    feature_cols = [c for c in dataset_full.columns if c not in exclude]

    non_numeric = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(dataset_full[c])]
    if non_numeric:
        logger.warning("Dropping unexpected non-numeric columns from features_X: %s", non_numeric)
        feature_cols = [c for c in feature_cols if c not in non_numeric]

    features_X = dataset_full[feature_cols]
    targets_y = dataset_full[TARGET_COLUMNS]
    return features_X, targets_y


def run(base_path: str = BASE_DATASET_PATH, tier: str = "free") -> None:
    dataset_full = build_dataset_full(base_path, tier=tier)
    features_X, targets_y = split_features_targets(dataset_full)

    FULL_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset_full.reset_index().to_parquet(FULL_DATASET_PATH, index=False)
    features_X.reset_index().to_parquet(FEATURES_PATH, index=False)
    targets_y.reset_index().to_parquet(TARGETS_PATH, index=False)

    logger.info("Wrote %s (%d x %d)", FULL_DATASET_PATH, *dataset_full.shape)
    logger.info("Wrote %s (%d x %d)", FEATURES_PATH, *features_X.shape)
    logger.info("Wrote %s (%d x %d)", TARGETS_PATH, *targets_y.shape)


if __name__ == "__main__":
    run()
