"""Chronological walk-forward split with purge/embargo. This module is the
foundation every training script builds on -- get it wrong and every
downstream result is inflated.

Why an embargo at all: this dataset's features include up to 168h rolling
windows and 24h lags (see src/target_hist.py, src/kgup_feats.py). Without
a gap, the LAST row of train and the FIRST row of val would have rolling
windows overlapping by up to ~167 hours of raw data -- val would barely be
testing anything the model hasn't already effectively seen, inflating the
validation score used for model selection. EMBARGO_HOURS purges enough
rows at each train/val boundary to eliminate that overlap.

No such embargo is placed between the walk-forward pool and the held-out
test set: the test set is meant to mimic real deployment, where tomorrow's
prediction legitimately shares overlapping rolling windows with today's
data (there's no gap in production either) -- an artificial gap there
would make the test estimate LESS representative of real usage, not more.
"""

from __future__ import annotations

import pandas as pd

MAX_WINDOW = 168
MAX_LAG = 24
EMBARGO_HOURS = 240  # MAX_WINDOW + MAX_LAG + a safety margin


def walk_forward_splits(
    index: pd.DatetimeIndex,
    n_folds: int = 5,
    test_frac: float = 0.15,
    embargo: int = EMBARGO_HOURS,
) -> tuple[list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]], pd.DatetimeIndex]:
    """Returns (folds, test_idx). `folds` is a list of (train_idx, val_idx)
    pairs, `n_folds` of them, expanding-window: fold i's train is always
    [pool_start .. t_i), fold i's val is [t_i + embargo .. t_{i+1}). The
    last test_frac of `index` is set aside as test_idx and never appears in
    any fold. `index` must already be sorted chronologically with no gaps
    (see src/config.load_base).
    """
    n = len(index)
    test_size = int(n * test_frac)
    test_start = n - test_size
    test_idx = index[test_start:]
    pool = index[:test_start]
    pool_n = len(pool)

    seg_len = pool_n // (n_folds + 1)
    if seg_len <= embargo:
        raise ValueError(
            f"seg_len ({seg_len}) <= embargo ({embargo}): pool too small for {n_folds} folds "
            f"with this embargo. Reduce n_folds or embargo, or use more data."
        )

    folds = []
    for i in range(1, n_folds + 1):
        t_i = i * seg_len
        t_next = (i + 1) * seg_len if i < n_folds else pool_n
        train_idx = pool[:t_i]
        val_start = t_i + embargo
        if val_start >= t_next:
            raise ValueError(f"fold {i}: embargo ({embargo}) too large for segment size ({t_next - t_i})")
        val_idx = pool[val_start:t_next]
        folds.append((train_idx, val_idx))

    return folds, test_idx


def print_fold_report(folds: list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]], test_idx: pd.DatetimeIndex) -> None:
    for i, (train_idx, val_idx) in enumerate(folds, 1):
        print(
            f"Fold {i}: train [{train_idx.min()} .. {train_idx.max()}] ({len(train_idx)} rows) | "
            f"val [{val_idx.min()} .. {val_idx.max()}] ({len(val_idx)} rows)"
        )
    print(f"Test:   [{test_idx.min()} .. {test_idx.max()}] ({len(test_idx)} rows), never used until FAZ 7")


def validate_splits(
    folds: list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]],
    test_idx: pd.DatetimeIndex,
    embargo: int = EMBARGO_HOURS,
) -> None:
    """Raises AssertionError on any violation. Call this every time splits
    are constructed in a training script, not just once here -- it's cheap.
    """
    test_set = set(test_idx)
    for i, (train_idx, val_idx) in enumerate(folds, 1):
        assert train_idx.is_monotonic_increasing, f"fold {i}: train_idx not chronological"
        assert val_idx.is_monotonic_increasing, f"fold {i}: val_idx not chronological"
        assert not set(train_idx) & set(val_idx), f"fold {i}: train/val intersect"
        assert (train_idx.max() + pd.Timedelta(hours=embargo)) <= val_idx.min(), (
            f"fold {i}: embargo violated (train ends {train_idx.max()}, val starts {val_idx.min()})"
        )
        assert not (set(train_idx) & test_set), f"fold {i}: train overlaps test"
        assert not (set(val_idx) & test_set), f"fold {i}: val overlaps test"
    assert test_idx.is_monotonic_increasing, "test_idx not chronological"


if __name__ == "__main__":
    from src.data_io import load_verified

    X, version, _ = load_verified("features_X.parquet")
    X = X.set_index("Datetime").sort_index()

    folds, test_idx = walk_forward_splits(X.index)
    print(f"data_version={version}, n_folds={len(folds)}, embargo={EMBARGO_HOURS}h\n")
    print_fold_report(folds, test_idx)
    validate_splits(folds, test_idx)
    print("\nAll validation assertions passed.")
