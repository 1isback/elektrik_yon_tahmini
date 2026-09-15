"""Shared configuration for the feature-engineering pipeline: source lists,
the leakage blocklist, and the base dataset loader every feature module
builds on.

NOTE on SOURCES: adapted to the fuel/source breakdown this project's EPİAŞ
data actually has (see epias/backfill.py's URT_COLUMN_MAP), not a generic
list. This dataset's rt-gen/kgup responses do not carry separate nukleer,
lpg, asfaltitKomur, or lng series (Turkey had no commercial nuclear
generation in this period; the other three are folded into EPİAŞ's own
"diger" bucket, verified empirically in epias/backfill.py's module
docstring). Using placeholder columns that don't exist would silently
produce all-NaN features, so SOURCES lists exactly the 14 fuel/source
series this project has as {source}_ilk_kgup / {source}_son_kgup /
{source}_urt triplets.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()


def get_data_dir() -> Path:
    """The directory holding the built parquet files (features_X, targets_y,
    dataset_full), read from the DATA_DIR entry in .env. Deliberately has NO
    silent default: this project moves between machines via USB rather than
    git (see data/manifest.json / src/data_io.py), so a missing DATA_DIR
    must fail loudly with instructions rather than quietly falling back to
    a path that happens to be right on the machine this was written on and
    wrong everywhere else.
    """
    data_dir = os.environ.get("DATA_DIR")
    if not data_dir:
        raise RuntimeError(
            "DATA_DIR ortam degiskeni tanimli degil. Repo kokunde bir .env dosyasi "
            "olusturup DATA_DIR=<parquet dosyalarinin oldugu klasor> ekleyin "
            "(ornek icin .env.example'a bakin)."
        )
    path = Path(data_dir)
    if not path.exists():
        raise RuntimeError(
            f"DATA_DIR bulunamadi: {path}. Veri klasorunu USB ile kopyalayip .env'deki "
            "DATA_DIR yolunu guncelleyin."
        )
    return path


SOURCES = [
    "toplam", "gunes", "ruzgar", "barajli", "akarsu", "dogalgaz",
    "linyit", "tasKomur", "ithalKomur", "jeotermal", "biokutle",
    "fuelOil", "nafta", "diger",
]

VRE = ["ruzgar", "gunes"]
THERMAL = ["dogalgaz", "linyit", "tasKomur", "ithalKomur", "fuelOil", "nafta"]
FLEXIBLE = ["barajli", "dogalgaz"]
MUST_RUN = ["jeotermal", "biokutle", "akarsu"]

# Columns not available at prediction time -- never allowed into features_X
# (see src/validate.py's leakage scan).
LEAKY = ["Tuketim", "SMF", "NetTalimat", "yal_yat"] + [f"{s}_urt" for s in SOURCES]

# Additional raw dataset columns excluded from features_X for reasons other
# than LEAKY: redundant string duplicates of the Datetime index (Tarih/
# Saat), *_ilk_kgup raw values (superseded by kgup_rev_*/has_ilk_kgup and
# ~45% null pre-2023, see epias/backfill.py), y-side-only columns produced
# by src/target_hist.py's 4a step, unlagged GIP/ancillary-services columns
# (these are NOT confirmed day-ahead-known like PTF/GOP -- see
# epias/fetch.py's fetch_gip_wap/fetch_ancillary docstrings -- so only
# their src/external_feats.py *_lag24 derivatives are used as features),
# and the TTF/coal/EUA placeholder columns (100% NaN, no free source found,
# kept in dataset_full only for documentation -- see
# external/add_fx_commodity_columns.py).
NON_FEATURE_RAW_COLUMNS = (
    ["Tarih", "Saat"]
    + [f"{s}_ilk_kgup" for s in SOURCES]
    + ["target_direction_binary", "target_direction_3class", "smf_ptf_spread"]
    + ["gip_wap", "primary_reserve_volume", "primary_reserve_price", "secondary_reserve_volume", "secondary_reserve_price"]
    + ["ttf_gas_eur_mwh", "api2_coal_usd_t", "eua_carbon_eur_t"]
)

# Target columns for targets_y.parquet -- never allowed into features_X.
TARGET_COLUMNS = ["yal_yat", "target_direction_binary", "target_direction_3class", "NetTalimat", "smf_ptf_spread"]

MIN_LAG_HOURS = 24

DEFAULT_DATASET_PATH = Path("data/processed/dataset_wx.parquet")
FULL_DATASET_PATH = Path("data/processed/dataset_full.parquet")
FEATURES_PATH = Path("data/processed/features_X.parquet")
TARGETS_PATH = Path("data/processed/targets_y.parquet")


def compute_split(index: pd.DatetimeIndex, train_frac: float = 0.70, val_frac: float = 0.15):
    """Chronological 70/15/15 split boundaries (train_end, val_end) as
    Timestamps -- the last timestamp of the train/val blocks respectively.
    Used consistently by both src/build.py (for weather's train_end, the
    seasonal-normal cutover) and src/validate.py (for the actual split),
    so the two never disagree about where "train" stops.
    """
    n = len(index)
    train_end = index[int(n * train_frac) - 1]
    val_end = index[int(n * (train_frac + val_frac)) - 1]
    return train_end, val_end


def load_base(path: Path | str = DEFAULT_DATASET_PATH, datetime_col: str = "Datetime") -> pd.DataFrame:
    """Read the dataset, index by Datetime, reindex to a complete hourly
    grid (missing hours become all-NaN rows rather than being silently
    dropped), and sort chronologically.
    """
    path = Path(path)
    if path.suffix == ".csv":
        df = pd.read_csv(path, sep=";")
    else:
        df = pd.read_parquet(path)
    if datetime_col not in df.columns:
        datetime_col = "DatetimeSaat"
    df[datetime_col] = pd.to_datetime(df[datetime_col])
    df = df.set_index(datetime_col).sort_index()

    full_grid = pd.date_range(df.index.min(), df.index.max(), freq="h")
    missing = full_grid.difference(df.index)
    if len(missing):
        import logging

        logging.getLogger(__name__).warning(
            "load_base: %d hours missing from the grid, reindexed as NaN (first: %s)",
            len(missing), missing[0],
        )
    df = df.reindex(full_grid)
    df.index.name = datetime_col
    return df
