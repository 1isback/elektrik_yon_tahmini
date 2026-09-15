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

from pathlib import Path

import pandas as pd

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

MIN_LAG_HOURS = 24

DEFAULT_DATASET_PATH = Path("data/processed/dataset_wx.parquet")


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
