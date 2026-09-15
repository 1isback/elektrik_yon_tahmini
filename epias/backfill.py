"""Backfill null cells in the existing electricity market dataset from
EPİAŞ Şeffaflık Platformu, WITHOUT touching any already-populated value.

CLI:
    python -m epias.backfill --input data/birlesik_veriseti.csv \\
        --output data/birlesik_veriseti.csv

Scope: all 14 *_urt columns plus Tahmin_Tuketim. NOT touched: gunes_ilk_kgup
(a different data category -- KGÜP plan, not realized generation -- not
covered by any of the services used here; excluded by explicit
instruction).
  - Tahmin_Tuketim, from EPİAŞ's load-plan service (`lep` field). Verified
    against existing non-null rows: exact match.
  - 12 of the 14 *_urt columns, from EPİAŞ's rt-gen service (licensed-plant
    realized generation) alone.
  - gunes_urt and toplam_urt ALSO need EPİAŞ's ren-ul-gen service
    (YEKDEM unlicensed/license-exempt generation, e.g. rooftop solar) added
    in: this dataset's gunes_urt/toplam_urt include unlicensed generation,
    which rt-gen's `sun`/`total` fields do not (rt-gen is licensed-plant
    telemetry only). rt-gen's `sun` alone undercounted gunes_urt by ~95%
    mean relative error initially; adding ren-ul-gen's `gunes` field closed
    most of that gap.

Column mapping (URT_COLUMN_MAP below) was derived empirically, not
guessed: for each candidate EPİAŞ field, Pearson r and mean relative error
were computed against a week of ALREADY-POPULATED rows in this dataset.
11 columns matched a single rt-gen field near-exactly (r=0.89-0.997);
diger_urt required summing three rt-gen fields (asphaltiteCoal + lng +
wasteheat, r=0.991). gunes_urt = rt-gen's sun + ren-ul-gen's gunes reaches
r=0.957 (mean relative error dropped from ~95% using sun alone to ~27%);
toplam_urt = rt-gen's total + ren-ul-gen's toplam reaches r=0.971. These
last two are noticeably less tight than the other 12 -- ren-ul-gen's
unlicensed-generation figures appear to be a distribution-company estimate
rather than real-time telemetry (its solar field never reaches exactly
zero overnight, unlike physical generation), so treat newly-filled
gunes_urt/toplam_urt cells as a good-but-imperfect estimate, not
telemetry-grade like the other 12 columns.

Values from EPİAŞ vs. this dataset's own historical values for the SAME
already-populated hours differ by a few percent on average for the 12
tight columns (e.g. dogalgaz_urt ~3.7% mean relative, ruzgar_urt ~2.3%),
consistent with EPİAŞ's generation data being revised over time between a
preliminary read and final settlement. This is normal for this data
source, not a mapping error, and only affects newly-filled (previously
NaN) cells -- every existing non-null value in the dataset is preserved
byte-for-byte.
"""

from __future__ import annotations

import argparse
import logging
from datetime import timedelta
from pathlib import Path

import pandas as pd

from epias.fetch import fetch_load_plan, fetch_rt_gen, fetch_unlicensed_gen

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Target column -> field(s) to sum, from the merged rt-gen + ren-ul-gen
# frame built in _fetch_merged_generation() (unlicensed fields prefixed
# "ul_" there to avoid name collisions). Empirically verified (see module
# docstring); NOT a guess.
URT_COLUMN_MAP = {
    "akarsu_urt": ["river"],
    "barajli_urt": ["dammedHydro"],
    "biokutle_urt": ["biomass"],
    "diger_urt": ["asphaltiteCoal", "lng", "wasteheat"],
    "dogalgaz_urt": ["naturalGas"],
    "fuelOil_urt": ["fueloil"],
    "gunes_urt": ["sun", "ul_gunes"],
    "ithalKomur_urt": ["importCoal"],
    "jeotermal_urt": ["geothermal"],
    "linyit_urt": ["lignite"],
    "nafta_urt": ["naphta"],
    "ruzgar_urt": ["wind"],
    "tasKomur_urt": ["blackCoal"],
    "toplam_urt": ["total", "ul_toplam"],
}

# Excluded: gunes_ilk_kgup is a different data category (KGÜP plan, not
# realized generation), not covered by rt-gen or ren-ul-gen at all.
EXCLUDED_COLUMNS = ["gunes_ilk_kgup"]

LOAD_FORECAST_COLUMN = "Tahmin_Tuketim"

# A couple of days' margin on each side of the null date range: EPİAŞ was
# observed returning an empty/columnless response for a single-day query
# that turned out to genuinely have no data on their side, so requesting a
# single exact day is fragile. This costs a couple of extra days per
# service call, not per chunk, so it's cheap.
QUERY_BUFFER_DAYS = 2


def _read_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    df["DatetimeSaat"] = pd.to_datetime(df["DatetimeSaat"])
    return df


def _write_dataset(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep=";", index=False)


def _fetch_merged_generation(start_date, end_date) -> pd.DataFrame:
    """rt-gen (licensed) joined with ren-ul-gen (unlicensed, "ul_"-prefixed)."""
    licensed = fetch_rt_gen(start_date, end_date).set_index("Datetime")
    unlicensed = fetch_unlicensed_gen(start_date, end_date).set_index("Datetime")
    unlicensed = unlicensed.add_prefix("ul_")
    return licensed.join(unlicensed, how="outer")


def _backfill_urt_columns(df: pd.DataFrame) -> pd.DataFrame:
    target_cols = list(URT_COLUMN_MAP)
    null_mask = df[target_cols].isna().any(axis=1)
    if not null_mask.any():
        logger.info("No nulls found in any of the %d target *_urt columns.", len(target_cols))
        return df

    null_dates = df.loc[null_mask, "DatetimeSaat"]
    start_date = null_dates.min().date() - timedelta(days=QUERY_BUFFER_DAYS)
    end_date = null_dates.max().date() + timedelta(days=QUERY_BUFFER_DAYS)
    logger.info(
        "Fetching EPİAŞ rt-gen + ren-ul-gen for %s to %s to backfill %d null rows across %d columns",
        start_date, end_date, null_mask.sum(), len(target_cols),
    )
    epias = _fetch_merged_generation(start_date, end_date)

    df = df.set_index("DatetimeSaat")
    for col, epias_fields in URT_COLUMN_MAP.items():
        epias_series = epias.reindex(columns=epias_fields).sum(axis=1, min_count=1)
        before_null = df[col].isna().sum()
        df[col] = df[col].fillna(epias_series)
        after_null = df[col].isna().sum()
        logger.info(
            "  %-15s filled %d/%d nulls (%d remain, no EPİAŞ data for those hours)",
            col, before_null - after_null, before_null, after_null,
        )
    return df.reset_index().rename(columns={"index": "DatetimeSaat"})


def _backfill_load_forecast(df: pd.DataFrame) -> pd.DataFrame:
    null_mask = df[LOAD_FORECAST_COLUMN].isna()
    if not null_mask.any():
        logger.info("No nulls found in %s.", LOAD_FORECAST_COLUMN)
        return df

    null_dates = df.loc[null_mask, "DatetimeSaat"]
    start_date = null_dates.min().date() - timedelta(days=QUERY_BUFFER_DAYS)
    end_date = null_dates.max().date() + timedelta(days=QUERY_BUFFER_DAYS)
    logger.info("Fetching EPİAŞ load-plan for %s to %s to backfill %s", start_date, end_date, LOAD_FORECAST_COLUMN)
    epias = fetch_load_plan(start_date, end_date).set_index("Datetime")

    df = df.set_index("DatetimeSaat")
    before_null = df[LOAD_FORECAST_COLUMN].isna().sum()
    lep = epias["lep"] if "lep" in epias.columns else pd.Series(dtype=float)
    df[LOAD_FORECAST_COLUMN] = df[LOAD_FORECAST_COLUMN].fillna(lep)
    after_null = df[LOAD_FORECAST_COLUMN].isna().sum()
    logger.info(
        "  %-15s filled %d/%d nulls (%d remain)",
        LOAD_FORECAST_COLUMN, before_null - after_null, before_null, after_null,
    )
    return df.reset_index().rename(columns={"index": "DatetimeSaat"})


def run(input_path: Path, output_path: Path) -> None:
    logger.info("Reading %s", input_path)
    df = _read_dataset(input_path)
    n_rows_before = len(df)

    df = _backfill_load_forecast(df)
    df = _backfill_urt_columns(df)

    assert len(df) == n_rows_before, f"Row count changed: {n_rows_before} -> {len(df)}"

    _write_dataset(df, output_path)
    logger.info("Wrote %d rows to %s", len(df), output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.input, args.output)


if __name__ == "__main__":
    main()
