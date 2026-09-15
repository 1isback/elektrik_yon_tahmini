"""Backfill null cells in the existing electricity market dataset from
EPİAŞ Şeffaflık Platformu, WITHOUT touching any already-populated value.

CLI:
    python -m epias.backfill --input data/birlesik_veriseti.csv \\
        --output data/birlesik_veriseti.csv

Scope: all 14 *_urt columns, all 14 *_ilk_kgup columns, and Tahmin_Tuketim
(effectively the whole dataset -- *_son_kgup columns have no nulls to
begin with, so there's nothing to backfill there).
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
  - *_ilk_kgup columns (in practice only gunes_ilk_kgup has nulls: 2023-2025
    entirely, present from 2026 on), from EPİAŞ's kgup-v1 service (KGÜP
    first version / Final Daily Production Program, first version). Field
    names match this project's *_ilk_kgup columns almost exactly and
    verified at r=1.0 against every already-populated one.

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

from epias.fetch import fetch_kgup_v1, fetch_load_plan, fetch_rt_gen, fetch_unlicensed_gen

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

# Target *_ilk_kgup column -> kgup-v1 field. Field names match almost
# exactly; verified r=1.0 against every already-populated column.
KGUP_COLUMN_MAP = {
    "akarsu_ilk_kgup": ["akarsu"],
    "barajli_ilk_kgup": ["barajli"],
    "biokutle_ilk_kgup": ["biokutle"],
    "diger_ilk_kgup": ["diger"],
    "dogalgaz_ilk_kgup": ["dogalgaz"],
    "fuelOil_ilk_kgup": ["fuelOil"],
    "gunes_ilk_kgup": ["gunes"],
    "ithalKomur_ilk_kgup": ["ithalKomur"],
    "jeotermal_ilk_kgup": ["jeotermal"],
    "linyit_ilk_kgup": ["linyit"],
    "nafta_ilk_kgup": ["nafta"],
    "ruzgar_ilk_kgup": ["ruzgar"],
    "tasKomur_ilk_kgup": ["tasKomur"],
    "toplam_ilk_kgup": ["toplam"],
}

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


def _backfill_columns(df: pd.DataFrame, column_map: dict[str, list[str]], fetch_fn, label: str) -> pd.DataFrame:
    """Shared backfill logic: for each `df` column in `column_map`, fill only
    its currently-null cells from the sum of the mapped field(s) in
    `fetch_fn(start_date, end_date)`'s response, fetched once for the
    combined null date range (with a buffer) across all of column_map.
    """
    target_cols = list(column_map)
    null_mask = df[target_cols].isna().any(axis=1)
    if not null_mask.any():
        logger.info("No nulls found in any of the %d target %s columns.", len(target_cols), label)
        return df

    null_dates = df.loc[null_mask, "DatetimeSaat"]
    start_date = null_dates.min().date() - timedelta(days=QUERY_BUFFER_DAYS)
    end_date = null_dates.max().date() + timedelta(days=QUERY_BUFFER_DAYS)
    logger.info(
        "Fetching EPİAŞ %s for %s to %s to backfill %d null rows across %d columns",
        label, start_date, end_date, null_mask.sum(), len(target_cols),
    )
    epias = fetch_fn(start_date, end_date)

    df = df.set_index("DatetimeSaat")
    for col, epias_fields in column_map.items():
        epias_series = epias.reindex(columns=epias_fields).sum(axis=1, min_count=1)
        before_null = df[col].isna().sum()
        df[col] = df[col].fillna(epias_series)
        after_null = df[col].isna().sum()
        logger.info(
            "  %-18s filled %d/%d nulls (%d remain, no EPİAŞ data for those hours)",
            col, before_null - after_null, before_null, after_null,
        )
    return df.reset_index().rename(columns={"index": "DatetimeSaat"})


def run(input_path: Path, output_path: Path) -> None:
    logger.info("Reading %s", input_path)
    df = _read_dataset(input_path)
    n_rows_before = len(df)

    df = _backfill_columns(
        df, {LOAD_FORECAST_COLUMN: ["lep"]}, lambda s, e: fetch_load_plan(s, e).set_index("Datetime"), "load-plan"
    )
    df = _backfill_columns(df, URT_COLUMN_MAP, _fetch_merged_generation, "rt-gen + ren-ul-gen")
    df = _backfill_columns(
        df, KGUP_COLUMN_MAP, lambda s, e: fetch_kgup_v1(s, e).set_index("Datetime"), "kgup-v1"
    )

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
