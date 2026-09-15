"""Extend the electricity market dataset backwards in time with new rows
built entirely from EPİAŞ Şeffaflık Platformu -- NOT a null-fill (see
epias/backfill.py for that); this adds calendar dates the dataset doesn't
have at all yet.

CLI:
    python -m epias.extend --start 2020-01-01 --end 2022-12-31 \\
        --input data/birlesik_veriseti.csv --output data/birlesik_veriseti.csv

Column sources (all verified against this dataset's existing values before
use -- see epias/backfill.py's module docstring for the *_urt / *_ilk_kgup
verification; NetTalimat and Tuketim were verified the same way, both
exact matches):
  - Tuketim              <- rt-cons (`consumption` field)
  - NetTalimat            <- bpm-up (`net` field; bpm-down's `net` field is
                             identical, confirmed -- either works)
  - Tahmin_Tuketim        <- load-plan (`lep` field)
  - *_urt (14 cols)       <- rt-gen + ren-ul-gen, via backfill.URT_COLUMN_MAP
  - *_ilk_kgup (14 cols)  <- kgup-v1, via backfill.KGUP_COLUMN_MAP
  - *_son_kgup (14 cols)  <- kgup (same field names as kgup-v1), via
                             SON_KGUP_COLUMN_MAP (KGUP_COLUMN_MAP with the
                             column-name suffix swapped)

Tarih/Saat are derived from the hour itself (Tarih as "%d-%b-%y" with
English month abbreviations, matching the existing column's format
exactly, independent of OS locale).
"""

from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path

import pandas as pd

from epias.backfill import KGUP_COLUMN_MAP, URT_COLUMN_MAP, _fetch_merged_generation
from epias.fetch import fetch_bpm_up, fetch_kgup, fetch_kgup_v1, fetch_load_plan, fetch_rt_cons

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

SON_KGUP_COLUMN_MAP = {k.replace("_ilk_kgup", "_son_kgup"): v for k, v in KGUP_COLUMN_MAP.items()}

_MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _tarih(ts: pd.Timestamp) -> str:
    return f"{ts.day:02d}-{_MONTH_ABBR[ts.month - 1]}-{ts.year % 100:02d}"


def build_new_rows(start_date: date, end_date: date) -> pd.DataFrame:
    full_index = pd.date_range(start_date, pd.Timestamp(end_date) + pd.Timedelta(hours=23), freq="h")
    out = pd.DataFrame(index=full_index)
    out.index.name = "DatetimeSaat"

    logger.info("Fetching rt-cons for Tuketim...")
    out["Tuketim"] = fetch_rt_cons(start_date, end_date).set_index("Datetime")["consumption"].reindex(out.index)

    logger.info("Fetching bpm-up for NetTalimat...")
    out["NetTalimat"] = fetch_bpm_up(start_date, end_date).set_index("Datetime")["net"].reindex(out.index)

    logger.info("Fetching load-plan for Tahmin_Tuketim...")
    out["Tahmin_Tuketim"] = fetch_load_plan(start_date, end_date).set_index("Datetime")["lep"].reindex(out.index)

    logger.info("Fetching rt-gen + ren-ul-gen for *_urt columns...")
    gen = _fetch_merged_generation(start_date, end_date)
    for col, fields in URT_COLUMN_MAP.items():
        out[col] = gen.reindex(columns=fields).sum(axis=1, min_count=1).reindex(out.index)

    logger.info("Fetching kgup-v1 for *_ilk_kgup columns...")
    kgup_v1 = fetch_kgup_v1(start_date, end_date).set_index("Datetime")
    for col, fields in KGUP_COLUMN_MAP.items():
        out[col] = kgup_v1.reindex(columns=fields).sum(axis=1, min_count=1).reindex(out.index)

    logger.info("Fetching kgup for *_son_kgup columns...")
    kgup_son = fetch_kgup(start_date, end_date).set_index("Datetime")
    for col, fields in SON_KGUP_COLUMN_MAP.items():
        out[col] = kgup_son.reindex(columns=fields).sum(axis=1, min_count=1).reindex(out.index)

    out = out.reset_index()
    out["Tarih"] = out["DatetimeSaat"].apply(_tarih)
    out["Saat"] = out["DatetimeSaat"].dt.hour
    return out


def run(start: date, end: date, input_path: Path, output_path: Path) -> None:
    existing = pd.read_csv(input_path, sep=";")
    existing["DatetimeSaat"] = pd.to_datetime(existing["DatetimeSaat"])
    column_order = list(existing.columns)

    logger.info(
        "Existing dataset covers %s to %s (%d rows)",
        existing["DatetimeSaat"].min(), existing["DatetimeSaat"].max(), len(existing),
    )

    new_rows = build_new_rows(start, end)
    new_rows = new_rows[column_order]

    overlap = set(new_rows["DatetimeSaat"]) & set(existing["DatetimeSaat"])
    if overlap:
        logger.warning(
            "%d timestamps overlap between new and existing rows; keeping existing (already-verified) values "
            "for those and dropping the newly-fetched duplicates.",
            len(overlap),
        )
        new_rows = new_rows[~new_rows["DatetimeSaat"].isin(overlap)]

    combined = pd.concat([existing, new_rows], ignore_index=True).sort_values("DatetimeSaat").reset_index(drop=True)
    assert combined["DatetimeSaat"].is_unique, "Duplicate timestamps after concat -- should be impossible."

    combined.to_csv(output_path, sep=";", index=False)
    logger.info(
        "Wrote %d rows (%d existing + %d new) to %s, now covering %s to %s",
        len(combined), len(existing), len(new_rows), output_path,
        combined["DatetimeSaat"].min(), combined["DatetimeSaat"].max(),
    )

    null_report = combined[[c for c in column_order if c not in ("DatetimeSaat", "Tarih", "Saat")]].isna().mean() * 100
    logger.info("Null ratio per column after extension:")
    for col, pct in null_report.items():
        if pct > 0:
            logger.info("  %-20s %6.2f%%", col, pct)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=str, help="YYYY-MM-DD")
    parser.add_argument("--end", required=True, type=str, help="YYYY-MM-DD")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    run(start, end, args.input, args.output)


if __name__ == "__main__":
    main()
