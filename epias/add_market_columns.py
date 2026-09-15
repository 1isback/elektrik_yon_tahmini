"""Add PTF, SMF, and yal_yat (system direction) columns to the dataset --
these are genuinely NEW columns (not backfilling an existing column's
nulls like epias/backfill.py, not adding new date rows like
epias/extend.py).

CLI:
    python -m epias.add_market_columns --input data/birlesik_veriseti.csv \\
        --output data/birlesik_veriseti.csv

Column sources:
  - PTF   <- EPIAS "mcp" service, `price` field (TL/MWh).
  - SMF   <- EPIAS "smp" service, `systemMarginalPrice` field (TL/MWh).
  - yal_yat <- EPIAS "smp-dir" service, `smpDirectionId`, mapped to
    YAL (1, Enerji Acigi / deficit, up-regulation needed) / DENGEDE
    (2, balanced) / YAT (3, Enerji Fazlasi / surplus, down-regulation
    needed). Verified consistent with NetTalimat's sign (YAL rows have
    positive NetTalimat, YAT rows negative) on a real sample before use.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from epias.fetch import fetch_ptf, fetch_smf, fetch_system_direction

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

DIRECTION_MAP = {1: "YAL", 2: "DENGEDE", 3: "YAT"}


def run(input_path: Path, output_path: Path) -> None:
    df = pd.read_csv(input_path, sep=";")
    df["DatetimeSaat"] = pd.to_datetime(df["DatetimeSaat"])
    n_rows_before = len(df)
    start_date, end_date = df["DatetimeSaat"].min().date(), df["DatetimeSaat"].max().date()
    logger.info("Fetching PTF/SMF/yal_yat for %s to %s", start_date, end_date)

    df = df.set_index("DatetimeSaat")

    ptf = fetch_ptf(start_date, end_date).set_index("Datetime")
    df["PTF"] = ptf["price"].reindex(df.index)

    smf = fetch_smf(start_date, end_date).set_index("Datetime")
    df["SMF"] = smf["systemMarginalPrice"].reindex(df.index)

    direction = fetch_system_direction(start_date, end_date).set_index("Datetime")
    df["yal_yat"] = direction["smpDirectionId"].map(DIRECTION_MAP).reindex(df.index)

    df = df.reset_index().rename(columns={"index": "DatetimeSaat"})
    assert len(df) == n_rows_before, f"Row count changed: {n_rows_before} -> {len(df)}"

    for col in ["PTF", "SMF", "yal_yat"]:
        null_pct = df[col].isna().mean() * 100
        logger.info("  %-10s null%% = %.2f", col, null_pct)
    logger.info("yal_yat value counts:\n%s", df["yal_yat"].value_counts())

    df.to_csv(output_path, sep=";", index=False)
    logger.info("Wrote %d rows to %s", len(df), output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.input, args.output)


if __name__ == "__main__":
    main()
