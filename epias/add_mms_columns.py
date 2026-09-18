"""Add MMS (Piyasa Mesaj Sistemi) outage/maintenance columns to the base
dataset: ariza_capacity_loss_mw and bakim_capacity_loss_mw, hourly,
nationwide, 2020-01-01 onward (verified available that far back).

CLI:
    python -m epias.add_mms_columns --input data/birlesik_veriseti.csv \\
        --output data/birlesik_veriseti.csv

IMPORTANT leakage note for whoever consumes these columns downstream:
  - bakim_capacity_loss_mw is SAFE to use as a day-ahead (layer 1)
    feature: maintenance notices must be filed >=2 days before the
    maintenance starts (regulatory rule), so this is always genuinely
    knowable a day ahead.
  - ariza_capacity_loss_mw is NOT safe as an unlagged day-ahead feature:
    outage notices can be filed same-day (or, after 22:00, also for the
    next day), so this reflects near-real-time information. It is
    intended for the "layer 2" intraday refinement mechanism, which
    operates much closer to the delivery hour -- not for layer 1's
    features_X.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from epias.fetch import fetch_mms
from epias.mms import mms_maintenance_to_hourly_capacity_loss, mms_to_hourly_capacity_loss

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def run(input_path: Path, output_path: Path) -> None:
    df = pd.read_csv(input_path, sep=";")
    df["DatetimeSaat"] = pd.to_datetime(df["DatetimeSaat"])
    n_rows_before = len(df)
    start_date, end_date = df["DatetimeSaat"].min().date(), df["DatetimeSaat"].max().date()
    logger.info("Fetching MMS ariza/bakim for %s to %s", start_date, end_date)

    df = df.set_index("DatetimeSaat")

    ariza_cases = fetch_mms(start_date, end_date, "ariza")
    ariza_hourly = mms_to_hourly_capacity_loss(ariza_cases)
    df["ariza_capacity_loss_mw"] = ariza_hourly.reindex(df.index).fillna(0.0)

    bakim_cases = fetch_mms(start_date, end_date, "bakim")
    bakim_hourly = mms_maintenance_to_hourly_capacity_loss(bakim_cases, clip_end=pd.Timestamp(end_date) + pd.Timedelta(days=1))
    df["bakim_capacity_loss_mw"] = bakim_hourly.reindex(df.index).fillna(0.0)

    df = df.reset_index().rename(columns={"index": "DatetimeSaat"})
    assert len(df) == n_rows_before, f"Row count changed: {n_rows_before} -> {len(df)}"

    for col in ["ariza_capacity_loss_mw", "bakim_capacity_loss_mw"]:
        logger.info(
            "  %-25s null%%=%.2f mean=%.1f max=%.1f",
            col, df[col].isna().mean() * 100, df[col].mean(), df[col].max(),
        )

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
