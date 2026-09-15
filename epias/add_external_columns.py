"""Add FAZ 7 external EPIAS columns to the dataset: GOP (day-ahead market)
matched volume/trade value, GIP (intraday market) weighted-average price,
and ancillary-services (Yan Hizmetler) primary/secondary frequency
capacity volume and price.

CLI:
    python -m epias.add_external_columns --input data/birlesik_veriseti.csv \\
        --output data/birlesik_veriseti.csv

NOT included here (researched and found unavailable / out of scope):
  - Reservoir fill rates (dams-active-fullness, dams-daily-volume, etc.):
    these EPIAS endpoints ignore start_date/end_date entirely and always
    return only today's snapshot -- no historical time series is exposed
    via the public API, so 2020-2026 reservoir data cannot be backfilled
    from this source. Reported here rather than silently skipped.
  - Cross-border scheduled exchange / NTC by country (flow_bulgaria,
    flow_greece, etc.): no matching EPIAS service was found under this
    project's eptr2 schema search; would need a different data source.
  - Tertiary reserve: Turkey's balancing market has no separate
    "tertiary" reserve product distinct from primary/secondary frequency
    capacity and the Balancing Power Market itself (already covered by
    NetTalimat/bpm-up/bpm-down).
  - GIP bid/offer/matched volume beyond price: idm-log is per-transaction
    (tens of thousands of rows per day) and idm-ob-qty/idm-mm-matching are
    per-contract rather than per-hour, both needing nontrivial aggregation
    logic; deferred to keep this addition well-scoped. gip_wap (the
    single most useful GIP feature per the original brief) is included.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from epias.fetch import fetch_ancillary, fetch_dam_clearing, fetch_dam_volume, fetch_gip_wap

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def run(input_path: Path, output_path: Path) -> None:
    df = pd.read_csv(input_path, sep=";")
    df["DatetimeSaat"] = pd.to_datetime(df["DatetimeSaat"])
    n_rows_before = len(df)
    start_date, end_date = df["DatetimeSaat"].min().date(), df["DatetimeSaat"].max().date()
    logger.info("Fetching GOP/GIP/ancillary columns for %s to %s", start_date, end_date)

    df = df.set_index("DatetimeSaat")

    clearing = fetch_dam_clearing(start_date, end_date).set_index("Datetime")
    df["gop_matched_bids"] = clearing["matchedBids"].reindex(df.index)
    df["gop_matched_offers"] = clearing["matchedOffers"].reindex(df.index)

    volume = fetch_dam_volume(start_date, end_date).set_index("Datetime")
    df["gop_trade_volume_try"] = volume["volumeOfAsk"].reindex(df.index)

    wap = fetch_gip_wap(start_date, end_date).set_index("Datetime")
    df["gip_wap"] = wap["wap"].reindex(df.index)

    pf_qty = fetch_ancillary("anc-pf-qty", start_date, end_date).set_index("Datetime")
    df["primary_reserve_volume"] = pf_qty["amount"].reindex(df.index)
    pf_price = fetch_ancillary("anc-pfk", start_date, end_date).set_index("Datetime")
    df["primary_reserve_price"] = pf_price["price"].reindex(df.index)
    sf_qty = fetch_ancillary("anc-sf-qty", start_date, end_date).set_index("Datetime")
    df["secondary_reserve_volume"] = sf_qty["amount"].reindex(df.index)
    sf_price = fetch_ancillary("anc-sfk", start_date, end_date).set_index("Datetime")
    df["secondary_reserve_price"] = sf_price["price"].reindex(df.index)

    new_cols = [
        "gop_matched_bids", "gop_matched_offers", "gop_trade_volume_try", "gip_wap",
        "primary_reserve_volume", "primary_reserve_price", "secondary_reserve_volume", "secondary_reserve_price",
    ]
    df = df.reset_index().rename(columns={"index": "DatetimeSaat"})
    assert len(df) == n_rows_before, f"Row count changed: {n_rows_before} -> {len(df)}"

    for col in new_cols:
        logger.info("  %-25s null%% = %.2f", col, df[col].isna().mean() * 100)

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
