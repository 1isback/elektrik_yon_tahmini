"""Add FX and commodity columns to the dataset (FAZ 7 part 2): usdtry_close,
eurtry_close, brent_usd_bbl, plus NaN placeholders for series that have no
free durable source.

CLI:
    python -m external.add_fx_commodity_columns --input data/birlesik_veriseti.csv \\
        --output data/birlesik_veriseti.csv

Semantics: these are all "D-1 close" values -- FX/commodity markets close
at end of day, and that close becomes known knowledge for the entirety of
the NEXT calendar day, matching the project's day-ahead-safe usage
pattern (same treatment as PTF/Tahmin_Tuketim: safe to use for same-hour
prediction without lag, since a whole day's worth of hours downstream all
share the single prior day's close, which was already finalized before
any of those hours started). Concretely: hour h on date D gets the
closing value from the latest trading day strictly before D (weekends/
holidays carried forward via ffill on the daily series before the D-1
shift, so e.g. a Monday gets Friday's close, not NaN).

Sources: usdtry_close/eurtry_close <- Frankfurter (ECB reference rates,
free, no key). brent_usd_bbl <- yfinance ticker BZ=F (ICE Brent Crude
futures), an unofficial Yahoo Finance wrapper -- the best free source
found; flagged here in case a more official source is later preferred.

NOT available from any free, durable source found (researched
explicitly): ttf_gas_eur_mwh (TTF natural gas), api2_coal_usd_t (API2
coal), eua_carbon_eur_t (EU ETS carbon allowance). Added as all-NaN
placeholder columns rather than backed by a fragile/unofficial proxy --
per the original brief's own fallback instruction to report
unavailability rather than fake a shaky source.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from external.fetch import fetch_brent, fetch_fx

LOOKBACK_DAYS = 7

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

PLACEHOLDER_COLUMNS = ["ttf_gas_eur_mwh", "api2_coal_usd_t", "eua_carbon_eur_t"]


def _d1_close_hourly(daily: pd.DataFrame, hourly_dates: pd.Series) -> pd.Series:
    """daily: columns ["Date", "close"]. Returns a Series aligned to
    hourly_dates (a Series of date objects) giving each row the close of
    the latest trading day strictly before its own date.
    """
    s = daily.set_index("Date")["close"].sort_index()
    full_days = pd.date_range(s.index.min(), s.index.max(), freq="D")
    s = s.reindex(full_days).ffill()
    d1 = s.shift(1)
    d1.index = d1.index.date
    return pd.Series(hourly_dates.values, index=hourly_dates.index).map(d1)


def run(input_path: Path, output_path: Path) -> None:
    df = pd.read_csv(input_path, sep=";")
    df["DatetimeSaat"] = pd.to_datetime(df["DatetimeSaat"])
    n_rows_before = len(df)
    start_date, end_date = df["DatetimeSaat"].min().date(), df["DatetimeSaat"].max().date()
    logger.info("Fetching FX/commodity data for %s to %s", start_date, end_date)

    hourly_dates = df["DatetimeSaat"].dt.date
    fetch_start = start_date - pd.Timedelta(days=LOOKBACK_DAYS)

    usdtry = fetch_fx("USD", "TRY", fetch_start, end_date)
    df["usdtry_close"] = _d1_close_hourly(usdtry, hourly_dates).values

    eurtry = fetch_fx("EUR", "TRY", fetch_start, end_date)
    df["eurtry_close"] = _d1_close_hourly(eurtry, hourly_dates).values

    brent = fetch_brent(fetch_start, end_date)
    df["brent_usd_bbl"] = _d1_close_hourly(brent, hourly_dates).values

    for col in PLACEHOLDER_COLUMNS:
        df[col] = np.nan

    assert len(df) == n_rows_before, f"Row count changed: {n_rows_before} -> {len(df)}"

    for col in ["usdtry_close", "eurtry_close", "brent_usd_bbl"] + PLACEHOLDER_COLUMNS:
        logger.info("  %-20s null%% = %.2f", col, df[col].isna().mean() * 100)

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
