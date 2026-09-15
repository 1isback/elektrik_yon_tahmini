"""End-to-end pipeline: fetch Open-Meteo weather, aggregate, join onto the
existing electricity market dataset.

CLI:
    python -m weather.build --start 2021-01-01 --end 2026-08-31 \\
        --input data/processed/dataset.parquet \\
        --output data/processed/dataset_wx.parquet

Primary features (wind_cf_proxy, solar_cf_proxy, temp_pw, etc.) come from
the Historical Weather (ARCHIVE) endpoint -- see weather.fetch's module
docstring. No API key is required for that (an optional paid "customer"
tier also exists). By default (--no-wx-error to disable) this also fetches
FORECAST (archived NWP) for wind/solar/load and adds wind_cf_wx_error/
solar_cf_wx_error/temp_pw_wx_error and their lag/rolling derivatives as
ADDITIONAL columns -- see weather.aggregate.aggregate_wx_error and
build_weather_features()'s docstring. Each site is fetched in a single
request covering the whole date range, not one request per year, for
either endpoint.

Notes on the existing dataset used in this project:
  - The merged dataset actually ships as data/birlesik_veriseti.csv (";"
    separated) with a `DatetimeSaat` column (not `Datetime`), naive TR-local
    timestamps. --input/--output accept .csv or .parquet by extension.
  - The dataset has no pre-existing single-point weather columns to rename
    with a `local_` prefix; _rename_existing_weather_columns() below is a
    defensive no-op for this dataset today, kept in case one is ever added
    upstream with one of the well-known Open-Meteo variable names.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from weather import coords, fetch
from weather.aggregate import (
    aggregate_hydro,
    aggregate_load,
    aggregate_solar,
    aggregate_wind,
    aggregate_wx_error,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

MAX_INTERPOLATION_GAP_HOURS = 3
NULL_WARN_THRESHOLD = 0.05

# Any of these column names, if present in the input dataset, are single-point
# weather readings from before this pipeline existed. None exist in the
# current dataset (verified in ADIM 0); this list only guards against a
# future upstream change reintroducing one under one of these names.
KNOWN_SINGLE_POINT_WEATHER_COLUMNS = [
    "temperature_2m",
    "wind_speed_10m",
    "wind_speed_100m",
    "wind_direction_10m",
    "wind_direction_100m",
    "wind_gusts_10m",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "direct_normal_irradiance",
    "cloud_cover",
    "surface_pressure",
    "relative_humidity_2m",
    "apparent_temperature",
    "precipitation",
    "rain",
    "snowfall",
    "snow_depth",
]


def _rename_existing_weather_columns(df: pd.DataFrame) -> pd.DataFrame:
    clashing = [c for c in KNOWN_SINGLE_POINT_WEATHER_COLUMNS if c in df.columns]
    if not clashing:
        return df
    logger.info("Renaming pre-existing single-point weather columns with local_ prefix: %s", clashing)
    return df.rename(columns={c: f"local_{c}" for c in clashing})


def _read_dataset(path: Path) -> pd.DataFrame:
    if path.suffix == ".csv":
        df = pd.read_csv(path, sep=";")
    else:
        df = pd.read_parquet(path)
    dt_col = "Datetime" if "Datetime" in df.columns else "DatetimeSaat"
    df[dt_col] = pd.to_datetime(df[dt_col])
    if dt_col != "Datetime":
        df = df.rename(columns={dt_col: "Datetime"})
    return df


def _write_dataset(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        df.to_csv(path, sep=";", index=False)
    else:
        df.to_parquet(path, index=False)


def _fetch_and_aggregate_domain(
    site_type: str,
    sites: dict,
    variable_key: str,
    start_date,
    end_date,
    tier: str,
    aggregate_fn,
    **aggregate_kwargs,
) -> pd.DataFrame:
    site_frames = fetch.fetch_sites(site_type, sites, fetch.VARIABLES[variable_key], start_date, end_date, tier=tier)
    return aggregate_fn(site_frames, sites, **aggregate_kwargs)


def build_weather_features(
    start: pd.Timestamp,
    end: pd.Timestamp,
    train_end: pd.Timestamp | None,
    tier: str = "free",
    include_wx_error: bool = True,
) -> pd.DataFrame:
    """Fetch + aggregate all weather features for [start, end] from the
    ARCHIVE (ERA5 reanalysis) endpoint, combined into one feature frame
    keyed by Datetime.

    `tier`: "free" (default, Open-Meteo's shared/non-commercial pool, no
    API key) or "customer" (paid dedicated servers, needs an API key -- see
    weather.fetch.load_customer_api_key()). Both remain fully supported;
    this is a plain choice, not an automatic fallback -- picking "customer"
    here always uses paid quota. It's the natural way to backfill/redo a
    run where the free tier failed or was incomplete for some sites, since
    the tier is part of the on-disk cache key (weather.fetch._cache_path),
    so a "customer" run never reuses a "free" run's cached data or vice
    versa.

    One request per site for the ENTIRE range (not one request per year --
    see weather.fetch's module docstring for why). Because of the UTC->TR
    +3h shift, requesting exactly [start, end] in UTC would leave the first
    3 local hours of `start` missing; fetching from one day earlier and
    trimming back to [start, end] avoids that.

    `include_wx_error`: also fetch FORECAST (archived NWP, tier="forecast",
    always the free endpoint -- no customer-forecast tier exists) for
    wind/solar/load and add wind_cf_wx_error/solar_cf_wx_error/
    temp_pw_wx_error and their lag/rolling derivatives (see
    weather.aggregate.aggregate_wx_error). These are ADDITIONAL columns;
    the existing ERA5-based wind_cf_proxy/solar_cf_proxy/temp_pw etc. are
    unchanged and stay in the output exactly as before.
    """
    fetch_start_date = (start - pd.Timedelta(days=1)).date()
    fetch_end_date = end.date()

    logger.info("Fetching+aggregating ARCHIVE (ERA5, tier=%s) domains %s to %s", tier, fetch_start_date, fetch_end_date)
    wind = _fetch_and_aggregate_domain(
        "wind", coords.WIND_SITES, "wind", fetch_start_date, fetch_end_date, tier, aggregate_wind
    )
    solar = _fetch_and_aggregate_domain(
        "solar", coords.SOLAR_SITES, "solar", fetch_start_date, fetch_end_date, tier, aggregate_solar
    )
    load = _fetch_and_aggregate_domain(
        "load", coords.LOAD_SITES, "load", fetch_start_date, fetch_end_date, tier, aggregate_load, train_end=train_end
    )
    hydro = _fetch_and_aggregate_domain(
        "hydro", coords.HYDRO_SITES, "hydro", fetch_start_date, fetch_end_date, tier, aggregate_hydro
    )

    features = wind.join(solar).join(load).join(hydro)

    if include_wx_error:
        forecast_floor = fetch.find_forecast_archive_start()
        if fetch_start_date < forecast_floor:
            logger.warning(
                "FORECAST endpoint has no coverage before %s; requested range starts %s. "
                "wx_error columns will be NaN before %s.",
                forecast_floor, fetch_start_date, forecast_floor,
            )
        logger.info("Fetching+aggregating FORECAST (archived NWP) domains for wx_error features")
        wind_fcst = _fetch_and_aggregate_domain(
            "wind", coords.WIND_SITES, "wind", fetch_start_date, fetch_end_date, "forecast", aggregate_wind
        )
        solar_fcst = _fetch_and_aggregate_domain(
            "solar", coords.SOLAR_SITES, "solar", fetch_start_date, fetch_end_date, "forecast", aggregate_solar
        )
        load_fcst = _fetch_and_aggregate_domain(
            "load", coords.LOAD_SITES, "load", fetch_start_date, fetch_end_date, "forecast", aggregate_load,
            train_end=train_end,
        )
        era5_combined = wind.join(solar).join(load)
        fcst_combined = wind_fcst.join(solar_fcst).join(load_fcst)
        wx_error = aggregate_wx_error(era5_combined, fcst_combined)
        features = features.join(wx_error)

    features = features.loc[(features.index >= start) & (features.index <= end)]
    return features


def _interpolate_short_gaps(df: pd.DataFrame, weather_columns: list[str]) -> pd.DataFrame:
    """Time-linear-interpolate gaps of at most MAX_INTERPOLATION_GAP_HOURS in
    the weather columns; longer gaps are left as NaN and logged.
    """
    df = df.set_index("Datetime")
    for col in weather_columns:
        series = df[col]
        na_mask = series.isna()
        if not na_mask.any():
            continue

        # Identify contiguous NaN runs and their lengths.
        group_id = (na_mask != na_mask.shift()).cumsum()
        run_lengths = na_mask.groupby(group_id).transform("sum")
        long_gap_mask = na_mask & (run_lengths > MAX_INTERPOLATION_GAP_HOURS)

        interpolated = series.interpolate(method="time", limit=MAX_INTERPOLATION_GAP_HOURS, limit_area="inside")
        # Never fill a long gap even partially: restore NaN there. (np.nan,
        # not pd.NA -- assigning pd.NA into a float64 column silently
        # upcasts it to object dtype.)
        interpolated[long_gap_mask] = np.nan
        df[col] = interpolated

        n_long_gap_hours = long_gap_mask.sum()
        if n_long_gap_hours:
            first_ts = df.index[long_gap_mask][0]
            logger.warning(
                "%s: %d hours left as NaN (gap > %dh), first at %s",
                col,
                n_long_gap_hours,
                MAX_INTERPOLATION_GAP_HOURS,
                first_ts,
            )
    return df.reset_index()


def run(
    input_path: Path,
    output_path: Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    train_end: pd.Timestamp | None,
    tier: str = "free",
    include_wx_error: bool = True,
) -> None:
    logger.info("Reading existing dataset from %s", input_path)
    dataset = _read_dataset(input_path)
    dataset = _rename_existing_weather_columns(dataset)
    n_rows_before = len(dataset)

    weather = build_weather_features(start, end, train_end, tier=tier, include_wx_error=include_wx_error)
    weather_columns = list(weather.columns)
    weather = weather.reset_index().rename(columns={"index": "Datetime"})

    logger.info("Joining %d weather columns onto dataset (LEFT JOIN on Datetime)", len(weather_columns))
    merged = dataset.merge(weather, on="Datetime", how="left")

    assert len(merged) == n_rows_before, (
        f"Row count changed after LEFT JOIN: {n_rows_before} -> {len(merged)}. "
        "This must never happen for a left join keyed on a unique column."
    )

    merged = _interpolate_short_gaps(merged, weather_columns)

    logger.info("Null ratio report for new weather columns:")
    for col in weather_columns:
        null_ratio = merged[col].isna().mean()
        flag = " <-- WARNING: exceeds 5%" if null_ratio > NULL_WARN_THRESHOLD else ""
        logger.info("  %-35s %6.2f%%%s", col, null_ratio * 100, flag)

    _write_dataset(merged, output_path)
    logger.info("Wrote %d rows x %d columns to %s", len(merged), merged.shape[1], output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=str, help="YYYY-MM-DD, TR local")
    parser.add_argument("--end", required=True, type=str, help="YYYY-MM-DD, TR local")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--train-end",
        type=str,
        default=None,
        help="YYYY-MM-DD; last date treated as 'training data' for temp_pw_dev_from_normal "
        "(default: --end, i.e. no held-out period is excluded from the seasonal-normal calc)",
    )
    parser.add_argument(
        "--tier",
        choices=["free", "customer"],
        default="free",
        help="Open-Meteo tier: 'free' (default, no key) or 'customer' (paid dedicated "
        "servers, needs an API key -- see weather.fetch.load_customer_api_key). Both are "
        "fully supported; 'customer' is a plain choice, not an automatic fallback, and is "
        "the natural way to redo/backfill a run where 'free' failed or was incomplete for "
        "some sites (each tier has its own on-disk cache, so this never reuses free-tier "
        "cached data).",
    )
    parser.add_argument(
        "--no-wx-error",
        action="store_true",
        help="Skip fetching FORECAST and computing wind_cf_wx_error/solar_cf_wx_error/"
        "temp_pw_wx_error and their derivatives (on by default).",
    )
    args = parser.parse_args()

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end) + pd.Timedelta(hours=23)
    train_end = pd.Timestamp(args.train_end) if args.train_end else end

    run(args.input, args.output, start, end, train_end, tier=args.tier, include_wx_error=not args.no_wx_error)


if __name__ == "__main__":
    main()
