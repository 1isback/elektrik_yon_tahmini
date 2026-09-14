"""End-to-end pipeline: fetch Open-Meteo weather, aggregate, join onto the
existing electricity market dataset.

CLI:
    python -m weather.build --start 2021-01-01 --end 2026-08-31 \\
        --input data/processed/dataset.parquet \\
        --output data/processed/dataset_wx.parquet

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
    endpoint_url: str,
    site_type: str,
    sites: dict,
    variable_key: str,
    start_year: int,
    end_year: int,
    aggregate_fn,
    **aggregate_kwargs,
) -> pd.DataFrame:
    site_frames = fetch.fetch_sites(
        endpoint_url, site_type, sites, fetch.VARIABLES[variable_key], start_year, end_year
    )
    return aggregate_fn(site_frames, sites, **aggregate_kwargs)


def build_weather_features(start: pd.Timestamp, end: pd.Timestamp, train_end: pd.Timestamp | None) -> pd.DataFrame:
    """Fetch + aggregate all weather features for [start, end], from both
    ARCHIVE (ERA5 reanalysis) and FORECAST (archived operational NWP), and
    combine them into one feature frame keyed by Datetime.

    Because of the UTC->TR +3h shift in weather.fetch, requesting only
    start.year..end.year would leave the first 3 local hours of `start`
    missing (there is no prior year fetched to supply them); fetching one
    extra year before start.year and trimming to [start, end] avoids that.
    """
    fetch_start_year = start.year - 1
    fetch_end_year = end.year

    forecast_floor = fetch.find_forecast_archive_start()
    forecast_start_year = max(fetch_start_year, forecast_floor.year)

    logger.info("Fetching+aggregating ARCHIVE (ERA5) domains %d-%d", fetch_start_year, fetch_end_year)
    wind_era5 = _fetch_and_aggregate_domain(
        fetch.ARCHIVE, "wind", coords.WIND_SITES, "wind", fetch_start_year, fetch_end_year, aggregate_wind
    )
    solar_era5 = _fetch_and_aggregate_domain(
        fetch.ARCHIVE, "solar", coords.SOLAR_SITES, "solar", fetch_start_year, fetch_end_year, aggregate_solar
    )
    load_era5 = _fetch_and_aggregate_domain(
        fetch.ARCHIVE,
        "load",
        coords.LOAD_SITES,
        "load",
        fetch_start_year,
        fetch_end_year,
        aggregate_load,
        train_end=train_end,
    )
    hydro_era5 = _fetch_and_aggregate_domain(
        fetch.ARCHIVE, "hydro", coords.HYDRO_SITES, "hydro", fetch_start_year, fetch_end_year, aggregate_hydro
    )

    features = wind_era5.join(solar_era5).join(load_era5).join(hydro_era5)

    if forecast_start_year <= fetch_end_year:
        logger.info(
            "Fetching+aggregating FORECAST (archived NWP) domains %d-%d for wx-error features",
            forecast_start_year,
            fetch_end_year,
        )
        wind_fcst = _fetch_and_aggregate_domain(
            fetch.FORECAST, "wind", coords.WIND_SITES, "wind", forecast_start_year, fetch_end_year, aggregate_wind
        )
        solar_fcst = _fetch_and_aggregate_domain(
            fetch.FORECAST, "solar", coords.SOLAR_SITES, "solar", forecast_start_year, fetch_end_year, aggregate_solar
        )
        load_fcst = _fetch_and_aggregate_domain(
            fetch.FORECAST,
            "load",
            coords.LOAD_SITES,
            "load",
            forecast_start_year,
            fetch_end_year,
            aggregate_load,
            train_end=train_end,
        )
        fcst_combined = wind_fcst.join(solar_fcst).join(load_fcst)
        era5_combined = wind_era5.join(solar_era5).join(load_era5)
        wx_error = aggregate_wx_error(era5_combined, fcst_combined)
        features = features.join(wx_error)
    else:
        logger.warning(
            "FORECAST endpoint has no coverage before %d; skipping weather-forecast-error features entirely.",
            forecast_start_year,
        )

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


def run(input_path: Path, output_path: Path, start: pd.Timestamp, end: pd.Timestamp, train_end: pd.Timestamp | None) -> None:
    logger.info("Reading existing dataset from %s", input_path)
    dataset = _read_dataset(input_path)
    dataset = _rename_existing_weather_columns(dataset)
    n_rows_before = len(dataset)

    weather = build_weather_features(start, end, train_end)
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
    args = parser.parse_args()

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end) + pd.Timedelta(hours=23)
    train_end = pd.Timestamp(args.train_end) if args.train_end else end

    run(args.input, args.output, start, end, train_end)


if __name__ == "__main__":
    main()
