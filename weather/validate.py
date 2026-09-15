"""Validation checks for the weather-augmented dataset produced by
weather.build.

CLI:
    python -m weather.validate --dataset data/processed/dataset_wx.parquet

Checks (see module docstring sections below for detail):
  1. Pearson correlation of wind_cf_proxy vs the existing ruzgar_urt column;
     warn if below 0.60.
  2. Pearson correlation of solar_cf_proxy vs the existing gunes_urt column;
     warn if below 0.85.
  3. solar_cf_proxy is ~0 during TR-local night hours [21:00, 05:00).
  4. Monthly-mean seasonal profile of temp_pw (printed for a sanity look).
  5. describe() for every new weather column.

Thresholds 1 and 2 are meaningful only to the extent the coords.py weight
tables approximate real capacity-weighted geography (see that module's
docstring: the tables shipped with this pipeline are a rough
approximation, not sourced from an official capacity dataset). A low
correlation here is the objective signal that the weighting needs to be
replaced with real per-plant data, not necessarily a bug in the
aggregation math.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from weather.aggregate import flag_night_hours

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

WIND_CORR_THRESHOLD = 0.60
SOLAR_CORR_THRESHOLD = 0.85
SOLAR_NIGHT_ABS_THRESHOLD = 0.01  # allow small twilight residual, see aggregate.py

NEW_WEATHER_COLUMNS = [
    "wind_speed_100m_cw", "wind_speed_10m_cw", "wind_gusts_cw",
    "wind_cf_proxy", "wind_cf_proxy_ramp_1h", "wind_cf_proxy_ramp_3h",
    "wind_cf_proxy_roll24_mean", "wind_cf_proxy_roll24_std",
    "wind_cutout_share", "wind_below_cutin_share", "wind_speed_dispersion",
    "wind_dir_sin_cw", "wind_dir_cos_cw",
    "ghi_cw", "dni_cw", "dhi_cw", "cloud_cover_cw",
    "solar_cf_proxy", "solar_cf_proxy_ramp_1h", "clearsky_index_cw", "solar_dispersion",
    "temp_pw", "apparent_temp_pw", "humidity_pw", "cloud_cover_pw",
    "hdd", "cdd", "hdd_roll24", "hdd_roll72", "cdd_roll24", "cdd_roll72",
    "temp_pw_diff_24h", "temp_pw_dev_from_normal",
    "extreme_heat_flag", "extreme_cold_flag",
    "precip_bw", "snowfall_bw", "snow_depth_bw", "temp_basin_bw",
    "precip_bw_roll24", "precip_bw_roll168", "precip_bw_roll720", "snowmelt_proxy_bw",
    # wx_error / weather_source_is_reanalysis columns removed: build.py now
    # fetches ARCHIVE only (no FORECAST comparison), see weather/fetch.py.
]


def _log_per_year_correlation(df: pd.DataFrame, proxy_col: str, realized_col: str, datetime_col: str) -> None:
    """Break a pooled correlation down by year.

    A proxy (bounded 0-1 capacity factor, weather-only) correlated against a
    realized MW column can look weak when pooled across years where
    installed capacity changed a lot (e.g. Turkey's solar fleet grew
    substantially 2020-2026): the proxy's scale doesn't track capacity
    growth, so pooling dilutes an otherwise-fine within-year relationship.
    This is a diagnostic to tell that apart from an actual weighting
    problem in weather/coords.py -- if every year individually clears the
    threshold, the pooled dip is a capacity-growth artifact, not a bug.
    """
    year = pd.DatetimeIndex(df[datetime_col]).year
    for y, sub in df.groupby(year):
        valid = sub[[proxy_col, realized_col]].dropna()
        if len(valid) < 100:
            continue
        r = valid[proxy_col].corr(valid[realized_col])
        logger.info("     %d: r = %.4f (n=%d)", y, r, len(valid))


def check_wind_correlation(df: pd.DataFrame, datetime_col: str = "Datetime") -> float | None:
    if "ruzgar_urt" not in df.columns or "wind_cf_proxy" not in df.columns:
        logger.warning("1) SKIPPED: ruzgar_urt or wind_cf_proxy column missing.")
        return None
    valid = df[["wind_cf_proxy", "ruzgar_urt"]].dropna()
    corr = valid["wind_cf_proxy"].corr(valid["ruzgar_urt"])
    status = "OK" if corr >= WIND_CORR_THRESHOLD else "WARN (below threshold)"
    logger.info(
        "1) wind_cf_proxy vs ruzgar_urt: Pearson r = %.4f (threshold %.2f) [%s], n=%d",
        corr, WIND_CORR_THRESHOLD, status, len(valid),
    )
    if corr < WIND_CORR_THRESHOLD:
        logger.warning(
            "   -> Below threshold overall. Per-year breakdown (a pooled dip with every "
            "year individually above threshold usually means capacity growth over the "
            "period is diluting the pooled correlation, not a weighting problem):"
        )
        _log_per_year_correlation(df, "wind_cf_proxy", "ruzgar_urt", datetime_col)
        logger.warning(
            "   -> If individual years are ALSO below threshold, wind site weighting "
            "(weather/coords.py WIND_SITES) likely does not track real installed-capacity "
            "geography well enough. Replace the approximate weights with real per-plant data."
        )
    return corr


def check_solar_correlation(df: pd.DataFrame, datetime_col: str = "Datetime") -> float | None:
    if "gunes_urt" not in df.columns or "solar_cf_proxy" not in df.columns:
        logger.warning("2) SKIPPED: gunes_urt or solar_cf_proxy column missing.")
        return None
    valid = df[["solar_cf_proxy", "gunes_urt"]].dropna()
    corr = valid["solar_cf_proxy"].corr(valid["gunes_urt"])
    status = "OK" if corr >= SOLAR_CORR_THRESHOLD else "WARN (below threshold)"
    logger.info(
        "2) solar_cf_proxy vs gunes_urt: Pearson r = %.4f (threshold %.2f) [%s], n=%d",
        corr, SOLAR_CORR_THRESHOLD, status, len(valid),
    )
    if corr < SOLAR_CORR_THRESHOLD:
        logger.warning(
            "   -> Below threshold overall. Per-year breakdown (a pooled dip with every "
            "year individually above threshold usually means capacity growth over the "
            "period is diluting the pooled correlation, not a weighting problem):"
        )
        _log_per_year_correlation(df, "solar_cf_proxy", "gunes_urt", datetime_col)
        logger.warning(
            "   -> If individual years are ALSO below threshold, solar site weighting "
            "(weather/coords.py SOLAR_SITES) likely does not track real installed-capacity "
            "geography well enough. Replace the approximate weights with real per-plant data."
        )
    return corr


def check_solar_zero_at_night(df: pd.DataFrame, datetime_col: str = "Datetime") -> float | None:
    if "solar_cf_proxy" not in df.columns:
        logger.warning("3) SKIPPED: solar_cf_proxy column missing.")
        return None
    idx = pd.DatetimeIndex(df[datetime_col])
    night_mask = flag_night_hours(idx).to_numpy()
    night_values = df.loc[night_mask, "solar_cf_proxy"].dropna()
    max_abs = night_values.abs().max() if len(night_values) else np.nan
    status = "OK" if (pd.isna(max_abs) or max_abs < SOLAR_NIGHT_ABS_THRESHOLD) else "WARN"
    logger.info(
        "3) solar_cf_proxy at TR night hours [21:00-05:00): max |value| = %.6f "
        "(allowed twilight residual < %.3f) [%s], n=%d",
        max_abs, SOLAR_NIGHT_ABS_THRESHOLD, status, len(night_values),
    )
    if not pd.isna(max_abs) and max_abs >= SOLAR_NIGHT_ABS_THRESHOLD:
        logger.warning("   -> Non-trivial solar signal at night; check the shortwave_radiation join/timezone shift.")
    return max_abs


def print_seasonal_temp_profile(df: pd.DataFrame, datetime_col: str = "Datetime") -> pd.Series | None:
    if "temp_pw" not in df.columns:
        logger.warning("4) SKIPPED: temp_pw column missing.")
        return None
    month = pd.DatetimeIndex(df[datetime_col]).month
    monthly = df.groupby(month)["temp_pw"].mean().rename_axis("month")
    logger.info("4) temp_pw monthly-mean seasonal profile (TR demand-weighted temperature, degC):")
    for m, v in monthly.items():
        logger.info("   month %2d: %6.2f C", m, v)
    return monthly


def print_new_column_describe(df: pd.DataFrame) -> pd.DataFrame:
    present = [c for c in NEW_WEATHER_COLUMNS if c in df.columns]
    missing = [c for c in NEW_WEATHER_COLUMNS if c not in df.columns]
    if missing:
        logger.warning("5) %d expected weather columns missing from dataset: %s", len(missing), missing)
    desc = df[present].describe().T
    logger.info("5) describe() for %d new weather columns:\n%s", len(present), desc.to_string())
    return desc


def run(dataset_path: Path) -> dict:
    if dataset_path.suffix == ".csv":
        df = pd.read_csv(dataset_path, sep=";")
    else:
        df = pd.read_parquet(dataset_path)
    datetime_col = "Datetime" if "Datetime" in df.columns else "DatetimeSaat"
    df[datetime_col] = pd.to_datetime(df[datetime_col])

    logger.info("=== weather.validate: %s (%d rows) ===\n", dataset_path, len(df))

    results = {
        "wind_corr": check_wind_correlation(df, datetime_col),
        "solar_corr": check_solar_correlation(df, datetime_col),
        "solar_night_max_abs": check_solar_zero_at_night(df, datetime_col),
        "temp_pw_monthly": print_seasonal_temp_profile(df, datetime_col),
        "describe": print_new_column_describe(df),
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    args = parser.parse_args()
    run(args.dataset)


if __name__ == "__main__":
    main()
