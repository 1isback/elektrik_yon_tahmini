"""Calendar-derived features for the electricity market dataset.

CLI:
    python -m calendar_features.build --input data/processed/dataset_wx.parquet \\
        --output data/processed/dataset_wx.parquet

All features are computed from the Datetime column alone (TR local, naive)
plus two small libraries: `holidays` (Turkey's official calendar, including
the movable religious holidays) and `hijridate` (precise Hijri<->Gregorian
conversion, for is_ramadan). Day-level features (holidays, weekend, ramadan,
school term, block/distance features) are computed once per calendar day
and broadcast to that day's 24 hourly rows; hour-level features (the
cyclical encodings, peak/valley/ramp flags) vary within a day.

Feature tiers, per the user's own list:

Core (cyclical encodings + weekend/holiday):
  hour_sin/cos, day_of_week_sin/cos, day_of_year_sin/cos, month_sin/cos,
  is_weekend, is_holiday

Secondary (holiday structure, calendar context, load-shape buckets):
  is_holiday_eve, is_bridge_day, holiday_block_length, days_to_next_holiday,
  days_since_last_holiday, is_ramadan, is_school_term, is_peak_hour,
  is_night_valley, is_morning_ramp, is_evening_ramp, days_since_start

Two of these are approximations, documented where computed:
  - is_school_term uses fixed, year-independent MEB-typical windows
    (summer break mid-June to mid-September, ~2-week late-Jan/early-Feb
    midyear break), not each year's officially announced exact dates
    (which shift by a few days year to year and aren't available offline).
  - is_peak_hour (08-20, weekdays only)/is_night_valley (00-06)/
    is_morning_ramp (06-09)/is_evening_ramp (17-21) use fixed hour-of-day
    ranges per spec (see NIGHT_VALLEY_HOURS etc. below); 06 and 17 fall in
    two ranges each, which is intentional.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from hijridate import Gregorian

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Hour-of-day ranges (inclusive), per spec:
#   00-06: night valley
#   06-09: morning ramp
#   08-20: peak hours, weekdays only
#   17-21: evening ramp
# (06 and 17 fall in two ranges each -- intentional, matches the spec
# literally rather than forcing a clean partition.)
NIGHT_VALLEY_HOURS = range(0, 7)
MORNING_RAMP_HOURS = range(6, 10)
PEAK_HOURS = range(8, 21)
EVENING_RAMP_HOURS = range(17, 22)

# Approximate, year-independent Turkish school calendar (MEB's officially
# announced dates shift by a few days each year; these are typical windows).
SUMMER_BREAK = ((6, 15), (9, 15))  # June 15 - Sep 15
MIDYEAR_BREAK = ((1, 20), (2, 3))  # ~2 weeks late Jan / early Feb


def _is_in_month_day_range(month: pd.Series, day: pd.Series, start: tuple[int, int], end: tuple[int, int]) -> pd.Series:
    start_ordinal = start[0] * 100 + start[1]
    end_ordinal = end[0] * 100 + end[1]
    ordinal = month * 100 + day
    return (ordinal >= start_ordinal) & (ordinal <= end_ordinal)


def _hijri_month(d: pd.Timestamp) -> int:
    return Gregorian(d.year, d.month, d.day).to_hijri().month


def build_calendar_features(datetime_col: pd.Series) -> pd.DataFrame:
    """Build all calendar features for an hourly Datetime series (TR local, naive)."""
    dt = pd.DatetimeIndex(datetime_col)
    out = pd.DataFrame(index=datetime_col.index)

    # --- Core: cyclical encodings ---
    out["hour_sin"] = np.sin(2 * np.pi * dt.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * dt.hour / 24)
    out["day_of_week_sin"] = np.sin(2 * np.pi * dt.dayofweek / 7)
    out["day_of_week_cos"] = np.cos(2 * np.pi * dt.dayofweek / 7)
    days_in_year = np.where(dt.is_leap_year, 366, 365)
    out["day_of_year_sin"] = np.sin(2 * np.pi * dt.dayofyear / days_in_year)
    out["day_of_year_cos"] = np.cos(2 * np.pi * dt.dayofyear / days_in_year)
    out["month_sin"] = np.sin(2 * np.pi * (dt.month - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (dt.month - 1) / 12)

    # --- Core: weekend / holiday ---
    out["is_weekend"] = (dt.dayofweek >= 5).astype(int)

    unique_dates = pd.DatetimeIndex(dt.normalize().unique()).sort_values()
    tr_holidays = holidays.Turkey(years=range(unique_dates.min().year, unique_dates.max().year + 1))
    holiday_dates = pd.DatetimeIndex(sorted(tr_holidays.keys()))
    date_normalized = dt.normalize()
    out["is_holiday"] = date_normalized.isin(holiday_dates).astype(int)

    # --- Secondary: holiday structure (day-level, computed on unique_dates then mapped back) ---
    day_df = pd.DataFrame(index=unique_dates)
    day_df["is_weekend"] = (unique_dates.dayofweek >= 5).astype(int)
    day_df["is_holiday"] = unique_dates.isin(holiday_dates).astype(int)
    day_df["is_off"] = ((day_df["is_weekend"] == 1) | (day_df["is_holiday"] == 1)).astype(int)

    next_day_holiday = day_df["is_holiday"].reindex(unique_dates + pd.Timedelta(days=1))
    next_day_holiday.index = unique_dates
    day_df["is_holiday_eve"] = next_day_holiday.fillna(0).astype(int)

    prev_off = day_df["is_off"].reindex(unique_dates - pd.Timedelta(days=1)).fillna(0)
    prev_off.index = unique_dates
    next_off = day_df["is_off"].reindex(unique_dates + pd.Timedelta(days=1)).fillna(0)
    next_off.index = unique_dates
    is_weekday_workday = (unique_dates.dayofweek < 5) & (day_df["is_holiday"] == 0)
    day_df["is_bridge_day"] = (is_weekday_workday & (prev_off == 1) & (next_off == 1)).astype(int)

    # holiday_block_length: length of the contiguous is_off run containing
    # this date (0 if the date itself is a normal working day).
    off = day_df["is_off"].to_numpy()
    group_id = (off != np.concatenate(([0], off[:-1]))).cumsum()
    block_len = pd.Series(off, index=day_df.index).groupby(group_id).transform("sum")
    day_df["holiday_block_length"] = np.where(off == 1, block_len, 0)

    # days_to_next_holiday / days_since_last_holiday: countdown/countup in
    # days, 0 on the holiday itself. holiday_dates already covers the full
    # range's years (and one year past, since Turkey() was built with the
    # full year range) so no manual out-of-range handling is needed here.
    holiday_ordinals = np.sort(holiday_dates.map(lambda d: d.toordinal()).to_numpy())
    date_ordinals = unique_dates.map(lambda d: d.toordinal()).to_numpy()
    next_idx = np.searchsorted(holiday_ordinals, date_ordinals, side="left")
    next_idx_clipped = np.clip(next_idx, 0, len(holiday_ordinals) - 1)
    day_df["days_to_next_holiday"] = holiday_ordinals[next_idx_clipped] - date_ordinals
    prev_idx = np.searchsorted(holiday_ordinals, date_ordinals, side="right") - 1
    prev_idx_clipped = np.clip(prev_idx, 0, len(holiday_ordinals) - 1)
    day_df["days_since_last_holiday"] = date_ordinals - holiday_ordinals[prev_idx_clipped]

    # is_ramadan: precise Hijri month 9 check per calendar day.
    day_df["is_ramadan"] = [1 if _hijri_month(d) == 9 else 0 for d in unique_dates]

    # is_school_term: approximate, see module docstring.
    month = pd.Series(unique_dates.month, index=unique_dates)
    day = pd.Series(unique_dates.day, index=unique_dates)
    in_summer = _is_in_month_day_range(month, day, *SUMMER_BREAK)
    in_midyear = _is_in_month_day_range(month, day, *MIDYEAR_BREAK)
    day_df["is_school_term"] = (~(in_summer | in_midyear)).astype(int)

    day_df["days_since_start"] = (unique_dates - unique_dates.min()).days

    day_level_cols = [
        "is_holiday_eve", "is_bridge_day", "holiday_block_length",
        "days_to_next_holiday", "days_since_last_holiday", "is_ramadan",
        "is_school_term", "days_since_start",
    ]
    day_lookup = day_df[day_level_cols]
    mapped = day_lookup.reindex(date_normalized)
    mapped.index = out.index
    out = out.join(mapped)

    # --- Secondary: hour-of-day load-shape buckets ---
    out["is_peak_hour"] = (dt.hour.isin(PEAK_HOURS) & (dt.dayofweek < 5)).astype(int)
    out["is_night_valley"] = dt.hour.isin(NIGHT_VALLEY_HOURS).astype(int)
    out["is_morning_ramp"] = dt.hour.isin(MORNING_RAMP_HOURS).astype(int)
    out["is_evening_ramp"] = dt.hour.isin(EVENING_RAMP_HOURS).astype(int)

    return out


def run(input_path: Path, output_path: Path, datetime_col_name: str = "Datetime") -> None:
    logger.info("Reading %s", input_path)
    if input_path.suffix == ".csv":
        df = pd.read_csv(input_path, sep=";")
    else:
        df = pd.read_parquet(input_path)
    if datetime_col_name not in df.columns:
        datetime_col_name = "DatetimeSaat"
    df[datetime_col_name] = pd.to_datetime(df[datetime_col_name])
    n_rows_before = len(df)

    logger.info("Building calendar features...")
    features = build_calendar_features(df[datetime_col_name])
    overlap = set(features.columns) & set(df.columns)
    if overlap:
        logger.warning("Overwriting existing columns with freshly computed calendar features: %s", overlap)
        df = df.drop(columns=list(overlap))
    df = pd.concat([df, features], axis=1)

    assert len(df) == n_rows_before, f"Row count changed: {n_rows_before} -> {len(df)}"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix == ".csv":
        df.to_csv(output_path, sep=";", index=False)
    else:
        df.to_parquet(output_path, index=False)

    logger.info("Wrote %d rows x %d columns to %s", len(df), df.shape[1], output_path)
    logger.info("New calendar columns: %s", list(features.columns))
    null_counts = features.isna().sum()
    if null_counts.any():
        logger.warning("Null counts in new calendar columns:\n%s", null_counts[null_counts > 0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.input, args.output)


if __name__ == "__main__":
    main()
