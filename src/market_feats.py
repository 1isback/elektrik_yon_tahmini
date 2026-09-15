"""Market-derived features: PTF (day-ahead price) and load-forecast/
realized-consumption derivatives.

PTF safety: the whole next day's PTF is published by 14:00 the day
before (day-ahead market gate closure), so at prediction time for any
hour on day D, ALL 24 of day D's PTF values are already known -- using
same-day aggregates (daily mean/max/min/rank) or diffs across hours is
NOT leakage here, unlike everything realized (urt, Tuketim).
Tahmin_Tuketim (the load forecast) is published the same way and gets
the same treatment.

Tuketim (REALIZED consumption) is only known after the fact and is
always lagged >= MIN_LAG_HOURS, same as any *_urt column.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import MIN_LAG_HOURS


def _daily_group(idx: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(idx.date, index=idx)


def _empirical_price_cap(ptf: pd.Series, day: pd.Series) -> pd.Series:
    """Per-year, the modal value of each day's max PTF -- a value that
    repeats across many different days' maxima is almost certainly a
    regulatory price ceiling being hit repeatedly, not coincidence (a
    single day's own max can just be an ordinary locally-high price).
    """
    daily_max = ptf.groupby(day).transform("max")
    year = pd.Index(day).map(lambda d: d.year)
    cap = daily_max.groupby(year).transform(lambda s: s.mode().iloc[0] if len(s.mode()) else s.max())
    return cap


def _empirical_price_floor(ptf: pd.Series, day: pd.Series) -> pd.Series:
    daily_min = ptf.groupby(day).transform("min")
    year = pd.Index(day).map(lambda d: d.year)
    floor = daily_min.groupby(year).transform(lambda s: s.mode().iloc[0] if len(s.mode()) else s.min())
    return floor


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    day = _daily_group(df.index)

    # --- PTF (day-ahead known, safe to use same-day) ---
    ptf = df["PTF"]
    out["ptf_daily_mean"] = ptf.groupby(day).transform("mean")
    out["ptf_daily_max"] = ptf.groupby(day).transform("max")
    out["ptf_daily_min"] = ptf.groupby(day).transform("min")
    out["ptf_daily_std"] = ptf.groupby(day).transform("std")
    out["ptf_rank_in_day"] = ptf.groupby(day).rank(method="first").astype(int)
    out["ptf_hour_to_daily_mean"] = ptf / out["ptf_daily_mean"].replace(0, np.nan)
    out["ptf_is_daily_peak_hour"] = (ptf == out["ptf_daily_max"]).astype(int)
    out["ptf_is_daily_min_hour"] = (ptf == out["ptf_daily_min"]).astype(int)
    out["ptf_diff_1h"] = ptf.diff(1)
    out["ptf_diff_24h"] = ptf.diff(24)

    cap = _empirical_price_cap(ptf, day)
    floor = _empirical_price_floor(ptf, day)
    out["ptf_at_cap_flag"] = (ptf >= cap).astype(int)
    out["ptf_at_floor_flag"] = (ptf <= floor).astype(int)
    out["ptf_zero_flag"] = (ptf == 0).astype(int)

    # --- Load forecast (day-ahead known, safe to use same-day) ---
    load_fc = df["Tahmin_Tuketim"]
    out["load_forecast_diff_1h"] = load_fc.diff(1)
    out["load_forecast_diff_24h"] = load_fc.diff(24)
    out["load_forecast_ramp_3h"] = load_fc.diff(3)
    out["load_forecast_daily_mean"] = load_fc.groupby(day).transform("mean")
    out["load_forecast_daily_max"] = load_fc.groupby(day).transform("max")
    out["load_forecast_daily_min"] = load_fc.groupby(day).transform("min")
    out["load_forecast_rank_in_day"] = load_fc.groupby(day).rank(method="first").astype(int)

    # --- Realized consumption (only known after the fact -- always lagged) ---
    consumption = df["Tuketim"]
    out["consumption_lag24"] = consumption.shift(24)
    out["consumption_lag168"] = consumption.shift(168)

    error = consumption - load_fc
    out["load_forecast_error_lag24"] = error.shift(MIN_LAG_HOURS)
    error_shifted = error.shift(MIN_LAG_HOURS)
    out["load_forecast_error_mae_7d"] = error_shifted.abs().rolling(168, min_periods=1).mean()
    out["load_forecast_error_bias_7d"] = error_shifted.rolling(168, min_periods=1).mean()

    return out
