"""Weighted aggregation of per-site weather into fleet-level features.

Each function takes a dict of {site_name: DataFrame} (one DataFrame per
site, sharing a `Datetime` column plus the site-type's raw variables) and
the corresponding weight table from weather.coords, and returns a single
DataFrame indexed by Datetime with the weighted/derived feature columns
described in the pipeline brief (ADIM 4).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

HDD_CDD_BASE_C = 18.0
NIGHT_START_HOUR = 21
NIGHT_END_HOUR = 5  # exclusive upper bound; night is [21:00, 05:00)


def _weighted_panel(sites: dict[str, pd.DataFrame], weights: dict[str, dict[str, float]], column: str) -> pd.DataFrame:
    """Build a Datetime-indexed DataFrame with one column per site for `column`."""
    frames = {}
    for name, df in sites.items():
        s = df.set_index("Datetime")[column]
        frames[name] = s
    panel = pd.DataFrame(frames)
    return panel.sort_index()


def _weighted_sum(panel: pd.DataFrame, weights: dict[str, dict[str, float]]) -> pd.Series:
    """Weighted sum across sites (columns), row-wise.

    `sum(skipna=True)` drops individual missing sites from a row rather
    than propagating NaN, but a row where EVERY site is missing must stay
    NaN (otherwise pandas' skipna-sum-of-nothing quietly reports 0, which
    would look like a genuine zero reading instead of a full API gap).
    """
    w = pd.Series({name: weights[name]["w"] for name in panel.columns})
    weighted = panel.mul(w, axis=1).sum(axis=1, skipna=True)
    return weighted.where(panel.notna().any(axis=1))


def _weighted_mean_and_std(panel: pd.DataFrame, weights: dict[str, dict[str, float]]) -> tuple[pd.Series, pd.Series]:
    """Weighted mean and weighted std across sites (columns), row-wise."""
    w = pd.Series({name: weights[name]["w"] for name in panel.columns})
    w_norm = w / w.sum()
    mean = panel.mul(w_norm, axis=1).sum(axis=1, skipna=True)
    sq_dev = panel.sub(mean, axis=0).pow(2)
    var = sq_dev.mul(w_norm, axis=1).sum(axis=1, skipna=True)
    return mean, np.sqrt(var)


def _weighted_share(panel: pd.DataFrame, weights: dict[str, dict[str, float]], condition) -> pd.Series:
    """Weighted share of sites (by capacity weight) satisfying `condition(panel)`."""
    w = pd.Series({name: weights[name]["w"] for name in panel.columns})
    mask = condition(panel).astype(float)
    return mask.mul(w, axis=1).sum(axis=1)


# ---------------------------------------------------------------------------
# Wind
# ---------------------------------------------------------------------------
def _wind_power_curve(v: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Generic IEC Class II power curve, piecewise on wind speed v (m/s).

    Uses np.select so that NaN inputs (API gaps) fall through to the
    `default=np.nan` branch instead of silently becoming 0 power, which a
    naive chain of `.where()` calls would do (NaN comparisons are always
    False, so every `.where(cond, x)` in the chain would overwrite a NaN
    with `x` rather than leaving it missing).
    """
    mid_segment = (v**3 - 27) / (1728 - 27)
    conditions = [v < 3, (v >= 3) & (v < 12), (v >= 12) & (v < 25), v >= 25]
    choices = [0.0, mid_segment, 1.0, 0.0]
    result = np.select(conditions, choices, default=np.nan)
    if isinstance(v, pd.DataFrame):
        return pd.DataFrame(result, index=v.index, columns=v.columns)
    return pd.Series(result, index=v.index)


def aggregate_wind(sites: dict[str, pd.DataFrame], weights: dict[str, dict[str, float]]) -> pd.DataFrame:
    speed_100m = _weighted_panel(sites, weights, "wind_speed_100m")
    speed_10m = _weighted_panel(sites, weights, "wind_speed_10m")
    gusts = _weighted_panel(sites, weights, "wind_gusts_10m")
    temp = _weighted_panel(sites, weights, "temperature_2m")
    pressure = _weighted_panel(sites, weights, "surface_pressure")
    wind_dir_100m = _weighted_panel(sites, weights, "wind_direction_100m")

    # Air-density-corrected speed, then per-site power curve, then weighted sum.
    rho = (pressure * 100) / (287.05 * (temp + 273.15))
    v_adj = speed_100m * (rho / 1.225) ** (1 / 3)
    p_i = _wind_power_curve(v_adj)

    out = pd.DataFrame(index=speed_100m.index)
    out["wind_speed_100m_cw"] = _weighted_sum(speed_100m, weights)
    out["wind_speed_10m_cw"] = _weighted_sum(speed_10m, weights)
    out["wind_gusts_cw"] = _weighted_sum(gusts, weights)

    out["wind_cf_proxy"] = _weighted_sum(p_i, weights)
    out["wind_cf_proxy_ramp_1h"] = out["wind_cf_proxy"].diff(1)
    out["wind_cf_proxy_ramp_3h"] = out["wind_cf_proxy"].diff(3)
    out["wind_cf_proxy_roll24_mean"] = out["wind_cf_proxy"].rolling(24, min_periods=1).mean()
    out["wind_cf_proxy_roll24_std"] = out["wind_cf_proxy"].rolling(24, min_periods=1).std()

    out["wind_cutout_share"] = _weighted_share(v_adj, weights, lambda p: p >= 25)
    out["wind_below_cutin_share"] = _weighted_share(v_adj, weights, lambda p: p < 3)

    _, disp = _weighted_mean_and_std(speed_100m, weights)
    out["wind_speed_dispersion"] = disp

    dir_rad = np.deg2rad(wind_dir_100m)
    out["wind_dir_sin_cw"] = _weighted_sum(np.sin(dir_rad), weights)
    out["wind_dir_cos_cw"] = _weighted_sum(np.cos(dir_rad), weights)

    return out


# ---------------------------------------------------------------------------
# Solar
# ---------------------------------------------------------------------------
def aggregate_solar(sites: dict[str, pd.DataFrame], weights: dict[str, dict[str, float]]) -> pd.DataFrame:
    ghi = _weighted_panel(sites, weights, "shortwave_radiation")
    dni = _weighted_panel(sites, weights, "direct_normal_irradiance")
    dhi = _weighted_panel(sites, weights, "diffuse_radiation")
    cloud = _weighted_panel(sites, weights, "cloud_cover")
    temp = _weighted_panel(sites, weights, "temperature_2m")

    t_cell = temp + ghi / 800 * 30
    p_i = (ghi / 1000) * (1 - 0.004 * (t_cell - 25))
    p_i = p_i.clip(lower=0.0)

    out = pd.DataFrame(index=ghi.index)
    out["ghi_cw"] = _weighted_sum(ghi, weights)
    out["dni_cw"] = _weighted_sum(dni, weights)
    out["dhi_cw"] = _weighted_sum(dhi, weights)
    out["cloud_cover_cw"] = _weighted_sum(cloud, weights)

    out["solar_cf_proxy"] = _weighted_sum(p_i, weights).clip(lower=0.0)
    out["solar_cf_proxy_ramp_1h"] = out["solar_cf_proxy"].diff(1)

    # Clear-sky proxy: for each hour-of-day, the trailing 30-day max GHI
    # (that hour occurs once per calendar day, so a window of 30 rows within
    # the hour's own sub-series spans ~30 days).
    key = pd.DataFrame({"hour": out.index.hour, "ghi": out["ghi_cw"]}, index=out.index)
    clearsky_series = pd.Series(index=out.index, dtype=float)
    for _, sub in key.groupby("hour"):
        sub_sorted = sub.sort_index()
        clearsky_series.loc[sub_sorted.index] = sub_sorted["ghi"].rolling(30, min_periods=1).max().values
    # 0/0 at night (no sunlight expected, no clear-sky max either) is
    # undefined, not missing -- fill with 0 rather than leaving NaN so the
    # column has no gaps for model training (this is a real ~41% of hours,
    # every night, not a data quality issue).
    out["clearsky_index_cw"] = (out["ghi_cw"] / clearsky_series.replace(0, np.nan)).clip(upper=1.5).fillna(0.0)

    _, disp = _weighted_mean_and_std(ghi, weights)
    out["solar_dispersion"] = disp

    return out


# ---------------------------------------------------------------------------
# Load (demand-weighted weather)
# ---------------------------------------------------------------------------
def aggregate_load(
    sites: dict[str, pd.DataFrame],
    weights: dict[str, dict[str, float]],
    train_end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    temp = _weighted_panel(sites, weights, "temperature_2m")
    apparent = _weighted_panel(sites, weights, "apparent_temperature")
    humidity = _weighted_panel(sites, weights, "relative_humidity_2m")
    cloud = _weighted_panel(sites, weights, "cloud_cover")

    out = pd.DataFrame(index=temp.index)
    out["temp_pw"] = _weighted_sum(temp, weights)
    out["apparent_temp_pw"] = _weighted_sum(apparent, weights)
    out["humidity_pw"] = _weighted_sum(humidity, weights)
    out["cloud_cover_pw"] = _weighted_sum(cloud, weights)

    out["hdd"] = (HDD_CDD_BASE_C - out["temp_pw"]).clip(lower=0.0)
    out["cdd"] = (out["temp_pw"] - HDD_CDD_BASE_C).clip(lower=0.0)
    out["hdd_roll24"] = out["hdd"].rolling(24, min_periods=1).sum()
    out["hdd_roll72"] = out["hdd"].rolling(72, min_periods=1).sum()
    out["cdd_roll24"] = out["cdd"].rolling(24, min_periods=1).sum()
    out["cdd_roll72"] = out["cdd"].rolling(72, min_periods=1).sum()

    # The first 24h of the whole fetched series have no 24h-prior value to
    # diff against; treat "no history yet" as "no change" (0) rather than
    # leaving a handful of NaN at the very start of the dataset.
    out["temp_pw_diff_24h"] = out["temp_pw"].diff(24).fillna(0.0)

    # Seasonal normal computed ONLY from the training portion, keyed by
    # (month, day, hour) so no future information leaks into features used
    # at any point in time.
    key = pd.DataFrame(
        {
            "month": out.index.month,
            "day": out.index.day,
            "hour": out.index.hour,
            "temp_pw": out["temp_pw"].values,
        },
        index=out.index,
    )
    if train_end is not None:
        train_mask = out.index <= train_end
    else:
        train_mask = pd.Series(True, index=out.index)
        logger.warning(
            "aggregate_load: no train_end given; temp_pw_dev_from_normal computed "
            "from the FULL series (leakage risk if this is used for training)."
        )
    normals = key.loc[train_mask].groupby(["month", "day", "hour"])["temp_pw"].mean()
    normal_lookup = key.set_index(["month", "day", "hour"]).index.map(normals)
    out["temp_pw_dev_from_normal"] = out["temp_pw"].values - np.asarray(normal_lookup, dtype=float)

    out["extreme_heat_flag"] = (out["temp_pw"] > 35).astype(int)
    out["extreme_cold_flag"] = (out["temp_pw"] < 0).astype(int)

    return out


# ---------------------------------------------------------------------------
# Hydro
# ---------------------------------------------------------------------------
def aggregate_hydro(sites: dict[str, pd.DataFrame], weights: dict[str, dict[str, float]]) -> pd.DataFrame:
    precip = _weighted_panel(sites, weights, "precipitation")
    snowfall = _weighted_panel(sites, weights, "snowfall")
    snow_depth = _weighted_panel(sites, weights, "snow_depth")
    temp = _weighted_panel(sites, weights, "temperature_2m")

    out = pd.DataFrame(index=precip.index)
    out["precip_bw"] = _weighted_sum(precip, weights)
    out["snowfall_bw"] = _weighted_sum(snowfall, weights)
    out["snow_depth_bw"] = _weighted_sum(snow_depth, weights)
    out["temp_basin_bw"] = _weighted_sum(temp, weights)

    out["precip_bw_roll24"] = out["precip_bw"].rolling(24, min_periods=1).sum()
    out["precip_bw_roll168"] = out["precip_bw"].rolling(168, min_periods=1).sum()
    out["precip_bw_roll720"] = out["precip_bw"].rolling(720, min_periods=1).sum()

    snow_depth_drop_24h = (out["snow_depth_bw"].shift(24) - out["snow_depth_bw"]).clip(lower=0.0)
    out["snowmelt_proxy_bw"] = snow_depth_drop_24h.where(out["temp_basin_bw"] > 2, 0.0)

    return out


# ---------------------------------------------------------------------------
# Forecast (weather) error features
# ---------------------------------------------------------------------------
def aggregate_wx_error(era5: pd.DataFrame, fcst: pd.DataFrame) -> pd.DataFrame:
    """Compare ERA5 (reanalysis, `era5`) vs archived-forecast (`fcst`) fleet features.

    Both inputs are the outputs of aggregate_wind/aggregate_solar/aggregate_load
    concatenated column-wise (i.e. must contain wind_cf_proxy, solar_cf_proxy,
    temp_pw), aligned on the Datetime index. Only overlapping timestamps
    produce error features; elsewhere the columns are NaN.
    """
    idx = era5.index.union(fcst.index)
    era5 = era5.reindex(idx)
    fcst = fcst.reindex(idx)

    out = pd.DataFrame(index=idx)
    out["wind_cf_wx_error"] = era5["wind_cf_proxy"] - fcst["wind_cf_proxy"]
    out["solar_cf_wx_error"] = era5["solar_cf_proxy"] - fcst["solar_cf_proxy"]
    out["temp_pw_wx_error"] = era5["temp_pw"] - fcst["temp_pw"]

    out["wind_cf_wx_error_lag24"] = out["wind_cf_wx_error"].shift(24)
    out["wind_cf_wx_error_roll168_mean"] = out["wind_cf_wx_error"].rolling(168, min_periods=1).mean()
    out["wind_cf_wx_error_roll168_std"] = out["wind_cf_wx_error"].rolling(168, min_periods=1).std()

    out["weather_source_is_reanalysis"] = 1

    return out


def flag_night_hours(index: pd.DatetimeIndex) -> pd.Series:
    """True for TR-local hours in [21:00, 05:00)."""
    hour = index.hour
    return pd.Series((hour >= NIGHT_START_HOUR) | (hour < NIGHT_END_HOUR), index=index)
