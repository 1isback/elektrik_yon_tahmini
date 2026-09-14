"""Open-Meteo client: per-site, per-year, cached, retrying fetch.

Two endpoints are supported:
  - ARCHIVE: ERA5 reanalysis, available from ~1940 onward, finalized values.
  - FORECAST (historical-forecast-api): archived operational NWP forecasts,
    used to build the "what would have been forecast at the time" features
    that let us compute weather forecast error (see weather.aggregate).

Design:
  - Always request timezone=UTC from the API, then shift +3h in pandas to
    get Turkey local time. Never pass timezone=Europe/Istanbul: Turkey has
    not observed DST since 2016, but relying on the API's tz database
    handling for historical dates is an avoidable source of off-by-one-hour
    bugs, so we do the fixed +3h shift ourselves instead.
  - One HTTP request per (site, year). Each response is cached to
    data/raw/weather/{endpoint}_{site}_{year}.parquet. If that file already
    exists, the API is never called again for it (idempotent).
  - tenacity-based retry, layered: transient connection errors and invalid
    responses get exponential backoff (up to 10 attempts at the
    _request_year level, 5 at the raw-GET level below it); HTTP 429 gets a
    fixed 60s wait, up to 30 attempts.
  - A fixed 200ms sleep between requests, and a tqdm progress bar over the
    (site, year) work list.
"""

from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_fixed,
)
from tqdm import tqdm

logger = logging.getLogger(__name__)

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://historical-forecast-api.open-meteo.com/v1/forecast"

RAW_DIR = Path("data/raw/weather")

REQUEST_SLEEP_SECONDS = 0.2

# Variable sets per site type, per the pipeline brief.
VARIABLES = {
    "wind": [
        "wind_speed_100m",
        "wind_speed_10m",
        "wind_direction_100m",
        "wind_gusts_10m",
        "temperature_2m",
        "surface_pressure",
    ],
    "solar": [
        "shortwave_radiation",
        "direct_radiation",
        "diffuse_radiation",
        "direct_normal_irradiance",
        "cloud_cover",
        "temperature_2m",
    ],
    "load": [
        "temperature_2m",
        "apparent_temperature",
        "relative_humidity_2m",
        "cloud_cover",
        "wind_speed_10m",
    ],
    "hydro": [
        "precipitation",
        "rain",
        "snowfall",
        "snow_depth",
        "temperature_2m",
    ],
}


class RateLimitError(Exception):
    """Raised on HTTP 429 so tenacity can apply a dedicated 60s wait."""


class OpenMeteoError(Exception):
    """Raised on a transient API error (5xx, malformed payload); retryable."""


class OpenMeteoClientError(Exception):
    """Raised on a 4xx API error other than 429 (e.g. bad date range).

    Deliberately NOT a subclass of OpenMeteoError / retried by
    `_request_year`'s tenacity decorator: retrying an invalid request with
    the exact same parameters will only fail the same way five times over,
    burning ~30s of backoff for nothing.
    """


# ERA5 archive data lags behind real time; requesting an end_date too close
# to "now" gets a 400 from the API (observed: "end_date is out of allowed
# range from 1940-01-01 to <today>", but even a same-day end_date can 400
# before that day's data has finished processing). Stay a week behind.
ARCHIVE_AVAILABILITY_LAG_DAYS = 7


def _cache_path(endpoint_name: str, site_type: str, site: str, year: int) -> Path:
    # site_type is part of the key because site names repeat across tables
    # (e.g. "Izmir"/"Diger" appear in more than one of WIND/SOLAR/LOAD/HYDRO
    # SITES with different coordinates and variable sets); keying on name
    # alone would let a wind-site cache file be served for a solar request.
    safe_site = site.replace(" ", "_")
    return RAW_DIR / f"{endpoint_name}_{site_type}_{safe_site}_{year}.parquet"


def _endpoint_name(endpoint_url: str) -> str:
    return "archive" if endpoint_url == ARCHIVE else "forecast"


def _is_rate_limited(response: requests.Response) -> bool:
    return response.status_code == 429


@retry(
    retry=retry_if_exception_type(RateLimitError),
    wait=wait_fixed(60),
    stop=stop_after_attempt(30),
    reraise=True,
    before_sleep=lambda retry_state: logger.warning(
        "429 rate limited, waiting 60s (attempt %d/30)...", retry_state.attempt_number
    ),
)
@retry(
    retry=retry_if_exception_type(requests.RequestException),
    wait=wait_exponential(multiplier=1, min=1, max=30),
    stop=stop_after_attempt(5),
    reraise=True,
    before_sleep=lambda retry_state: logger.warning(
        "Connection error, retrying (attempt %d/5): %s",
        retry_state.attempt_number,
        retry_state.outcome.exception(),
    ),
)
def _get_with_rate_limit_wait(url: str, params: dict) -> requests.Response:
    """GET with retry for both transient connection errors (exponential
    backoff, 5 attempts) and HTTP 429 (fixed 60s wait, 30 attempts). Used
    both by _request_year (per site-year fetch) and directly by
    _forecast_date_available (the archive-start binary search probe) --
    both need protection against a transient DNS/connection blip, not just
    against rate limiting.
    """
    response = requests.get(url, params=params, timeout=60)
    if _is_rate_limited(response):
        raise RateLimitError(f"429 from {url}")
    return response


@retry(
    retry=retry_if_exception_type((requests.RequestException, OpenMeteoError)),
    wait=wait_exponential(multiplier=1, min=1, max=30),
    stop=stop_after_attempt(10),
    reraise=True,
    before_sleep=lambda retry_state: logger.warning(
        "_request_year transient failure, retrying (attempt %d/10): %s",
        retry_state.attempt_number,
        retry_state.outcome.exception(),
    ),
)
def _request_year(
    endpoint_url: str, lat: float, lon: float, year: int, variables: list[str]
) -> dict:
    start = date(year, 1, 1)
    end = date(year, 12, 31)
    if endpoint_url == ARCHIVE:
        max_end = date.today() - timedelta(days=ARCHIVE_AVAILABILITY_LAG_DAYS)
        end = min(end, max_end)
        if end < start:
            raise OpenMeteoClientError(
                f"Requested year {year} is entirely within the ERA5 availability lag "
                f"(no data before {max_end.isoformat()})."
            )
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(variables),
        "timezone": "UTC",
    }
    response = _get_with_rate_limit_wait(endpoint_url, params)
    if response.status_code == 200:
        try:
            payload = response.json()
        except ValueError as e:
            # Observed in practice: Open-Meteo can return HTTP 200 with a
            # plain-text backend error instead of JSON, e.g. "Unexpected
            # error while streaming data: allEndpointsUnavailable" -- a
            # transient server-side outage, not a malformed request. Raise
            # as OpenMeteoError (retryable) with the actual body so it's
            # diagnosable from the log instead of a bare JSONDecodeError.
            raise OpenMeteoError(
                f"{endpoint_url} returned 200 with a non-JSON body: {response.text[:200]!r}"
            ) from e
        if "hourly" not in payload:
            raise OpenMeteoError(f"Unexpected payload from {endpoint_url}: {payload}")
        return payload
    if 400 <= response.status_code < 500:
        raise OpenMeteoClientError(
            f"{endpoint_url} returned {response.status_code}: {response.text[:500]}"
        )
    raise OpenMeteoError(f"{endpoint_url} returned {response.status_code}: {response.text[:500]}")


def _payload_to_frame(payload: dict, variables: list[str]) -> pd.DataFrame:
    hourly = payload["hourly"]
    df = pd.DataFrame({"time_utc": pd.to_datetime(hourly["time"], utc=True)})
    for var in variables:
        df[var] = hourly.get(var)
    # Turkey has no DST; a fixed +3h shift from UTC is exact for all dates.
    df["Datetime"] = df["time_utc"].dt.tz_localize(None) + pd.Timedelta(hours=3)
    return df.drop(columns=["time_utc"])


def fetch_site_year(
    endpoint_url: str,
    site_type: str,
    site: str,
    lat: float,
    lon: float,
    year: int,
    variables: list[str],
    force: bool = False,
) -> pd.DataFrame:
    """Fetch (or load from cache) one site-year of hourly weather data."""
    endpoint_name = _endpoint_name(endpoint_url)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = _cache_path(endpoint_name, site_type, site, year)

    if cache_file.exists() and not force:
        return pd.read_parquet(cache_file)

    payload = _request_year(endpoint_url, lat, lon, year, variables)
    df = _payload_to_frame(payload, variables)
    df.to_parquet(cache_file, index=False)
    time.sleep(REQUEST_SLEEP_SECONDS)
    return df


def fetch_sites(
    endpoint_url: str,
    site_type: str,
    sites: dict[str, dict[str, float]],
    variables: list[str],
    start_year: int,
    end_year: int,
    force: bool = False,
) -> dict[str, pd.DataFrame]:
    """Fetch all (site, year) combinations for a site table, concatenated per site.

    `site_type` (e.g. "wind"/"solar"/"load"/"hydro") is part of the cache
    key: site names repeat across WIND_SITES/SOLAR_SITES/LOAD_SITES/
    HYDRO_SITES with different coordinates and variable sets, so caching on
    name alone would serve the wrong table's data.

    Returns {site_name: DataFrame} with one row per hour across [start_year, end_year].
    """
    results: dict[str, list[pd.DataFrame]] = {name: [] for name in sites}
    work = [
        (site, year)
        for site in sites
        for year in range(start_year, end_year + 1)
    ]
    for site, year in tqdm(work, desc=f"fetch {site_type}/{_endpoint_name(endpoint_url)}"):
        coord = sites[site]
        df = fetch_site_year(
            endpoint_url, site_type, site, coord["lat"], coord["lon"], year, variables, force=force
        )
        results[site].append(df)
    return {
        site: pd.concat(frames, ignore_index=True).sort_values("Datetime").reset_index(drop=True)
        for site, frames in results.items()
        if frames
    }


def find_forecast_archive_start(
    probe_lat: float = 39.93,
    probe_lon: float = 32.86,
    earliest_candidate: date = date(2015, 1, 1),
    latest_candidate: date = date(2022, 12, 31),
) -> date:
    """Binary-search the earliest date the FORECAST endpoint has data for.

    We don't know in advance how far back historical-forecast-api's archive
    goes. First try a single probe at 2019-01-01; if that fails, binary
    search within [earliest_candidate, latest_candidate] for the first date
    that returns a valid (non-empty) response.
    """
    probe_date = date(2019, 1, 1)
    if _forecast_date_available(probe_lat, probe_lon, probe_date):
        logger.info("FORECAST endpoint has data at probe date %s; searching earlier bound.", probe_date)
        latest_candidate = probe_date
    else:
        logger.info("FORECAST endpoint has no data at probe date %s; searching later bound.", probe_date)
        earliest_candidate = probe_date + timedelta(days=1)

    lo, hi = earliest_candidate, latest_candidate
    # Invariant: data is NOT available at lo-1 (or lo is the true floor),
    # and IS available at hi, by the time we stop.
    if not _forecast_date_available(probe_lat, probe_lon, hi):
        raise OpenMeteoError(
            f"FORECAST endpoint has no data even at upper bound {hi}; "
            "widen latest_candidate."
        )
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if _forecast_date_available(probe_lat, probe_lon, mid):
            hi = mid
        else:
            lo = mid + timedelta(days=1)
    logger.info("FORECAST endpoint archive starts at %s.", lo)
    return lo


def _forecast_date_available(lat: float, lon: float, day: date) -> bool:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": day.isoformat(),
        "end_date": day.isoformat(),
        "hourly": "temperature_2m",
        "timezone": "UTC",
    }
    try:
        response = _get_with_rate_limit_wait(FORECAST, params)
    except RateLimitError:
        raise
    if response.status_code != 200:
        return False
    payload = response.json()
    times = payload.get("hourly", {}).get("time", [])
    values = payload.get("hourly", {}).get("temperature_2m", [])
    return len(times) > 0 and any(v is not None for v in values)
