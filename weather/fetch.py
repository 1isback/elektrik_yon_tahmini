"""Open-Meteo client: per-site, whole-range, cached, retrying fetch.

Only the Historical Weather (ARCHIVE) endpoint is used -- ERA5 reanalysis,
available from ~1940 onward, finalized values. Two tiers are supported,
selectable per call (default "free"; both remain available side by side --
neither replaces the other):

  - "free": https://archive-api.open-meteo.com/v1/archive -- no API key,
    shared/best-effort backend pool. What every function defaults to.
  - "customer": https://customer-archive-api.open-meteo.com/v1/archive --
    Open-Meteo's paid tier, dedicated servers, requires an API key appended
    as &apikey=... . The key is read from the OPEN_METEO_API_KEY env var or
    the open_meteo_api_key entry in a .env file at the repo root (see
    load_customer_api_key()) -- NEVER hardcode it in source. Useful to
    backfill/re-fetch sites that failed or were incomplete under the free
    tier, or for a fully paid run when the free tier's shared pool is
    degraded (both situations were hit in practice building this pipeline).

A third tier, "forecast", uses the FORECAST (historical-forecast-api)
endpoint -- archived operational NWP runs ("what would have been
forecast at the time"), as opposed to ARCHIVE's ERA5 reanalysis ("what
actually happened"). It is used ONLY to compute weather-forecast-error
features (see weather.aggregate.aggregate_wx_error); the primary
wind_cf_proxy/solar_cf_proxy/temp_pw etc. columns stay ERA5-based as
before. See find_forecast_archive_start() near the bottom of this file.

Design:
  - Always request timezone=UTC from the API, then shift +3h in pandas to
    get Turkey local time. Never pass timezone=Europe/Istanbul: Turkey has
    not observed DST since 2016, but relying on the API's tz database
    handling for historical dates is an avoidable source of off-by-one-hour
    bugs, so we do the fixed +3h shift ourselves instead.
  - ONE HTTP request per site, covering the entire [start_date, end_date]
    range -- not one request per year. The archive API happily returns
    years of hourly data in a single call, and fewer requests means less
    exposure to Open-Meteo's free-tier rate limits and backend flakiness
    (both observed in practice while building this pipeline). Each
    response is cached to
    data/raw/weather/{site_type}_{site}_{start}_{end}.parquet; if that file
    already exists, the API is never called again for it (idempotent).
  - tenacity-based retry, layered: transient connection errors and invalid
    responses get exponential backoff (up to 10 attempts); HTTP 429 gets a
    fixed 60s wait, up to 30 attempts.
  - A fixed 200ms sleep between requests, and a tqdm progress bar over the
    site list.
"""

from __future__ import annotations

import logging
import os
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
CUSTOMER_ARCHIVE = "https://customer-archive-api.open-meteo.com/v1/archive"

RAW_DIR = Path("data/raw/weather")
ENV_FILE = Path(".env")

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
    `_request_range`'s tenacity decorator: retrying an invalid request with
    the exact same parameters will only fail the same way every time,
    burning retry budget for nothing.
    """


# ERA5 archive data lags behind real time; requesting an end_date too close
# to "now" gets a 400 from the API (observed: "end_date is out of allowed
# range from 1940-01-01 to <today>", but even a same-day end_date can 400
# before that day's data has finished processing). Stay a week behind.
ARCHIVE_AVAILABILITY_LAG_DAYS = 7

# For the free tier, no API key is used or required -- it's Open-Meteo's
# free, non-commercial endpoint, no auth header of any kind.
#
# For the customer (paid) tier, an API key IS required, passed as an
# `apikey` query parameter (never a header, per Open-Meteo's own scheme).
# It must never be hardcoded here: load_customer_api_key() reads it from
# the OPEN_METEO_API_KEY environment variable, falling back to a .env file
# at the repo root (KEY=value or KEY="value" per line, matching the
# `open_meteo_api_key` entry there) -- both of which are gitignored.


def load_customer_api_key() -> str:
    env_key = os.environ.get("OPEN_METEO_API_KEY")
    if env_key:
        return env_key
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            if key.strip().lower() == "open_meteo_api_key":
                return value.strip().strip('"').strip("'")
    raise RuntimeError(
        "No Open-Meteo customer API key found. Set OPEN_METEO_API_KEY or add "
        "open_meteo_api_key=... to a .env file at the repo root."
    )


def _cache_path(tier: str, site_type: str, site: str, start_date: date, end_date: date) -> Path:
    # site_type is part of the key because site names repeat across tables
    # (e.g. "Izmir"/"Diger" appear in more than one of WIND/SOLAR/LOAD/HYDRO
    # SITES with different coordinates and variable sets); the date range is
    # part of the key so a wider re-run doesn't silently reuse a narrower
    # cached range; tier is part of the key so switching tiers (e.g. to
    # backfill a site that failed under the free tier) always makes a fresh
    # request instead of serving the other tier's cached result.
    safe_site = site.replace(" ", "_")
    return RAW_DIR / f"{tier}_{site_type}_{safe_site}_{start_date.isoformat()}_{end_date.isoformat()}.parquet"


def _is_rate_limited(response: requests.Response) -> bool:
    return response.status_code == 429


def _redact(text: str) -> str:
    """Strip the customer API key out of a string before it reaches a log.

    A connection error's message (e.g. urllib3's MaxRetryError) typically
    embeds the full attempted URL, including query params -- for a
    customer-tier request that means the apikey. Since 429/connection
    retries log the exception on every attempt, that log line would
    otherwise leak the key into the log file every time.
    """
    try:
        key = load_customer_api_key()
    except RuntimeError:
        return text
    return text.replace(key, "***") if key else text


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
        _redact(str(retry_state.outcome.exception())),
    ),
)
def _get_with_rate_limit_wait(url: str, params: dict) -> requests.Response:
    """GET with retry for both transient connection errors (exponential
    backoff, 5 attempts) and HTTP 429 (fixed 60s wait, 30 attempts).
    """
    response = requests.get(url, params=params, timeout=120)
    if _is_rate_limited(response):
        raise RateLimitError(f"429 from {url}")
    return response


@retry(
    retry=retry_if_exception_type((requests.RequestException, OpenMeteoError)),
    wait=wait_exponential(multiplier=1, min=1, max=30),
    stop=stop_after_attempt(10),
    reraise=True,
    before_sleep=lambda retry_state: logger.warning(
        "_request_range transient failure, retrying (attempt %d/10): %s",
        retry_state.attempt_number,
        _redact(str(retry_state.outcome.exception())),
    ),
)
def _request_range(
    lat: float, lon: float, start_date: date, end_date: date, variables: list[str], tier: str = "free"
) -> dict:
    if tier not in ("free", "customer", "forecast"):
        raise ValueError(f"tier must be 'free', 'customer', or 'forecast', got {tier!r}")

    if tier in ("free", "customer"):
        # The ERA5 availability lag is specific to the reanalysis archive;
        # the forecast endpoint has its own (unclamped here -- if a request
        # is too recent it will surface as a normal 4xx/empty response
        # rather than something we need to pre-empt).
        max_end = date.today() - timedelta(days=ARCHIVE_AVAILABILITY_LAG_DAYS)
        end_date = min(end_date, max_end)
        if end_date < start_date:
            raise OpenMeteoClientError(
                f"Requested range is entirely within the ERA5 availability lag "
                f"(no data before {max_end.isoformat()})."
            )
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": ",".join(variables),
        "timezone": "UTC",
        # Open-Meteo defaults wind_speed_unit to km/h. weather.aggregate's
        # power curve (cut-in/rated/cutout at 3/12/25) assumes m/s -- without
        # this, wind speeds arrive ~3.6x too large, so "cutout" (>=25) fires
        # constantly on perfectly ordinary wind and inverts the capacity
        # factor signal (confirmed: raw wind_speed_100m correlates with
        # ruzgar_urt at 0.4-0.8 per site, but the mis-united wind_cf_proxy
        # correlated at -0.05 to -0.50).
        "wind_speed_unit": "ms",
    }
    if tier == "customer":
        url = CUSTOMER_ARCHIVE
        params["apikey"] = load_customer_api_key()
    elif tier == "forecast":
        url = FORECAST
    else:
        url = ARCHIVE

    response = _get_with_rate_limit_wait(url, params)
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
                f"{url} returned 200 with a non-JSON body: {response.text[:200]!r}"
            ) from e
        if "hourly" not in payload:
            raise OpenMeteoError(f"Unexpected payload from {url}: {payload}")
        return payload
    safe_text = _redact(response.text[:500])
    if 400 <= response.status_code < 500:
        raise OpenMeteoClientError(f"{url} returned {response.status_code}: {safe_text}")
    raise OpenMeteoError(f"{url} returned {response.status_code}: {safe_text}")


def _payload_to_frame(payload: dict, variables: list[str]) -> pd.DataFrame:
    hourly = payload["hourly"]
    df = pd.DataFrame({"time_utc": pd.to_datetime(hourly["time"], utc=True)})
    for var in variables:
        df[var] = hourly.get(var)
    # Turkey has no DST; a fixed +3h shift from UTC is exact for all dates.
    df["Datetime"] = df["time_utc"].dt.tz_localize(None) + pd.Timedelta(hours=3)
    return df.drop(columns=["time_utc"])


def fetch_site_range(
    site_type: str,
    site: str,
    lat: float,
    lon: float,
    start_date: date,
    end_date: date,
    variables: list[str],
    tier: str = "free",
    force: bool = False,
) -> pd.DataFrame:
    """Fetch (or load from cache) one site's hourly weather for [start_date, end_date].

    `tier`: "free" (default, no key) or "customer" (paid, dedicated servers,
    requires an API key -- see load_customer_api_key()).
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = _cache_path(tier, site_type, site, start_date, end_date)

    if cache_file.exists() and not force:
        return pd.read_parquet(cache_file)

    payload = _request_range(lat, lon, start_date, end_date, variables, tier=tier)
    df = _payload_to_frame(payload, variables)
    df.to_parquet(cache_file, index=False)
    time.sleep(REQUEST_SLEEP_SECONDS)
    return df


def fetch_sites(
    site_type: str,
    sites: dict[str, dict[str, float]],
    variables: list[str],
    start_date: date,
    end_date: date,
    tier: str = "free",
    force: bool = False,
) -> dict[str, pd.DataFrame]:
    """Fetch the full [start_date, end_date] range for every site in a table.

    `site_type` (e.g. "wind"/"solar"/"load"/"hydro") is part of the cache
    key: site names repeat across WIND_SITES/SOLAR_SITES/LOAD_SITES/
    HYDRO_SITES with different coordinates and variable sets, so caching on
    name alone would serve the wrong table's data. `tier` ("free" or
    "customer") is also part of the cache key, so switching tiers always
    fetches fresh rather than reusing the other tier's cache -- see
    fetch_site_range.

    One request per site (not per site-year): returns {site_name: DataFrame}.
    """
    results: dict[str, pd.DataFrame] = {}
    for site in tqdm(sites, desc=f"fetch {site_type}/{tier}"):
        coord = sites[site]
        results[site] = fetch_site_range(
            site_type, site, coord["lat"], coord["lon"], start_date, end_date, variables, tier=tier, force=force
        )
    return results


# ---------------------------------------------------------------------------
# Reinstated: FORECAST (historical-forecast-api), used ONLY to compute
# weather-forecast-error features (wind_cf_wx_error etc. in
# weather.aggregate.aggregate_wx_error) -- archived operational NWP runs,
# i.e. "what would have been forecast at the time", as opposed to ARCHIVE's
# ERA5 reanalysis ("what actually happened"). Uses the SAME single-request-
# per-site-per-range fetch path as ARCHIVE (fetch_sites/fetch_site_range
# with tier="forecast") rather than the old per-year loop this project used
# before switching to whole-range requests -- no separate fetch loop here.
# ---------------------------------------------------------------------------

FORECAST = "https://historical-forecast-api.open-meteo.com/v1/forecast"


def find_forecast_archive_start(
    probe_lat: float = 39.93,
    probe_lon: float = 32.86,
    earliest_candidate: date = date(2015, 1, 1),
    latest_candidate: date = date(2022, 12, 31),
) -> date:
    """Binary-search the earliest date the FORECAST endpoint has data for.

    Verified in this project: returns 2016-12-31.
    """
    probe_date = date(2019, 1, 1)
    if _forecast_date_available(probe_lat, probe_lon, probe_date):
        latest_candidate = probe_date
    else:
        earliest_candidate = probe_date + timedelta(days=1)
    lo, hi = earliest_candidate, latest_candidate
    if not _forecast_date_available(probe_lat, probe_lon, hi):
        raise OpenMeteoError(f"FORECAST endpoint has no data even at upper bound {hi}.")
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
        "latitude": lat, "longitude": lon,
        "start_date": day.isoformat(), "end_date": day.isoformat(),
        "hourly": "temperature_2m", "timezone": "UTC",
    }
    response = _get_with_rate_limit_wait(FORECAST, params)
    if response.status_code != 200:
        return False
    payload = response.json()
    times = payload.get("hourly", {}).get("time", [])
    values = payload.get("hourly", {}).get("temperature_2m", [])
    return len(times) > 0 and any(v is not None for v in values)
