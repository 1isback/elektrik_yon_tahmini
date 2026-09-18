"""EPİAŞ Şeffaflık Platformu (Transparency Platform) client, via the eptr2
package, chunked (<=90 days per call -- the API rejects ranges over 3
months) and cached.

Two services are used:
  - "rt-gen" (Gerçekleşen Üretim / Real-Time Generation): hourly generation
    by fuel/source, used to backfill the *_urt columns.
  - "load-plan" (Yük Tahmin Planı / Load Forecast Plan): next-day hourly
    consumption forecast, used to backfill Tahmin_Tuketim.

Credentials: read from a .env file at the repo root (epias_user_name /
epias_password, matching what's already there from the Open-Meteo setup)
or the EPTR_USERNAME / EPTR_PASSWORD env vars eptr2 itself expects. Never
hardcoded. IMPORTANT: EPTR2 is always constructed with use_dotenv=False --
eptr2's own dotenv loader was observed corrupting this project's .env file
(appending a stray non-KEY=VALUE line after a successful login, which then
made its own parser crash on the next run). We pass credentials directly
as constructor arguments instead, sidestepping it touching .env at all.
"""

from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw/epias")
ENV_FILE = Path(".env")

MAX_DAYS_PER_CALL = 90


def load_epias_credentials() -> tuple[str, str]:
    if ENV_FILE.exists():
        env = {}
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            env[key.strip().lower()] = value.strip().strip('"').strip("'")
        username = env.get("epias_user_name") or env.get("eptr_username")
        password = env.get("epias_password") or env.get("eptr_password")
        if username and password:
            return username, password
    raise RuntimeError(
        "No EPİAŞ credentials found. Add epias_user_name=... and epias_password=... "
        "to a .env file at the repo root."
    )


def _get_client():
    from eptr2 import EPTR2  # imported lazily so this module is importable without eptr2 installed

    username, password = load_epias_credentials()
    return EPTR2(username=username, password=password, use_dotenv=False)


def _date_chunks(start_date: date, end_date: date, max_days: int = MAX_DAYS_PER_CALL) -> list[tuple[date, date]]:
    chunks = []
    chunk_start = start_date
    while chunk_start <= end_date:
        chunk_end = min(chunk_start + timedelta(days=max_days - 1), end_date)
        chunks.append((chunk_start, chunk_end))
        chunk_start = chunk_end + timedelta(days=1)
    return chunks


@retry(
    retry=retry_if_exception_type(Exception),
    wait=wait_exponential(multiplier=2, min=5, max=90),
    stop=stop_after_attempt(8),
    reraise=True,
    before_sleep=lambda retry_state: logger.warning(
        "EPİAŞ call transient failure, retrying (attempt %d/8): %s",
        retry_state.attempt_number,
        retry_state.outcome.exception(),
    ),
)
def _call(eptr, service_key: str, start_date: date, end_date: date, **extra_params) -> pd.DataFrame:
    return eptr.call(service_key, start_date=str(start_date), end_date=str(end_date), **extra_params)


def _fetch_chunked(service_key: str, start_date: date, end_date: date, force: bool = False, **extra_params) -> pd.DataFrame:
    """Chunked + cached fetch. A short sleep after every real (non-cached)
    API call keeps well under EPİAŞ's observed 80 req/min throttle -- the
    dataset's full 2020-2026 range needs ~25 chunks per service, and
    running several services back-to-back without pacing was seen to
    exhaust the retry budget on 429s (see git history around FAZ 7).

    extra_params: passed straight through to eptr.call() (e.g. region_id,
    message_type_id for "mms") and folded into the cache filename so
    different param combinations never collide.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    param_suffix = "".join(f"_{k}{v}" for k, v in sorted(extra_params.items()))
    eptr = None
    frames = []
    for chunk_start, chunk_end in _date_chunks(start_date, end_date):
        cache_file = RAW_DIR / f"{service_key}{param_suffix}_{chunk_start.isoformat()}_{chunk_end.isoformat()}.parquet"
        if cache_file.exists() and not force:
            frames.append(pd.read_parquet(cache_file))
            continue
        if eptr is None:
            eptr = _get_client()
        df = _call(eptr, service_key, chunk_start, chunk_end, **extra_params)
        df.to_parquet(cache_file, index=False)
        frames.append(df)
        time.sleep(1.0)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _add_datetime_column(df: pd.DataFrame) -> pd.DataFrame:
    # EPİAŞ genuinely has no data for some individual days (observed: a
    # single day's load-plan can come back as a fully empty, columnless
    # DataFrame) -- not a bug in our request, just a real gap on their
    # side. Return an empty-but-well-formed frame instead of KeyError'ing
    # on the missing "date" column.
    if df.empty or "date" not in df.columns:
        return pd.DataFrame({"Datetime": pd.Series(dtype="datetime64[ns]")})
    df["Datetime"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    # EPİAŞ has been observed to return one whole day duplicated verbatim
    # within an otherwise-correct chunk (seen: anc-sf-qty 2025-04-30, all
    # 24 hours repeated twice with identical values) -- a data-quality
    # quirk on their side, not a second real record. Drop exact dupes by
    # Datetime, keeping the first, so downstream reindex() never sees
    # duplicate labels.
    df = df.drop_duplicates(subset="Datetime", keep="first")
    return df


def fetch_rt_gen(start_date: date, end_date: date, force: bool = False) -> pd.DataFrame:
    """Hourly realized generation by fuel/source (licensed plants), Datetime-indexed (TR local)."""
    return _add_datetime_column(_fetch_chunked("rt-gen", start_date, end_date, force=force))


def fetch_unlicensed_gen(start_date: date, end_date: date, force: bool = False) -> pd.DataFrame:
    """Hourly YEKDEM unlicensed (license-exempt / rooftop etc.) generation by
    source, Datetime-indexed (TR local). Turkey's official *_urt totals for
    gunes/toplam combine this with fetch_rt_gen's licensed-only figures --
    rt-gen alone undercounts gunes_urt by roughly the size of this table
    (see epias/backfill.py's module docstring for the empirical check).
    """
    return _add_datetime_column(_fetch_chunked("ren-ul-gen", start_date, end_date, force=force))


def fetch_kgup_v1(start_date: date, end_date: date, force: bool = False) -> pd.DataFrame:
    """Hourly first-version KGÜP (Kesinlesmis Gunluk Uretim Plani / Final
    Daily Production Program, first version) by fuel/source, Datetime-
    indexed (TR local). Field names (gunes, akarsu, toplam, ...) match this
    project's *_ilk_kgup columns almost exactly (verified: r=1.0 against
    every already-populated *_ilk_kgup column).

    IMPORTANT: this "first version" KGÜP was not published as a separate
    report before some date in H2 2022 (probed: still all-zero as of
    2022-06-01, real data by 2023-01-01; the exact cutover date is not
    pinned down). Before that date the API returns every field as a
    literal 0, not an empty response -- toplam (total generation) being
    exactly 0 for a real hour is physically impossible, so any row where
    it's 0 is treated as "no data" and nulled out here rather than fed
    downstream as if the whole country generated nothing that hour.
    """
    df = _add_datetime_column(_fetch_chunked("kgup-v1", start_date, end_date, force=force))
    if "toplam" in df.columns:
        no_data = df["toplam"] == 0
        value_cols = [c for c in df.columns if c not in ("date", "time", "Datetime")]
        df.loc[no_data, value_cols] = pd.NA
    return df


def fetch_load_plan(start_date: date, end_date: date, force: bool = False) -> pd.DataFrame:
    """Hourly next-day load forecast (the `lep` column), Datetime-indexed (TR local)."""
    return _add_datetime_column(_fetch_chunked("load-plan", start_date, end_date, force=force))


def fetch_kgup(start_date: date, end_date: date, force: bool = False) -> pd.DataFrame:
    """Hourly final-version KGÜP by fuel/source (same field names as
    fetch_kgup_v1), Datetime-indexed (TR local). Maps to this project's
    *_son_kgup columns -- verified r=1.0, exact match against every
    already-populated one. Verified with real (nonzero) data back to
    2020-01-01, but the same all-zero-means-no-data guard as
    fetch_kgup_v1 is applied here too, defensively.
    """
    df = _add_datetime_column(_fetch_chunked("kgup", start_date, end_date, force=force))
    if "toplam" in df.columns:
        no_data = df["toplam"] == 0
        value_cols = [c for c in df.columns if c not in ("date", "time", "Datetime")]
        df.loc[no_data, value_cols] = pd.NA
    return df


def fetch_rt_cons(start_date: date, end_date: date, force: bool = False) -> pd.DataFrame:
    """Hourly realized consumption (the `consumption` column), Datetime-
    indexed (TR local). Maps to this project's Tuketim column -- verified
    exact match against already-populated rows.
    """
    return _add_datetime_column(_fetch_chunked("rt-cons", start_date, end_date, force=force))


def fetch_ptf(start_date: date, end_date: date, force: bool = False) -> pd.DataFrame:
    """Hourly Market Clearing Price / PTF (the `price` column, TL/MWh),
    Datetime-indexed (TR local).
    """
    return _add_datetime_column(_fetch_chunked("mcp", start_date, end_date, force=force))


def fetch_smf(start_date: date, end_date: date, force: bool = False) -> pd.DataFrame:
    """Hourly System Marginal Price / SMF (the `systemMarginalPrice`
    column, TL/MWh), Datetime-indexed (TR local).
    """
    return _add_datetime_column(_fetch_chunked("smp", start_date, end_date, force=force))


def fetch_system_direction(start_date: date, end_date: date, force: bool = False) -> pd.DataFrame:
    """Hourly system direction (`systemDirection`: Enerji Fazlasi/Acigi/
    Dengede, `smpDirectionId`), Datetime-indexed (TR local). Maps to this
    project's yal_yat: verified consistent with NetTalimat's sign (Enerji
    Acigi/deficit = positive NetTalimat = YAL needed; Enerji Fazlasi/
    surplus = negative NetTalimat = YAT needed).
    """
    return _add_datetime_column(_fetch_chunked("smp-dir", start_date, end_date, force=force))


def fetch_dam_clearing(start_date: date, end_date: date, force: bool = False) -> pd.DataFrame:
    """Hourly GOP (day-ahead market) matched bid/offer volume (MWh),
    Datetime-indexed (TR local). Day-ahead-published, same safety as PTF.
    """
    return _add_datetime_column(_fetch_chunked("dam-clearing", start_date, end_date, force=force))


def fetch_dam_volume(start_date: date, end_date: date, force: bool = False) -> pd.DataFrame:
    """Hourly GOP day-ahead market trade volume (TL, monetary), Datetime-
    indexed (TR local). Day-ahead-published, same safety as PTF.
    """
    return _add_datetime_column(_fetch_chunked("dam-volume", start_date, end_date, force=force))


def fetch_gip_wap(start_date: date, end_date: date, force: bool = False) -> pd.DataFrame:
    """Hourly GIP (intraday market) volume-weighted average price (TL/MWh),
    Datetime-indexed (TR local). Unlike GOP/PTF, GIP trades continuously up
    to near real-time, so this reflects information NOT known a day ahead
    -- always lag before use (see src/external_feats.py).
    """
    return _add_datetime_column(_fetch_chunked("wap", start_date, end_date, force=force))


def fetch_ancillary(service_key: str, start_date: date, end_date: date, force: bool = False) -> pd.DataFrame:
    """Hourly ancillary-services (Yan Hizmetler) data for one of the four
    primary/secondary frequency capacity services: "anc-pf-qty" (primary
    volume), "anc-pfk" (primary price), "anc-sf-qty" (secondary volume),
    "anc-sfk" (secondary price). Datetime-indexed (TR local).
    """
    return _add_datetime_column(_fetch_chunked(service_key, start_date, end_date, force=force))


MMS_MESSAGE_TYPE = {"ariza": 0, "bakim": 2}


def fetch_mms(start_date: date, end_date: date, message_type: str, force: bool = False) -> pd.DataFrame:
    """Piyasa Mesaj Sistemi (Market Message System / UMM): power-plant
    outage ("ariza", message_type_id=0) or planned-maintenance ("bakim",
    message_type_id=2) case records for the whole country (region_id=1,
    Turkey's only region in this service -- verified via mms-region-list).

    Returns CASE-level rows (caseStartDate/caseEndDate spans, orgName,
    powerPlantName, uevcbName, operatorPower, capacityAtCaseTime, reason,
    id, uevcbId, faultDetails), NOT an hourly series -- this is a
    fundamentally different shape from the other fetch_* functions here
    (event records, not one row per hour), so _add_datetime_column does
    not apply. faultDetails is a nested list of {hour, remainingCapacity,
    preFaultPower, faultCausedPowerLoss, faultCausedEnergyLoss} dicts,
    already computed by EPIAS itself -- see mms_to_hourly_capacity_loss()
    for turning this into an hourly nationwide capacity-loss series.

    Timing/regulatory notes (relevant for how often to poll this live,
    not for this historical-backfill fetch itself): "ariza" notices can
    only be filed for the SAME day (or, after 22:00 local, also for the
    next day) -- new ones can appear at any hour as real breakdowns
    happen, so a live/serving use of this needs frequent (e.g. hourly)
    polling to stay current. "bakim" notices must be filed at least 2
    days ahead of the maintenance start, so maintenance info for the
    next 1-2 days is guaranteed already complete whenever this is
    queried -- a daily poll is enough for that one.
    """
    if message_type not in MMS_MESSAGE_TYPE:
        raise ValueError(f"message_type must be one of {list(MMS_MESSAGE_TYPE)}, got {message_type!r}")
    return _fetch_chunked(
        "mms", start_date, end_date, force=force,
        region_id=1, message_type_id=MMS_MESSAGE_TYPE[message_type],
    )


def fetch_bpm_up(start_date: date, end_date: date, force: bool = False) -> pd.DataFrame:
    """Hourly Balancing Power Market up-regulation instructions, including
    the `net` column (net regulation instruction quantity), Datetime-
    indexed (TR local). Maps to this project's NetTalimat column --
    verified exact match against already-populated rows (bpm-down's `net`
    field is identical; either service works).
    """
    return _add_datetime_column(_fetch_chunked("bpm-up", start_date, end_date, force=force))
