"""FX and commodity data client: EUR/USD->TRY exchange rates and Brent
crude, from sources outside EPIAS (EPIAS has no FX/commodity data).

Sources:
  - FX: Frankfurter (https://api.frankfurter.app or .dev/v1), free, no API
    key, daily rates from the ECB reference dataset. Confirmed working
    against both the .app and .dev/v1 hosts; .dev/v2 does NOT exist (404).
  - Brent crude: yfinance, ticker "BZ=F" (ICE Brent Crude futures),
    unofficial Yahoo Finance wrapper, daily OHLCV.

Both are daily, business-days-only series (no weekend/holiday quotes).
Caller is responsible for the D-1-forward-fill-to-hourly join -- see
external/add_fx_commodity_columns.py.

NOT available from any free, durable source found (researched): TTF
natural gas (EUR/MWh), API2 coal (USD/t), EUA carbon (EUR/t). These are
added as NaN placeholder columns rather than backed by a fragile/
unofficial proxy ticker -- see add_fx_commodity_columns.py's docstring.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import pandas as pd
import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw/external")

FRANKFURTER_URL = "https://api.frankfurter.app/{start}..{end}"


@retry(
    retry=retry_if_exception_type(Exception),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(5),
    reraise=True,
)
def _frankfurter_call(start_date: date, end_date: date, base_ccy: str, quote_ccy: str) -> dict:
    resp = requests.get(
        FRANKFURTER_URL.format(start=start_date.isoformat(), end=end_date.isoformat()),
        params={"from": base_ccy, "to": quote_ccy},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def fetch_fx(base: str, quote: str, start_date: date, end_date: date, force: bool = False) -> pd.DataFrame:
    """Daily {base}/{quote} close rate, Date-indexed, via Frankfurter's
    `from`/`to` params (both USD and EUR work as `from`).
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = RAW_DIR / f"fx_{base}{quote}_{start_date.isoformat()}_{end_date.isoformat()}.parquet"
    if cache_file.exists() and not force:
        return pd.read_parquet(cache_file)

    payload = _frankfurter_call(start_date, end_date, base, quote)
    rates = payload["rates"]
    df = pd.DataFrame(
        {"Date": pd.to_datetime(list(rates.keys())), "close": [v[quote] for v in rates.values()]}
    ).sort_values("Date").reset_index(drop=True)
    df.to_parquet(cache_file, index=False)
    return df


def fetch_brent(start_date: date, end_date: date, force: bool = False) -> pd.DataFrame:
    """Daily Brent crude close (USD/bbl), Date-indexed, via yfinance ticker
    BZ=F. yfinance's end is exclusive, so end_date+1 day is requested.
    """
    import yfinance as yf

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = RAW_DIR / f"brent_{start_date.isoformat()}_{end_date.isoformat()}.parquet"
    if cache_file.exists() and not force:
        return pd.read_parquet(cache_file)

    raw = yf.download(
        "BZ=F",
        start=start_date.isoformat(),
        end=(end_date + pd.Timedelta(days=1)).isoformat(),
        progress=False,
        auto_adjust=True,
    )
    if raw.empty:
        raise RuntimeError(f"yfinance returned no Brent data for {start_date}..{end_date}")
    close = raw["Close"]
    if hasattr(close, "columns"):  # MultiIndex columns when yfinance groups by ticker
        close = close.iloc[:, 0]
    df = pd.DataFrame({"Date": pd.to_datetime(raw.index).tz_localize(None), "close": close.values})
    df.to_parquet(cache_file, index=False)
    return df
