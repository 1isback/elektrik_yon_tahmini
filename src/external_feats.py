"""External-data derived features: GIP/ancillary-services (lagged, since
timing safety isn't confirmed the way PTF/GOP's is -- see
epias/fetch.py's fetch_gip_wap/fetch_ancillary docstrings) and FX/Brent
diffs and volatility (raw D-1-close columns are already safe to use
as-is, added directly to the base dataset by
external/add_fx_commodity_columns.py -- this module only adds their
derivatives).

GOP columns (gop_matched_bids, gop_matched_offers, gop_trade_volume_try)
are day-ahead-published same as PTF (see epias/fetch.py's fetch_dam_
clearing/fetch_dam_volume docstrings) and are used directly from the
base dataset without needing anything here.
"""

from __future__ import annotations

import pandas as pd

from src.config import MIN_LAG_HOURS


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # --- GIP (intraday market) -- NOT day-ahead known, always lagged ---
    out["gip_wap_lag24"] = df["gip_wap"].shift(MIN_LAG_HOURS)
    out["gip_ptf_spread_lag24"] = (df["gip_wap"] - df["PTF"]).shift(MIN_LAG_HOURS)

    # --- Ancillary services (Yan Hizmetler) -- timing not confirmed, lagged conservatively ---
    out["primary_reserve_volume_lag24"] = df["primary_reserve_volume"].shift(MIN_LAG_HOURS)
    out["primary_reserve_price_lag24"] = df["primary_reserve_price"].shift(MIN_LAG_HOURS)
    out["secondary_reserve_volume_lag24"] = df["secondary_reserve_volume"].shift(MIN_LAG_HOURS)
    out["secondary_reserve_price_lag24"] = df["secondary_reserve_price"].shift(MIN_LAG_HOURS)

    # --- FX / Brent (D-1 close, already safe as-is -- derivatives only) ---
    out["usdtry_diff_1d"] = df["usdtry_close"].diff(24)
    out["usdtry_vol_30d"] = df["usdtry_close"].diff(24).rolling(24 * 30, min_periods=24).std()
    out["eurtry_diff_1d"] = df["eurtry_close"].diff(24)
    out["brent_diff_1d"] = df["brent_usd_bbl"].diff(24)
    out["brent_vol_30d"] = df["brent_usd_bbl"].diff(24).rolling(24 * 30, min_periods=24).std()

    return out
