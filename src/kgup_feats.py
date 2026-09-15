"""KGUP-derived features: no external data needed, highest expected value.

Adapted to this project's actual 14-source breakdown (src/config.py's
SOURCES) -- the "nukleer" source named in the original brief for 3a/3c
does not exist as a separate column in this dataset (see config.py's
module docstring) and is skipped.

3a: revision (son_kgup - ilk_kgup). No leakage -- both are known at
    planning time, before real-time. NaN for 2020-2022 where *_ilk_kgup
    doesn't exist (see epias/backfill.py), consistent with has_ilk_kgup.

3b: deviation (urt - son_kgup), i.e. how far realized generation missed
    the finalized plan. ALWAYS lagged >= MIN_LAG_HOURS (24h) before use,
    since urt is only known after the fact. Intermediate _dev_{s} columns
    (leading underscore) are the un-lagged raw deviation -- kept in the
    returned frame for inspection but must be excluded from features_X
    (src/build.py strips underscore-prefixed columns).

    Rolling windows are computed on the ALREADY-shifted series
    (`_dev.shift(24).rolling(168)`, never `.rolling(168).shift(24)`) per
    the brief's explicit ordering requirement, so every value in the
    window is guaranteed >=24h old at the row it's attached to.

3c: balance indicators, all from son_kgup + Tahmin_Tuketim (both known at
    planning time) -- no lag needed, no leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FLEXIBLE, MIN_LAG_HOURS, MUST_RUN, SOURCES, THERMAL, VRE

# 3a: sources to compute revision for (nukleer excluded, doesn't exist here).
REVISION_SOURCES = ["toplam", "gunes", "ruzgar", "barajli", "akarsu", "dogalgaz", "linyit", "ithalKomur", "tasKomur", "jeotermal"]

# 3b: sources to compute lag24 deviation for.
DEVIATION_LAG24_SOURCES = ["toplam", "gunes", "ruzgar", "barajli", "akarsu", "dogalgaz", "linyit", "ithalKomur"]


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.replace(0, np.nan)


def _same_hour_prior_days_mean(series: pd.Series, n_days: int) -> pd.Series:
    """Mean of this hour-of-day's value on each of the prior n_days days
    (shift(1) within the hour-group excludes today, so this is safe at
    >=24h lag automatically -- the most recent value it can see is
    yesterday's same hour).
    """
    key = pd.DataFrame({"hour": series.index.hour, "val": series.values}, index=series.index)
    out = pd.Series(index=series.index, dtype=float)
    for _, sub in key.groupby("hour"):
        sub_sorted = sub.sort_index()
        out.loc[sub_sorted.index] = sub_sorted["val"].shift(1).rolling(n_days, min_periods=1).mean().values
    return out


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # --- 3a: revision (son_kgup - ilk_kgup) ---
    for s in REVISION_SOURCES:
        out[f"kgup_rev_{s}"] = df[f"{s}_son_kgup"] - df[f"{s}_ilk_kgup"]

    out["kgup_rev_toplam_pct"] = _safe_div(out["kgup_rev_toplam"], df["toplam_ilk_kgup"])
    out["kgup_rev_thermal"] = sum(out[f"kgup_rev_{s}"] for s in THERMAL if f"kgup_rev_{s}" in out)
    out["kgup_rev_vre"] = sum(out[f"kgup_rev_{s}"] for s in VRE if f"kgup_rev_{s}" in out)
    out["kgup_rev_direction"] = np.sign(out["kgup_rev_toplam"])
    out["kgup_rev_abs_sum"] = sum(out[f"kgup_rev_{s}"].abs() for s in REVISION_SOURCES)

    # --- 3b: deviation (urt - son_kgup), intermediate + lagged/rolled ---
    for s in SOURCES:
        if s == "toplam":
            continue
        if f"{s}_urt" in df.columns and f"{s}_son_kgup" in df.columns:
            out[f"_dev_{s}"] = df[f"{s}_urt"] - df[f"{s}_son_kgup"]
    out["_dev_toplam"] = df["toplam_urt"] - df["toplam_son_kgup"]
    out["_dev_vre"] = out["_dev_ruzgar"] + out["_dev_gunes"]

    for s in DEVIATION_LAG24_SOURCES:
        out[f"dev_{s}_lag24"] = out[f"_dev_{s}"].shift(MIN_LAG_HOURS)
    out["dev_ruzgar_lag48"] = out["_dev_ruzgar"].shift(48)

    shifted_ruzgar = out["_dev_ruzgar"].shift(MIN_LAG_HOURS)
    out["dev_ruzgar_roll7d_mean"] = shifted_ruzgar.rolling(168, min_periods=24).mean()
    out["dev_ruzgar_roll7d_std"] = shifted_ruzgar.rolling(168, min_periods=24).std()
    out["dev_ruzgar_same_hour_7d"] = _same_hour_prior_days_mean(out["_dev_ruzgar"], 7)

    shifted_gunes = out["_dev_gunes"].shift(MIN_LAG_HOURS)
    out["dev_gunes_roll7d_mean"] = shifted_gunes.rolling(168, min_periods=24).mean()

    shifted_dogalgaz = out["_dev_dogalgaz"].shift(MIN_LAG_HOURS)
    out["dev_dogalgaz_roll7d_mean"] = shifted_dogalgaz.rolling(168, min_periods=24).mean()

    shifted_toplam = out["_dev_toplam"].shift(MIN_LAG_HOURS)
    out["dev_toplam_roll7d_mean"] = shifted_toplam.rolling(168, min_periods=24).mean()
    out["dev_toplam_roll7d_std"] = shifted_toplam.rolling(168, min_periods=24).std()

    out["dev_vre_lag24"] = out["_dev_vre"].shift(MIN_LAG_HOURS)
    out["dev_vre_roll7d_mean"] = out["_dev_vre"].shift(MIN_LAG_HOURS).rolling(168, min_periods=24).mean()

    # --- 3c: balance indicators (son_kgup + Tahmin_Tuketim, no lag needed) ---
    out["kgup_minus_load_forecast"] = df["toplam_son_kgup"] - df["Tahmin_Tuketim"]
    out["kgup_reserve_margin"] = _safe_div(out["kgup_minus_load_forecast"], df["Tahmin_Tuketim"])

    thermal_cols = [f"{s}_son_kgup" for s in THERMAL]
    flexible_cols = [f"{s}_son_kgup" for s in FLEXIBLE]
    must_run_cols = [f"{s}_son_kgup" for s in MUST_RUN]
    out["kgup_thermal_total"] = df[thermal_cols].sum(axis=1)
    out["kgup_flexible_capacity"] = df[flexible_cols].sum(axis=1)
    out["kgup_must_run_total"] = df[must_run_cols].sum(axis=1)
    out["kgup_must_run_ratio"] = _safe_div(out["kgup_must_run_total"], df["toplam_son_kgup"])

    out["vre_kgup_total"] = df["ruzgar_son_kgup"] + df["gunes_son_kgup"]
    out["vre_share_of_kgup"] = _safe_div(out["vre_kgup_total"], df["toplam_son_kgup"])
    out["vre_share_of_load"] = _safe_div(out["vre_kgup_total"], df["Tahmin_Tuketim"])
    out["ruzgar_share_of_load"] = _safe_div(df["ruzgar_son_kgup"], df["Tahmin_Tuketim"])
    out["gunes_share_of_load"] = _safe_div(df["gunes_son_kgup"], df["Tahmin_Tuketim"])

    out["residual_load_forecast"] = df["Tahmin_Tuketim"] - out["vre_kgup_total"]
    out["residual_load_ramp_1h"] = out["residual_load_forecast"].diff(1)
    out["residual_load_ramp_3h"] = out["residual_load_forecast"].diff(3)

    non_toplam_sources = [s for s in SOURCES if s != "toplam"]
    shares_sq = pd.DataFrame(
        {s: _safe_div(df[f"{s}_son_kgup"], df["toplam_son_kgup"]) ** 2 for s in non_toplam_sources}
    )
    out["kgup_hhi"] = shares_sq.sum(axis=1)

    return out
