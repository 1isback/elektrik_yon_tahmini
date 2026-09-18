"""Layer-2 (dynamic intraday refinement) meta-model training set. Builds
one row per (decision_time T, target_hour H) pair, with features
reflecting ONLY what would genuinely have been knowable at T, and the
actual realized direction at H as the target. Rows are generated for a
fixed grid of lead times (hours_ahead = H - T) rather than every
possible T -- hours_ahead is itself a feature, so the meta-model learns
a smooth relationship across lead times instead of needing a row for
every integer T.

LEAD_TIMES_HOURS spans the layer-2 operating cycle discussed for this
project: 24h (~the 17:00-next-day baseline call) down to 1h (near-
real-time refinement just before delivery).

Known, documented simplifications (data limitations, not hidden):
  - ariza "known by T" uses caseStartDate as a proxy for report time --
    the MMS API gives no separate filing timestamp, only the outage's
    own start time. This is optimistic: real-world reporting can lag
    the actual start by minutes to hours within the same day.
  - bakim "known by T" uses (caseStartDate - 2 days) as a proxy, per
    the >=2-day-ahead filing regulation -- conservative, since many are
    filed earlier than the deadline, so a real system often knows MORE
    than this by T.
  - Weather features here are ERA5-actual "recent nowcast trend" (what
    ACTUALLY happened in the last few hours before T), not a
    reconstructed forecast-as-of-T for H itself. Layer 1's own features
    already carry day-ahead-safe forecast-based weather signals; layer
    2's marginal weather contribution is meant to be the recent-actual
    surprise layer 1 doesn't see, not a full forecast reconstruction
    (the raw FORECAST-tier cache from FAZ 6 exists and could support
    that as a future enhancement).
  - Consumption delta respects the user-specified 2-hour safety margin
    on top of each lead time, since the realized-consumption table is
    often not actually updated the instant an hour passes.

CLI:
    python -m src.layer2_features
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from epias.fetch import fetch_mms

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

LEAD_TIMES_HOURS = [1, 2, 3, 6, 12, 18, 24]
CONSUMPTION_SAFETY_MARGIN_HOURS = 2
OUTPUT_PATH = Path("data/processed/layer2_training.parquet")


def _mms_lead_hours_table(cases: pd.DataFrame, known_offset_hours: float) -> pd.DataFrame:
    """Explodes MMS cases into (hour, loss, lead_hours) rows, where
    lead_hours = hours between "known_at" (caseStartDate - known_offset_hours)
    and the affected hour -- how far ahead of that hour this case's
    contribution was already knowable. ariza: known_offset_hours=0
    (known at caseStartDate). bakim: known_offset_hours=48 (known
    caseStartDate minus 2 days, the regulatory minimum).
    """
    rows = []
    for _, row in cases.iterrows():
        known_at = pd.Timestamp(row["caseStartDate"]).tz_localize(None) - pd.Timedelta(hours=known_offset_hours)
        details = row.get("faultDetails")
        if hasattr(details, "__len__") and len(details) > 0:
            for d in details:
                hour = pd.Timestamp(d["hour"]).tz_localize(None)
                rows.append((hour, d["faultCausedPowerLoss"], (hour - known_at).total_seconds() / 3600))
        else:
            start = pd.Timestamp(row["caseStartDate"]).tz_localize(None).floor("h")
            end = pd.Timestamp(row["caseEndDate"]).tz_localize(None).ceil("h")
            loss = row["operatorPower"] - row["capacityAtCaseTime"]
            if loss <= 0 or start >= end:
                continue
            for hour in pd.date_range(start, end, freq="h", inclusive="left"):
                rows.append((hour, loss, (hour - known_at).total_seconds() / 3600))
    if not rows:
        return pd.DataFrame(columns=["hour", "loss", "lead_hours"])
    return pd.DataFrame(rows, columns=["hour", "loss", "lead_hours"])


def _mms_known_by_lead(exploded: pd.DataFrame, index: pd.DatetimeIndex, lead: int) -> pd.Series:
    """Hourly series: for each hour H in `index`, sum of `loss` from
    exploded rows affecting H that were already knowable >= `lead` hours
    ahead of H.
    """
    if exploded.empty:
        return pd.Series(0.0, index=index)
    subset = exploded[exploded["lead_hours"] >= lead]
    hourly = subset.groupby("hour")["loss"].sum()
    return hourly.reindex(index).fillna(0.0)


def build(base: pd.DataFrame, ariza_cases: pd.DataFrame, bakim_cases: pd.DataFrame) -> pd.DataFrame:
    idx = base.index
    ariza_exploded = _mms_lead_hours_table(ariza_cases, known_offset_hours=0)
    bakim_exploded = _mms_lead_hours_table(bakim_cases, known_offset_hours=48)

    gip_spread = base["gip_wap"] - base["PTF"]
    cons_error = base["Tuketim"] - base["Tahmin_Tuketim"]

    frames = []
    for lead in LEAD_TIMES_HOURS:
        out = pd.DataFrame(index=idx)
        out["hours_ahead"] = lead
        out["layer1_oof_prob_yal"] = base["layer1_oof_prob_yal"]

        out["gip_wap_recent_mean3h"] = base["gip_wap"].rolling(3).mean().shift(lead)
        out["gip_ptf_spread_recent_mean3h"] = gip_spread.rolling(3).mean().shift(lead)

        out["wind_cf_recent"] = base["wind_cf_proxy"].shift(lead)
        out["solar_cf_recent"] = base["solar_cf_proxy"].shift(lead)
        out["temp_pw_recent"] = base["temp_pw"].shift(lead)
        out["temp_pw_recent_diff3h"] = base["temp_pw"].diff(3).shift(lead)

        cons_lag = lead + CONSUMPTION_SAFETY_MARGIN_HOURS
        out["consumption_error_recent_mean3h"] = cons_error.rolling(3).mean().shift(cons_lag)

        out["ariza_capacity_loss_known"] = _mms_known_by_lead(ariza_exploded, idx, lead)
        out["bakim_capacity_loss_known"] = _mms_known_by_lead(bakim_exploded, idx, lead)

        out["target_direction_binary"] = base["target_direction_binary"]
        frames.append(out)

    result = pd.concat(frames, axis=0)
    result.index.name = "Datetime"
    return result


def run() -> pd.DataFrame:
    # dataset_full.parquet, NOT birlesik_veriseti.csv: weather-derived
    # columns (wind_cf_proxy, solar_cf_proxy, temp_pw) only exist in the
    # built pipeline output, never written back to the base CSV. This
    # also still has Tuketim/NetTalimat/etc unfiltered (features_X strips
    # those as LEAKY, but layer 2 legitimately needs realized Tuketim
    # here, lagged by hand via CONSUMPTION_SAFETY_MARGIN_HOURS).
    base = pd.read_parquet("data/processed/dataset_full.parquet").set_index("Datetime").sort_index()
    oof = pd.read_parquet("data/processed/layer1_oof.parquet").set_index("Datetime")
    base = base.join(oof[["layer1_oof_prob_yal"]])

    start_date, end_date = base.index.min().date(), base.index.max().date()
    logger.info("Fetching MMS cases for %s to %s", start_date, end_date)
    ariza_cases = fetch_mms(start_date, end_date, "ariza")
    bakim_cases = fetch_mms(start_date, end_date, "bakim")

    logger.info("Building layer-2 training table (%d lead times x %d hours)", len(LEAD_TIMES_HOURS), len(base))
    result = build(base, ariza_cases, bakim_cases)

    n_before_drop = len(result)
    result = result.dropna(subset=["layer1_oof_prob_yal", "target_direction_binary"])
    feature_cols = [c for c in result.columns if c not in ("target_direction_binary",)]
    result = result.dropna(subset=feature_cols)
    logger.info("Rows: %d built, %d after dropping NaN (missing OOF / lookback warm-up)", n_before_drop, len(result))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.reset_index().to_parquet(OUTPUT_PATH, index=False)
    logger.info("Wrote %s", OUTPUT_PATH)
    return result


if __name__ == "__main__":
    run()
