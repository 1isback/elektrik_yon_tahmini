"""Aggregation for Piyasa Mesaj Sistemi (MMS) outage/maintenance case
records (see epias.fetch.fetch_mms) into an hourly nationwide capacity-
loss series.
"""

from __future__ import annotations

import pandas as pd


def mms_to_hourly_capacity_loss(cases: pd.DataFrame) -> pd.Series:
    """Explodes every case's faultDetails (a per-hour capacity-loss
    breakdown EPIAS itself already computes) into a flat (Datetime,
    faultCausedPowerLoss) table and sums across all simultaneously
    active cases per hour -- total MW of capacity offline nationwide
    that hour, for whichever message_type (ariza/bakim) `cases` holds.
    """
    if cases.empty:
        return pd.Series(dtype=float, name="capacity_loss_mw")

    # A parquet round-trip (the on-disk cache in epias.fetch) turns this
    # nested list-of-dicts column into numpy.ndarray, not list -- checking
    # for list only would silently drop every cached (as opposed to
    # freshly-fetched) row. hasattr(..., "__len__") covers both.
    rows = [d for details in cases["faultDetails"] if hasattr(details, "__len__") and len(details) > 0 for d in details]
    if not rows:
        return pd.Series(dtype=float, name="capacity_loss_mw")

    exploded = pd.DataFrame(rows)
    exploded["Datetime"] = pd.to_datetime(exploded["hour"]).dt.tz_localize(None)
    hourly = exploded.groupby("Datetime")["faultCausedPowerLoss"].sum()
    hourly.name = "capacity_loss_mw"
    return hourly.sort_index()


def mms_maintenance_to_hourly_capacity_loss(cases: pd.DataFrame, clip_end: pd.Timestamp | None = None) -> pd.Series:
    """"bakim" (message_type_id=2) records have an EMPTY faultDetails for
    every case -- verified empirically (EPIAS only computes the per-hour
    breakdown for "ariza"). Derives a constant per-case hourly loss
    instead: operatorPower - capacityAtCaseTime, held flat across every
    hour in [caseStartDate, caseEndDate), summed across overlapping
    cases.

    `clip_end`: some cases carry a far-future or placeholder caseEndDate
    (a multi-year maintenance window, or an estimate for a still-ongoing
    one) -- observed values as far out as 2027 when fetched in 2026.
    Pass the fetch's requested end_date here to cap every case's
    contribution there; without it the returned series can extend (and
    inflate any describe()/aggregate over it) far past what was actually
    asked for. A live poll wanting to see known future maintenance may
    deliberately omit this.
    """
    if cases.empty:
        return pd.Series(dtype=float, name="capacity_loss_mw")

    parts = []
    for _, row in cases.iterrows():
        start = pd.Timestamp(row["caseStartDate"]).tz_localize(None).floor("h")
        end = pd.Timestamp(row["caseEndDate"]).tz_localize(None).ceil("h")
        if clip_end is not None:
            end = min(end, clip_end)
        loss = row["operatorPower"] - row["capacityAtCaseTime"]
        if loss <= 0 or start >= end:
            continue
        hours = pd.date_range(start, end, freq="h", inclusive="left")
        parts.append(pd.Series(loss, index=hours))
    if not parts:
        return pd.Series(dtype=float, name="capacity_loss_mw")
    hourly = pd.concat(parts).groupby(level=0).sum()
    hourly.name = "capacity_loss_mw"
    return hourly.sort_index()
