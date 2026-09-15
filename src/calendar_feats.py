"""Calendar features, `build(df)` wrapper around calendar_features.build
(the actual implementation -- see that module for the holiday calendar,
Ramadan detection, and hour-of-day bucket definitions).
"""

from __future__ import annotations

import pandas as pd

from calendar_features.build import build_calendar_features


def build(df: pd.DataFrame) -> pd.DataFrame:
    return build_calendar_features(df.index.to_series())
