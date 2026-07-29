"""Validated adapter for official B3 or ANBIMA index downloads."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_official_index_csv(
    path: str | Path,
    *,
    date_column: str,
    value_column: str,
    day_first: bool = True,
    decimal: str = ",",
    separator: str = ";",
    thousands: str | None = ".",
) -> pd.Series:
    """Load a positive index-level series without silently filling observations."""

    frame = pd.read_csv(
        path,
        sep=separator,
        decimal=decimal,
        thousands=thousands,
    )
    missing = {date_column, value_column} - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
    dates = pd.to_datetime(frame[date_column], dayfirst=day_first, errors="coerce")
    values = pd.to_numeric(frame[value_column], errors="coerce")
    if dates.isna().any() or values.isna().any():
        raise ValueError("date and value columns must not contain invalid observations")
    if (values <= 0).any():
        raise ValueError("index levels must be strictly positive")
    series = pd.Series(values.to_numpy(dtype=float), index=dates, name=value_column)
    if series.index.duplicated().any():
        raise ValueError("index dates must be unique")
    return series.sort_index()
