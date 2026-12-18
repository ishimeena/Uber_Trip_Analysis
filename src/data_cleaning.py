"""Data validation and cleaning."""

import pandas as pd


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean timestamps and coordinates while preserving actual trip records."""
    original_shape = df.shape
    work = df.copy()
    timestamp_col = "timestamp" if "timestamp" in work.columns else "Date/Time" if "Date/Time" in work.columns else None
    if timestamp_col is not None:
        work["timestamp"] = pd.to_datetime(work[timestamp_col], errors="coerce")
        if timestamp_col != "timestamp":
            work = work.drop(columns=[timestamp_col])

    before_duplicates = len(work)
    work = work.drop_duplicates()
    duplicates_removed = before_duplicates - len(work)

    if {"latitude", "longitude"}.issubset(work.columns):
        for column in ("latitude", "longitude"):
            work[column] = pd.to_numeric(work[column], errors="coerce")
        valid_coords = (
            work["latitude"].between(-90, 90)
            & work["longitude"].between(-180, 180)
            & work["latitude"].notna()
            & work["longitude"].notna()
        )
        work = work.loc[valid_coords]

    if "timestamp" in work.columns:
        work = work.loc[work["timestamp"].notna()]

    work = work.reset_index(drop=True)
    summary = {
        "original_shape": original_shape,
        "cleaned_shape": work.shape,
        "duplicates_removed": duplicates_removed,
        "missing_values": work.isna().sum().to_dict(),
    }
    return work, summary

