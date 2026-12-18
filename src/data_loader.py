"""Dataset loading and column detection utilities."""

from pathlib import Path
from typing import BinaryIO

import pandas as pd


def read_csv(source: str | Path | BinaryIO) -> pd.DataFrame:
    """Read a CSV from a path or file-like object."""
    return pd.read_csv(source)


def detect_columns(columns: list[str]) -> dict[str, str | None]:
    """Detect common timestamp, latitude, longitude, and base column names."""
    normalized = {str(c).strip().lower().replace(" ", "_"): c for c in columns}

    def find(options: tuple[str, ...]) -> str | None:
        for option in options:
            if option in normalized:
                return normalized[option]
        for name, original in normalized.items():
            if any(option in name for option in options):
                return original
        return None

    return {
        "timestamp": find(("date/time", "datetime", "timestamp", "pickup_datetime", "pickup_date", "date")),
        "latitude": find(("pickup_latitude", "latitude", "pickup_lat", "lat")),
        "longitude": find(("pickup_longitude", "longitude", "pickup_lon", "pickup_lng", "lon")),
        "base": find(("base", "location", "dispatch_base")),
    }


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize recognized source columns to canonical names."""
    detected = detect_columns(list(df.columns))
    rename = {}
    for canonical, source in detected.items():
        if source is not None and source != canonical:
            rename[source] = canonical
    return df.rename(columns=rename)

