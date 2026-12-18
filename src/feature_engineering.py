"""Reusable timestamp and demand feature engineering."""

import pandas as pd


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar features derived from a canonical timestamp column."""
    if "timestamp" not in df.columns:
        raise ValueError("Dataset must contain a timestamp column")
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out = out.dropna(subset=["timestamp"])
    out["hour"] = out["timestamp"].dt.hour
    out["day"] = out["timestamp"].dt.day
    out["day_of_week"] = out["timestamp"].dt.day_of_week
    out["weekday"] = out["timestamp"].dt.day_name()
    out["month"] = out["timestamp"].dt.month
    out["year"] = out["timestamp"].dt.year
    out["is_weekend"] = out["day_of_week"].isin([5, 6]).astype(int)
    out["time_of_day"] = pd.cut(
        out["hour"],
        bins=[-1, 5, 11, 17, 21, 24],
        labels=["Night", "Morning", "Afternoon", "Evening", "Night"],
        ordered=False,
    ).astype(str)
    # Pandas bins overlap at boundaries; enforce a clear inclusive period mapping.
    out["time_of_day"] = out["hour"].map(
        lambda h: "Night" if h < 6 or h >= 22 else "Morning" if h < 12 else "Afternoon" if h < 18 else "Evening"
    )
    return out


def hourly_series(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate pickups hourly and include observed zero-demand hours."""
    if "timestamp" not in df.columns:
        raise ValueError("Dataset must contain a timestamp column")
    timestamps = pd.to_datetime(df["timestamp"], errors="coerce").dropna()
    if timestamps.empty:
        return pd.DataFrame(columns=["timestamp", "pickup_count"])
    start, end = timestamps.min().floor("h"), timestamps.max().floor("h")
    counts = timestamps.dt.floor("h").value_counts().sort_index()
    full_index = pd.date_range(start, end, freq="h")
    series = counts.reindex(full_index, fill_value=0).rename("pickup_count").rename_axis("timestamp").reset_index()
    series["timestamp"] = pd.to_datetime(series["timestamp"])
    return series

