"""Supervised demand series and future prediction helpers."""

import pandas as pd


def build_supervised_series(series: pd.DataFrame) -> pd.DataFrame:
    """Create lag and rolling features using only historical observations."""
    out = series.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out = out.sort_values("timestamp").reset_index(drop=True)
    out["hour"] = out["timestamp"].dt.hour
    out["day_of_week"] = out["timestamp"].dt.day_of_week
    out["month"] = out["timestamp"].dt.month
    out["is_weekend"] = out["day_of_week"].isin([5, 6]).astype(int)
    out["lag_1"] = out["pickup_count"].shift(1)
    out["lag_24"] = out["pickup_count"].shift(24)
    out["rolling_24"] = out["pickup_count"].shift(1).rolling(24, min_periods=24).mean()
    return out.dropna().reset_index(drop=True)


def demand_category(value: float, training_counts: pd.Series) -> str:
    """Classify demand using tertiles calculated from training demand."""
    training_counts = training_counts.dropna()
    if training_counts.empty:
        raise ValueError("Training demand is empty")
    low = training_counts.quantile(1 / 3)
    high = training_counts.quantile(2 / 3)
    if value <= low:
        return "Low"
    if value <= high:
        return "Medium"
    return "High"


def prediction_row(timestamp: pd.Timestamp, history: pd.DataFrame) -> dict:
    """Build a future feature row from observed or recursively predicted history."""
    history = history.sort_values("timestamp")
    values = history.set_index("timestamp")["pickup_count"]
    lag_1 = float(values.iloc[-1])
    lag_24 = float(values.iloc[-24]) if len(values) >= 24 else float(values.iloc[-1])
    rolling_24 = float(values.tail(24).mean())
    return {
        "timestamp": timestamp,
        "hour": timestamp.hour,
        "day_of_week": timestamp.dayofweek,
        "month": timestamp.month,
        "is_weekend": int(timestamp.dayofweek in (5, 6)),
        "lag_1": lag_1,
        "lag_24": lag_24,
        "rolling_24": rolling_24,
    }

