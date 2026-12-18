import pandas as pd
from src.feature_engineering import add_time_features, hourly_series


def test_time_features_and_zero_hours():
    df = pd.DataFrame({"timestamp": pd.to_datetime(["2024-01-01 10:00", "2024-01-01 12:00"])})
    featured = add_time_features(df)
    assert {"hour", "day_of_week", "month", "is_weekend", "time_of_day"} <= set(featured.columns)
    series = hourly_series(df)
    assert len(series) == 3
    assert series.loc[series["timestamp"] == pd.Timestamp("2024-01-01 11:00"), "pickup_count"].iloc[0] == 0
