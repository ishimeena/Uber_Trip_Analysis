"""Chronological demand-series feature generation and model training."""

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from .demand_prediction import build_supervised_series


FEATURE_COLUMNS = ["hour", "day_of_week", "month", "is_weekend", "lag_1", "lag_24", "rolling_24"]


def train_series(series: pd.DataFrame):
    supervised = build_supervised_series(series)
    if len(supervised) < 30:
        raise ValueError("At least 30 complete hourly observations are required")
    n = len(supervised)
    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)
    splits = {
        "train": supervised.iloc[:train_end],
        "validation": supervised.iloc[train_end:validation_end],
        "test": supervised.iloc[validation_end:],
    }
    models = {}
    for name, model in (
        ("linear_regression", LinearRegression()),
        ("random_forest", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
    ):
        model.fit(splits["train"][FEATURE_COLUMNS], splits["train"]["pickup_count"])
        models[name] = model
    return models, splits, supervised

