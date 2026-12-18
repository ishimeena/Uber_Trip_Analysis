"""Model evaluation utilities."""

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "R2": float(r2_score(y_true, y_pred)),
    }


def naive_baseline(series, lag: int = 1):
    """Naive historical baseline using a lagged observed value."""
    import pandas as pd
    values = pd.Series(series).astype(float)
    actual = values.iloc[lag:]
    predicted = values.shift(lag).iloc[lag:]
    return actual, predicted

