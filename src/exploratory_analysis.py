"""Dynamic summary statistics for EDA."""

import pandas as pd


def hourly_demand(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("hour").size().rename("pickup_count").reset_index()


def weekday_demand(df: pd.DataFrame) -> pd.DataFrame:
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    result = df.groupby("weekday").size().reindex(order, fill_value=0).rename("pickup_count").reset_index()
    return result


def monthly_demand(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("month").size().rename("pickup_count").reset_index()


def insights(df: pd.DataFrame) -> dict:
    hourly = hourly_demand(df)
    weekdays = weekday_demand(df)
    monthly = monthly_demand(df)
    peak_hour = int(hourly.loc[hourly["pickup_count"].idxmax(), "hour"]) if not hourly.empty else None
    busiest_day = weekdays.loc[weekdays["pickup_count"].idxmax(), "weekday"] if not weekdays.empty else None
    busiest_month = int(monthly.loc[monthly["pickup_count"].idxmax(), "month"]) if not monthly.empty else None
    weekend = df["is_weekend"].eq(1).sum() if "is_weekend" in df else 0
    weekday = len(df) - weekend
    return {
        "peak_hour": peak_hour,
        "busiest_day": busiest_day,
        "busiest_month": busiest_month,
        "weekday_pickups": int(weekday),
        "weekend_pickups": int(weekend),
    }
