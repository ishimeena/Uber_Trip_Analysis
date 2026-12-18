"""Plotly and Folium visualization helpers."""

import folium
import pandas as pd
import plotly.express as px
from folium.plugins import HeatMap


def hourly_chart(df: pd.DataFrame):
    return px.bar(df, x="hour", y="pickup_count", title="Uber Pickups by Hour",
                  labels={"hour": "Hour of Day", "pickup_count": "Pickups"})


def weekday_chart(df: pd.DataFrame):
    return px.bar(df, x="weekday", y="pickup_count", title="Uber Pickups by Weekday",
                  labels={"weekday": "Weekday", "pickup_count": "Pickups"})


def monthly_chart(df: pd.DataFrame):
    return px.line(df, x="month", y="pickup_count", title="Monthly Pickup Trend",
                   markers=True, labels={"month": "Month", "pickup_count": "Pickups"})


def heatmap_hour_weekday(df: pd.DataFrame):
    pivot = df.pivot_table(index="weekday", columns="hour", values="hour", aggfunc="size", fill_value=0)
    return px.imshow(pivot, aspect="auto", title="Pickups by Hour and Weekday",
                     labels={"x": "Hour", "y": "Weekday", "color": "Pickups"})


def pickup_map(df: pd.DataFrame, clusters=None):
    if df.empty or not {"latitude", "longitude"}.issubset(df.columns):
        return folium.Map(location=[40.7128, -74.0060], zoom_start=10)
    center = [df["latitude"].mean(), df["longitude"].mean()]
    fmap = folium.Map(location=center, zoom_start=11)
    HeatMap(df[["latitude", "longitude"]].dropna().head(5000).values.tolist(), radius=8).add_to(fmap)
    if clusters is not None and "cluster" in clusters:
        for _, row in clusters.iterrows():
            folium.CircleMarker(
                [row["latitude"], row["longitude"]],
                radius=5 + min(row["count"] / max(clusters["count"].max(), 1), 5),
                popup=f"Cluster {int(row['cluster'])}: {int(row['count'])} pickups",
                color="#2ecc71",
                fill=True,
            ).add_to(fmap)
    return fmap

