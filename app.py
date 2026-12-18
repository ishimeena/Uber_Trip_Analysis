"""Streamlit dashboard for Uber trip analysis and demand prediction."""

from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from src.clustering import choose_cluster_count, cluster_pickups
from src.data_cleaning import clean_data
from src.data_loader import normalize_columns
from src.demand_prediction import build_supervised_series, demand_category, prediction_row
from src.exploratory_analysis import hourly_demand, insights, monthly_demand, weekday_demand
from src.feature_engineering import add_time_features, hourly_series
from src.model_evaluation import regression_metrics
from src.model_training import FEATURE_COLUMNS, train_series
from src.visualizations import hourly_chart, monthly_chart, pickup_map, weekday_chart


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="Uber Trip Analysis", layout="wide", page_icon="🚕")
st.markdown("""
<style>
.stApp { background:#101214; color:#f5f7f8; }
[data-testid="stSidebar"] { background:#17191c; }
.metric-card { background:#1d2024; border:1px solid #30343a; border-radius:14px; padding:18px; }
h1,h2,h3 { color:#f5f7f8 !important; }
</style>
""", unsafe_allow_html=True)

st.title("UBER TRIP ANALYSIS & DEMAND PREDICTION")


@st.cache_data
def load_default(path: str):
    if not Path(path).exists():
        return None
    return pd.read_csv(path)


def metrics(values):
    cols = st.columns(4)
    for col, (label, value) in zip(cols, values):
        col.markdown(f'<div class="metric-card"><small>{label}</small><h3>{value}</h3></div>', unsafe_allow_html=True)


with st.sidebar:
    st.header("Navigation")
    page = st.radio("Go to", [
        "Home Dashboard", "Dataset Explorer", "Exploratory Analysis",
        "Geographical Analysis", "Machine Learning", "Demand Prediction", "Project Insights",
    ])
    st.caption("Upload pickup data or place `data/uber_data.csv` in the project.")

uploaded = st.sidebar.file_uploader("Upload Uber CSV", type=["csv"])
default_path = ROOT / "data" / "uber_data.csv"

try:
    raw = pd.read_csv(uploaded) if uploaded is not None else load_default(str(default_path))
except Exception as exc:
    st.error(f"Could not read CSV: {exc}")
    raw = None

if raw is None:
    st.info("No dataset loaded. Upload a CSV or download a public Uber pickup dataset and save it as `data/uber_data.csv`.")
    st.stop()

try:
    raw = normalize_columns(raw)
except Exception as exc:
    st.error(f"Could not recognize columns: {exc}")
    st.stop()

if "timestamp" not in raw.columns:
    st.error("A timestamp/date/time column was not detected. Supported names include Date/Time, datetime, timestamp, pickup_datetime, and pickup_date.")
    st.stop()

cleaned, clean_summary = clean_data(raw)
if cleaned.empty:
    st.error("The uploaded dataset is empty after cleaning.")
    st.stop()
try:
    featured = add_time_features(cleaned)
except Exception as exc:
    st.error(f"Could not process timestamps: {exc}")
    st.stop()

hourly = hourly_demand(featured)
weekday = weekday_demand(featured)
monthly = monthly_demand(featured)
summary = insights(featured)

if page == "Home Dashboard":
    peak_hour = summary["peak_hour"]
    average_daily = len(featured) / max(featured["timestamp"].dt.normalize().nunique(), 1)
    metrics([
        ("Total Uber pickups", f"{len(featured):,}"),
        ("Average daily pickups", f"{average_daily:,.1f}"),
        ("Peak pickup hour", "N/A" if peak_hour is None else f"{peak_hour}:00"),
        ("Busiest weekday", summary["busiest_day"] or "N/A"),
    ])
    st.plotly_chart(hourly_chart(hourly), use_container_width=True)
    st.write("Overview: this dashboard analyzes actual pickup records and clearly separates available observations from unsupported trip attributes.")

elif page == "Dataset Explorer":
    st.subheader("Dataset Preview")
    st.dataframe(raw.head(100), use_container_width=True)
    c1, c2 = st.columns(2)
    c1.write(f"Original shape: {clean_summary['original_shape']}")
    c1.write(f"Cleaned shape: {clean_summary['cleaned_shape']}")
    c1.write(f"Duplicate records removed: {clean_summary['duplicates_removed']}")
    c2.write("Missing values:")
    c2.json(clean_summary["missing_values"])
    st.write(cleaned.dtypes)
    st.write(cleaned.describe(include="all").transpose())
    st.download_button("Download cleaned data", cleaned.to_csv(index=False), "cleaned_uber_data.csv")

elif page == "Exploratory Analysis":
    st.subheader("Exploratory Analysis")
    st.plotly_chart(hourly_chart(hourly), use_container_width=True)
    st.plotly_chart(weekday_chart(weekday), use_container_width=True)
    st.plotly_chart(monthly_chart(monthly), use_container_width=True)
    st.plotly_chart(px.pie(featured, names="is_weekend", title="Weekday vs Weekend Pickups",
                           labels={"is_weekend": "Weekend"}), use_container_width=True)

elif page == "Geographical Analysis":
    st.subheader("Geographical Analysis")
    if {"latitude", "longitude"}.issubset(featured.columns):
        fmap = pickup_map(featured)
        components.html(fmap.get_root().render(), height=560)
        try:
            k, scores = choose_cluster_count(featured)
            cluster_points, centers = cluster_pickups(featured, k)
            st.caption(f"Silhouette-selected k={k}. K-Means uses Euclidean distance on scaled coordinates; "
                       "clusters are density groups, not verified neighborhoods.")
            cluster_map = pickup_map(featured, centers)
            components.html(cluster_map.get_root().render(), height=560)
        except ValueError as exc:
            st.warning(str(exc))
    else:
        st.warning("Latitude and longitude columns are required for geographical analysis.")

elif page == "Machine Learning":
    st.subheader("Chronological Demand Models")
    series = hourly_series(cleaned)
    try:
        models, splits, supervised = train_series(series)
    except ValueError as exc:
        st.warning(str(exc))
        st.stop()
    rows = []
    predictions = {}
    for name, model in models.items():
        pred = model.predict(splits["validation"][FEATURE_COLUMNS])
        predictions[name] = pred
        metrics = regression_metrics(splits["validation"]["pickup_count"], pred)
        rows.append({"Model": name, **metrics})
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    best = max(models, key=lambda n: (
        -next(r["MAE"] for r in rows if r["Model"] == n)
    ))
    test_pred = models[best].predict(splits["test"][FEATURE_COLUMNS])
    st.write("Selected model:", best)
    st.write("Final test metrics:", regression_metrics(splits["test"]["pickup_count"], test_pred))
    comparison = pd.DataFrame({
        "timestamp": splits["test"]["timestamp"].reset_index(drop=True),
        "Actual": splits["test"]["pickup_count"].reset_index(drop=True),
        "Predicted": test_pred,
    })
    st.plotly_chart(px.line(comparison, x="timestamp", y=["Actual", "Predicted"],
                            title="Actual versus Predicted Demand"), use_container_width=True)
    joblib.dump(models[best], MODELS_DIR / "demand_model.joblib")
    joblib.dump({"model": best, "features": FEATURE_COLUMNS}, MODELS_DIR / "model_metadata.joblib")
    st.success("Best validation model saved.")

elif page == "Demand Prediction":
    st.subheader("Future Hourly Demand")
    st.caption("Predictions are estimates, not guaranteed future demand.")
    future_date = st.date_input("Future date")
    future_hour = st.slider("Future hour", 0, 23, 12)
    if st.button("Predict demand"):
        series = hourly_series(cleaned)
        try:
            models, splits, supervised = train_series(series)
            model_name = "random_forest"
            model = models[model_name]
            timestamp = pd.Timestamp(future_date) + pd.Timedelta(hours=future_hour)
            row = prediction_row(timestamp, series)
            X = pd.DataFrame([row])[FEATURE_COLUMNS]
            prediction = max(0, float(model.predict(X)[0]))
            category = demand_category(prediction, splits["train"]["pickup_count"])
            st.metric("Estimated pickups", f"{prediction:.1f}")
            st.metric("Demand category", category)
        except (ValueError, KeyError) as exc:
            st.warning(str(exc))

elif page == "Project Insights":
    st.subheader("Dataset-derived Insights")
    st.write(f"Peak pickup hour: {summary['peak_hour']}:00" if summary["peak_hour"] is not None else "Peak hour unavailable")
    st.write(f"Busiest weekday: {summary['busiest_day']}")
    st.write(f"Highest-demand month: {summary['busiest_month']}")
    st.write(f"Weekday pickups: {summary['weekday_pickups']:,}")
    st.write(f"Weekend pickups: {summary['weekend_pickups']:,}")

