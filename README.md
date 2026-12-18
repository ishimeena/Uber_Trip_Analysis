# Uber Trip Analysis and Demand Prediction

## Overview
An end-to-end Python and Streamlit project for analyzing Uber pickup records, exploring demand patterns, clustering locations, and forecasting hourly pickup demand.

## Data Source
The project uses Uber pickup records from the NYC TLC/Uber data repository. A commonly used source is **Uber Pickups in New York City** on Kaggle:

- Kaggle: https://www.kaggle.com/datasets/fivethirtyeight/uber-pickups-in-new-york-city
- New York TLC: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

Download a legitimate CSV yourself and comply with the source license. Save it as `data/uber_data.csv`, or upload it in the Streamlit sidebar. The application is a pickup-records analysis; if a source contains only pickups, fare, duration, and drop-off fields are not assumed.

## Setup (Windows)
```powershell
cd "C:\Users\<you>\<path>\Uber_Trip_Analysis"
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Place the dataset at `data/uber_data.csv`, then run:

```powershell
streamlit run app.py
```

## Training and Testing
The Streamlit Machine Learning page trains models chronologically and saves the selected model. Run automated tests with:

```powershell
python -m pytest -q
```

## Methodology
The hourly series includes every observed hour in the timestamp range, including zero-pickup hours. Features are calendar fields plus lag 1, lag 24, and 24-hour rolling demand features. Models use chronological 70%/15%/15% train/validation/test splits. A future estimate can recursively use predicted values for unavailable future observations. Linear Regression and Random Forest are compared using MAE, RMSE, and R²; model selection is based on validation MAE.

## Dashboard
The dashboard contains dataset exploration, EDA, maps, clustering, training/evaluation, future prediction, and dynamic insights.

## Limitations
Results depend on the uploaded records and coverage. K-Means on coordinates uses Euclidean distance on a planar scaling and is not a transport-distance or neighborhood analysis. Predictions are estimates and may fail for short or sparse series. No fare, duration, or drop-off conclusions are made unless those fields are present.

## Screenshots
Add screenshots of your running local application here after execution.

