import pandas as pd
from src.data_cleaning import clean_data


def test_clean_data_removes_duplicates_and_invalid_coordinates():
    df = pd.DataFrame({
        "timestamp": ["2024-01-01 10:00:00", "2024-01-01 10:00:00", "bad"],
        "latitude": [40.7, 40.7, 91],
        "longitude": [-73.9, -73.9, 20],
    })
    cleaned, summary = clean_data(df)
    assert len(cleaned) == 1
    assert summary["duplicates_removed"] == 1

