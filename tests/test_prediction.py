import pandas as pd
from src.demand_prediction import demand_category


def test_demand_category_uses_training_quantiles():
    training = pd.Series([1, 2, 3, 4, 5, 6])
    assert demand_category(1, training) == "Low"
    assert demand_category(4, training) == "Medium"
    assert demand_category(6, training) == "High"
