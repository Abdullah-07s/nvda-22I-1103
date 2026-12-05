import pandas as pd

def test_real_csv_has_required_columns():
    df = pd.read_csv("data/nvda.csv")
    assert list(df.columns) == ["date", "open", "high", "low", "close", "volume"]
    