import pandas as pd
from src.cleaning.cleaning_pipeline import clean_basic

def test_cleaning_coerces_obvious_dates_and_numbers():
    df = pd.DataFrame({
        "order_date": ["2026-01-01", "2026-01-02", "2026-01-03"],
        "revenue": ["1,000", "2,000", "3,000"],
        "customer_id": ["001", "002", "003"],
    })
    cleaned, _ = clean_basic(df)
    assert pd.api.types.is_datetime64_any_dtype(cleaned["order_date"])
    assert pd.api.types.is_numeric_dtype(cleaned["revenue"])
    assert pd.api.types.is_string_dtype(cleaned["customer_id"])
    assert cleaned["customer_id"].tolist() == ["001", "002", "003"]
