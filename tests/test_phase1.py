import pandas as pd

from src.cleaning.cleaning_pipeline import clean_basic
from src.profiling.profiler import profile_dataframe
from src.quality.quality_score import calculate_quality_score


def test_profile_and_quality():
    df = pd.DataFrame({
        "Customer ID": [1, 2, 2],
        " Revenue ": [100.0, None, 100.0],
        "Region": [" Pune ", "Mumbai", "Mumbai"],
    })

    profile = profile_dataframe(df)
    assert profile["rows"] == 3
    assert profile["columns"] == 3
    assert profile["missing_cells"] == 1

    quality = calculate_quality_score(df)
    assert 0 <= quality["score"] <= 100


def test_conservative_cleaning():
    df = pd.DataFrame({"Customer Name": [" A ", " A "]})
    cleaned, changes = clean_basic(df)

    assert list(cleaned.columns) == ["customer_name"]
    assert len(cleaned) == 1
    assert changes["duplicates_removed"] == 1
