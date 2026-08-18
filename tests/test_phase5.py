import pandas as pd

from src.privacy.pii import detect_pii
from src.scenarios.what_if import apply_numeric_scenario, scenario_delta
from src.monitoring.data_drift import compare_schema, numeric_distribution_shift


def test_pii_detection():
    df = pd.DataFrame({
        "email": ["a@example.com", "b@example.com", "c@example.com"],
        "revenue": [10, 20, 30],
    })
    result = detect_pii(df)
    row = result[result["column"] == "email"].iloc[0]
    assert "email" in row["pii_types"]


def test_what_if():
    df = pd.DataFrame({"revenue": [100, 200]})
    scenario = apply_numeric_scenario(df, {"revenue": 10})
    result = scenario_delta(df, scenario, "revenue")
    assert result["scenario_total"] == 330
    assert result["percentage_delta"] == 10


def test_schema_drift():
    a = pd.DataFrame({"a": [1], "b": [2]})
    b = pd.DataFrame({"a": [1], "c": [3]})
    result = compare_schema(a, b)
    assert result["added_columns"] == ["c"]
    assert result["removed_columns"] == ["b"]


def test_distribution_shift():
    a = pd.DataFrame({"revenue": [10, 20, 30]})
    b = pd.DataFrame({"revenue": [20, 30, 40]})
    result = numeric_distribution_shift(a, b)
    assert not result.empty
