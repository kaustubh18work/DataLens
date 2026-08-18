import pandas as pd

from src.statistics.confidence import mean_confidence_interval
from src.statistics.hypothesis import one_sample_ttest
from src.statistics.ab_testing import two_proportion_ab_test
from src.analytics.advanced_anomalies import isolation_forest_anomalies
from src.analytics.trend_insights import trend_summary
from src.analytics.root_cause import rank_group_drivers


def test_confidence_interval():
    s = pd.Series([10, 11, 9, 10, 10, 12, 8, 10])
    result = mean_confidence_interval(s)
    assert result["lower"] < result["mean"] < result["upper"]


def test_one_sample_ttest():
    s = pd.Series([10, 11, 9, 10, 10, 12, 8, 10])
    result = one_sample_ttest(s, 10)
    assert "p_value" in result


def test_ab_test():
    result = two_proportion_ab_test(50, 1000, 60, 1000)
    assert result["treatment_conversion"] > result["control_conversion"]


def test_isolation_forest():
    df = pd.DataFrame({
        "x": list(range(20)) + [1000],
        "y": list(range(20)) + [1000],
    })
    result = isolation_forest_anomalies(df, ["x", "y"], contamination=0.05)
    assert result["isolation_anomaly"].sum() >= 1


def test_trend_summary():
    df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=12, freq="ME"),
        "revenue": list(range(100, 112)),
    })
    result = trend_summary(df, "date", "revenue")
    assert result["direction"] == "increasing"


def test_root_cause():
    df = pd.DataFrame({
        "region": ["A", "A", "B"],
        "revenue": [100, 100, 50],
    })
    result = rank_group_drivers(df, "region", "revenue")
    assert result.iloc[0]["region"] == "A"
