import pandas as pd

from src.analytics.kpis import calculate_kpis
from src.analytics.correlation import correlation_matrix
from src.analytics.anomalies import iqr_anomalies
from src.statistics.descriptive import descriptive_statistics
from src.visualization.chart_selector import recommend_charts

def sample_df():
    return pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=6, freq="D"),
        "region": ["Pune", "Pune", "Mumbai", "Mumbai", "Delhi", "Delhi"],
        "revenue": [100, 110, 105, 120, 115, 1000],
        "orders": [10, 11, 10, 12, 11, 100],
    })

def test_kpis():
    result = calculate_kpis(sample_df())
    assert "revenue" in result["metric"].tolist()

def test_correlation():
    result = correlation_matrix(sample_df())
    assert "revenue" in result.columns

def test_anomaly_detection():
    result = iqr_anomalies(sample_df(), "revenue")
    assert result["anomaly"].sum() >= 1

def test_descriptive_statistics():
    result = descriptive_statistics(sample_df())
    assert {"mean", "median", "skewness"}.issubset(result.columns)

def test_chart_recommendations():
    result = recommend_charts(sample_df())
    assert len(result) >= 2
