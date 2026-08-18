from __future__ import annotations

import pandas as pd

from src.analytics.advanced_anomalies import isolation_forest_anomalies
from src.analytics.anomalies import iqr_anomalies
from src.analytics.correlation import correlation_matrix
from src.analytics.kpis import calculate_kpis
from src.analytics.root_cause import rank_group_drivers
from src.analytics.trend_insights import trend_summary
from src.ml.forecasting import exponential_smoothing_forecast
from src.statistics.descriptive import descriptive_statistics


def inspect_schema(df: pd.DataFrame) -> dict:
    return {
        "rows": len(df),
        "columns": list(df.columns),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "missing": {c: int(df[c].isna().sum()) for c in df.columns},
    }


def run_kpis(df: pd.DataFrame) -> dict:
    return {"kpis": calculate_kpis(df).to_dict(orient="records")}


def run_descriptive_statistics(df: pd.DataFrame) -> dict:
    return {"statistics": descriptive_statistics(df).to_dict(orient="records")}


def run_correlation(df: pd.DataFrame) -> dict:
    corr = correlation_matrix(df)
    return {"correlation": corr.round(4).to_dict()}


def run_anomaly_scan(df: pd.DataFrame, column: str) -> dict:
    result = iqr_anomalies(df, column)
    flagged = result[result["anomaly"]]
    return {
        "column": column,
        "anomaly_count": len(flagged),
        "anomaly_percentage": float(len(flagged) / max(len(df), 1) * 100),
    }


def run_multivariate_anomaly_scan(df: pd.DataFrame, columns: list[str]) -> dict:
    result = isolation_forest_anomalies(df, columns)
    flagged = result[result["isolation_anomaly"]]
    return {
        "columns": columns,
        "anomaly_count": len(flagged),
        "anomaly_percentage": float(len(flagged) / max(len(df), 1) * 100),
    }


def run_trend(df: pd.DataFrame, date_column: str, metric: str) -> dict:
    result = trend_summary(df, date_column, metric)
    return {
        "date_column": date_column,
        "metric": metric,
        "direction": result["direction"],
        "slope_per_period": result["slope_per_period"],
        "first_period_value": result["first_period_value"],
        "last_period_value": result["last_period_value"],
        "overall_change_pct": result["overall_change_pct"],
        "frequency": result.get("frequency"),
        "series": result.get("series", pd.DataFrame()).to_dict(orient="records"),
    }


def run_root_cause(df: pd.DataFrame, dimension: str, metric: str) -> dict:
    result = rank_group_drivers(df, dimension, metric)
    return {"drivers": result.to_dict(orient="records")}


def run_sql(df: pd.DataFrame, sql: str) -> dict:
    import duckdb

    normalized = sql.strip().lower()
    if not normalized.startswith(("select", "with")):
        raise ValueError("Only read-only SELECT/WITH queries are allowed.")

    connection = duckdb.connect(":memory:")
    try:
        connection.register("dataset", df)
        result = connection.execute(sql).df()
        return {"rows": result.to_dict(orient="records")}
    finally:
        connection.close()


def run_group_ranking(df: pd.DataFrame, dimension: str, metric: str, top_n: int = 10) -> dict:
    result = rank_group_drivers(df, dimension, metric, top_n=top_n)
    return {
        "dimension": dimension,
        "metric": metric,
        "drivers": result.to_dict(orient="records"),
    }


def run_forecast(df: pd.DataFrame, date_column: str, metric: str, periods: int = 6) -> dict:
    result = exponential_smoothing_forecast(df, date_column, metric, periods=periods)
    return {
        "date_column": date_column,
        "metric": metric,
        "periods": periods,
        "horizon_months": result["horizon_months"],
        "horizon_years": result["horizon_years"],
        "horizon_label": result["horizon_label"],
        "model": result["model"],
        "frequency": result["frequency"],
        "historical_periods": result["historical_periods"],
        "seasonality_used": result["seasonality_used"],
        "seasonal_periods": result["seasonal_periods"],
        "projected_change_pct": result["projected_change_pct"],
        "confidence_level": result["confidence_level"],
        "uncertainty_note": result["uncertainty_note"],
        "historical": result["historical"].to_dict(orient="records"),
        "forecast": result["forecast"].to_dict(orient="records"),
        "annual_summary": result["annual_summary"],
    }
