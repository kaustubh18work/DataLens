from __future__ import annotations
import pandas as pd

def recommend_charts(df: pd.DataFrame) -> list[dict]:
    recommendations = []
    numeric = list(df.select_dtypes(include="number").columns)
    categorical = list(df.select_dtypes(include=["object", "string", "category"]).columns)
    dates = list(df.select_dtypes(include=["datetime64[ns]", "datetime64[ns, UTC]"]).columns)

    if dates and numeric:
        recommendations.append({
            "chart": "line",
            "x": dates[0],
            "y": numeric[0],
            "reason": "Time dimension with numeric metric",
            "score": 0.96,
        })
    if categorical and numeric:
        recommendations.append({
            "chart": "bar",
            "x": categorical[0],
            "y": numeric[0],
            "reason": "Category-to-metric comparison",
            "score": 0.93,
        })
    if len(numeric) >= 2:
        recommendations.append({
            "chart": "scatter",
            "x": numeric[0],
            "y": numeric[1],
            "reason": "Relationship between two numeric variables",
            "score": 0.89,
        })
        recommendations.append({
            "chart": "heatmap",
            "x": None,
            "y": None,
            "reason": "Correlation structure across numeric variables",
            "score": 0.87,
        })
    if numeric:
        recommendations.append({
            "chart": "histogram",
            "x": numeric[0],
            "y": None,
            "reason": "Distribution of numeric values",
            "score": 0.84,
        })
    return recommendations
