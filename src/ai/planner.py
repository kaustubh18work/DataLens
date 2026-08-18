from __future__ import annotations

import re

import pandas as pd

from src.ai.models import AnalysisPlan


def _find_column(text: str, columns: list[str]) -> str | None:
    lowered = text.lower()
    exact = sorted(columns, key=len, reverse=True)
    for column in exact:
        if re.search(rf"(?<![a-z0-9_]){re.escape(column.lower())}(?![a-z0-9_])", lowered):
            return column
    return None


def _metric_dimension(df: pd.DataFrame, q: str) -> tuple[str | None, str | None]:
    numeric = list(df.select_dtypes(include="number").columns)
    categorical = list(df.select_dtypes(include=["object", "string", "category"]).columns)
    metric = _find_column(q, numeric)
    dimension = _find_column(q, categorical)
    if metric is None:
        hinted = [
            c for c in numeric
            if any(token in c.lower() for token in
                   ("revenue", "sales", "profit", "cost", "amount", "price", "income"))
        ]
        metric = hinted[0] if hinted else (numeric[0] if numeric else None)
    if dimension is None:
        dimension = categorical[0] if categorical else None
    return metric, dimension


def _forecast_horizon_months(question: str) -> tuple[int | None, str | None]:
    """Extract a natural-language future horizon and normalize it to months."""
    q = question.lower().strip()

    if re.search(r"\b(next|coming|following)\s+(quarter|3\s+months?)\b", q):
        return 3, "3 months"
    if re.search(r"\b(next|coming|following)\s+(half[- ]?year|6\s+months?)\b", q):
        return 6, "6 months"
    if re.search(r"\b(next|coming|following)\s+(year|12\s+months?)\b", q):
        return 12, "12 months"

    pattern = re.compile(
        r"(?:next|coming|following|future|for|over|within|in)?\s*"
        r"(\d+(?:\.\d+)?)\s*(months?|mos?|years?|yrs?|quarters?|weeks?)\b"
    )
    matches = list(pattern.finditer(q))
    if not matches:
        return None, None

    value = float(matches[-1].group(1))
    unit = matches[-1].group(2)
    if unit.startswith(("year", "yr")):
        months = round(value * 12)
    elif unit.startswith("quarter"):
        months = round(value * 3)
    elif unit.startswith("week"):
        months = max(1, round(value / 4.345))
    else:
        months = round(value)

    months = max(1, months)
    if months > 120:
        raise ValueError("DataLens supports future forecasts up to 10 years (120 months).")
    return months, f"{months} months"


def _date_columns(df: pd.DataFrame) -> list[str]:
    """Return explicit datetime columns plus strongly date-like object columns."""
    dates = list(df.select_dtypes(include=["datetime64[ns]", "datetime64[ns, UTC]"]).columns)
    for column in df.columns:
        if column in dates:
            continue
        name_hint = any(token in column.lower() for token in ("date", "time", "timestamp"))
        if not name_hint:
            continue
        parsed = pd.to_datetime(df[column], errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.8:
            dates.append(column)
    return dates


def plan_analysis(question: str, df: pd.DataFrame) -> AnalysisPlan:
    q = question.lower().strip()
    numeric = list(df.select_dtypes(include="number").columns)
    dates = _date_columns(df)

    # Forecasting must precede generic trend detection. The horizon is taken
    # from the user's natural-language request instead of a fixed 6/24-month cap.
    requested_horizon, requested_horizon_label = _forecast_horizon_months(q)
    forecast_language = any(word in q for word in [
        "forecast", "predict", "projection", "projected", "future", "outlook",
    ]) or requested_horizon is not None
    if forecast_language:
        metric = _find_column(q, numeric)
        if metric is None:
            hinted = [c for c in numeric if any(x in c.lower() for x in ("revenue", "sales", "profit", "cost"))]
            metric = hinted[0] if hinted else (numeric[0] if numeric else None)
        date = _find_column(q, dates) or (dates[0] if dates else None)
        periods, horizon_label = requested_horizon, requested_horizon_label
        if metric and date and periods:
            horizon_type = "long_term" if periods > 24 else "standard"
            return AnalysisPlan(
                intent="forecasting",
                tools=["run_forecast"],
                parameters={"date_column": date, "metric": metric, "periods": periods},
                rationale=(
                    f"Detected a future-looking request for {horizon_label}. "
                    f"The forecast horizon is controlled by the user's request and normalized to monthly periods. "
                    f"This is a {horizon_type.replace('_', ' ')} outlook."
                ),
            )
        if metric and date:
            return AnalysisPlan(
                intent="forecasting",
                tools=["run_forecast"],
                parameters={"date_column": date, "metric": metric, "periods": 6},
                rationale="Detected a forecast request without an explicit horizon; using a transparent 6-month default.",
            )

    if any(word in q for word in [
        "highest", "lowest", "top", "bottom", "best", "worst",
        "largest", "smallest", "most", "least",
    ]):
        metric, dimension = _metric_dimension(df, q)
        if metric and dimension:
            return AnalysisPlan(
                intent="ranking",
                tools=["run_group_ranking"],
                parameters={"dimension": dimension, "metric": metric},
                rationale="Detected a ranking question and selected a business dimension and metric.",
            )

    if any(word in q for word in ["schema", "columns", "dataset", "data structure", "file information"]):
        return AnalysisPlan(
            intent="dataset_overview",
            tools=["inspect_schema", "run_kpis"],
            rationale="The question asks about the dataset structure or overall metrics.",
        )

    if any(word in q for word in ["correlation", "related", "relationship", "associated"]):
        return AnalysisPlan(
            intent="correlation",
            tools=["run_correlation"],
            rationale="The question asks for relationships among numeric variables.",
        )

    if any(word in q for word in ["anomaly", "outlier", "unusual", "abnormal"]):
        metric = _find_column(q, numeric) or (numeric[0] if numeric else None)
        if metric:
            return AnalysisPlan(
                intent="anomaly_detection",
                tools=["run_anomaly_scan"],
                parameters={"column": metric},
                rationale="Detected anomaly language and selected the most relevant numeric measure.",
            )

    if any(word in q for word in ["why", "driver", "driving", "cause", "reason"]):
        metric, dimension = _metric_dimension(df, q)
        if metric and dimension:
            return AnalysisPlan(
                intent="root_cause",
                tools=["run_root_cause"],
                parameters={"dimension": dimension, "metric": metric},
                rationale="Detected a driver question and compared the selected business dimension.",
            )

    if any(word in q for word in ["trend", "over time", "growth", "decline", "increased", "decreased"]):
        metric = _find_column(q, numeric) or (numeric[0] if numeric else None)
        date = _find_column(q, dates) or (dates[0] if dates else None)
        if date and metric:
            return AnalysisPlan(
                intent="trend_analysis",
                tools=["run_trend"],
                parameters={"date_column": date, "metric": metric},
                rationale="Detected temporal language and selected a date and business metric.",
            )

    if any(word in q for word in ["summary", "describe", "statistics", "average", "median", "distribution"]):
        return AnalysisPlan(
            intent="descriptive_statistics",
            tools=["run_descriptive_statistics"],
            rationale="Detected a request for statistical description.",
        )

    return AnalysisPlan(
        intent="general_analysis",
        tools=["inspect_schema", "run_kpis"],
        rationale="No specialized intent was detected; a concise dataset and KPI overview is the safest response.",
    )
