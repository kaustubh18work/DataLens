from __future__ import annotations

import re

import pandas as pd


ID_PATTERNS = ("id", "code", "key", "identifier", "number")
DATE_PATTERNS = ("date", "time", "timestamp", "year", "month")
MONEY_PATTERNS = ("revenue", "sales", "income", "profit", "price", "cost", "amount", "salary", "value")
PERCENT_PATTERNS = ("percent", "percentage", "rate", "ratio", "margin", "discount")
LOCATION_PATTERNS = ("country", "state", "city", "region", "address", "latitude", "longitude", "postal", "zip")
TEXT_PATTERNS = ("description", "comment", "review", "feedback", "text", "message", "notes")


def _name_matches(name: str, patterns: tuple[str, ...]) -> bool:
    tokens = re.split(r"[^a-z0-9]+", name)
    return any(p in tokens or name == p or name.endswith(f"_{p}") for p in patterns)


def _looks_like_date(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return False
    non_null = series.dropna()
    if len(non_null) < 5:
        return False
    parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= 0.90


def infer_semantic_type(series: pd.Series, column_name: str) -> str:
    name = column_name.lower().strip()
    non_null = series.dropna()
    numeric = pd.api.types.is_numeric_dtype(series)
    boolean = pd.api.types.is_bool_dtype(series)
    string_like = pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype)

    # Explicit semantic types are considered before generic dtype inference, but
    # business measures are only assigned to genuinely numeric fields. This
    # prevents fields such as sales_channel/sales_rep from being mislabeled as
    # numeric metrics merely because their names contain the word "sales".
    if boolean:
        return "boolean"

    if pd.api.types.is_datetime64_any_dtype(series) or _name_matches(name, DATE_PATTERNS) and _looks_like_date(series):
        return "datetime"

    if _name_matches(name, LOCATION_PATTERNS):
        return "geographic"

    tokens = re.split(r"[^a-z0-9]+", name)
    if any(t in {"id", "identifier", "key"} for t in tokens) or name.endswith("_code"):
        return "identifier"

    if numeric:
        if _name_matches(name, PERCENT_PATTERNS):
            return "percentage"
        if _name_matches(name, MONEY_PATTERNS):
            return "metric"
        unique = non_null.nunique()
        if unique <= 2:
            return "binary"
        return "numeric"

    if string_like:
        if _name_matches(name, TEXT_PATTERNS) or name.endswith("_name"):
            return "text"
        unique = non_null.nunique()
        ratio = unique / max(len(non_null), 1)
        if unique <= 2:
            return "binary"
        if ratio > 0.95 and unique > 20:
            return "high_cardinality_text"
        return "categorical"

    return "unknown"


def infer_semantic_types(df: pd.DataFrame) -> dict[str, str]:
    return {column: infer_semantic_type(df[column], str(column)) for column in df.columns}
