from __future__ import annotations

import pandas as pd


def detect_datetime_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]


def _parse_datetime(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce")
    # `mixed` makes the parser explicit and avoids pandas' ambiguous per-row inference warning.
    return pd.to_datetime(series, errors="coerce", format="mixed")


def try_parse_datetime_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for c in result.columns:
        if result[c].dtype == "object" or pd.api.types.is_string_dtype(result[c]):
            parsed = _parse_datetime(result[c])
            if parsed.notna().mean() >= 0.8:
                result[c] = parsed
    return result


def time_series_summary(df: pd.DataFrame, date_column: str, metric: str, freq: str = "ME") -> pd.DataFrame:
    work = df[[date_column, metric]].copy()
    work[date_column] = _parse_datetime(work[date_column])
    work[metric] = pd.to_numeric(work[metric], errors="coerce")
    work = work.dropna()
    if work.empty:
        return pd.DataFrame()
    if freq == "M":
        freq = "ME"
    return (
        work.set_index(date_column)[metric]
        .resample(freq)
        .agg(["sum", "mean", "count"])
        .reset_index()
    )
