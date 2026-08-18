from __future__ import annotations

import re
import pandas as pd


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    normalized = [
        re.sub(r"_+", "_", re.sub(r"[^0-9a-zA-Z]+", "_", str(c).strip().lower())).strip("_")
        or "column"
        for c in result.columns
    ]

    seen: dict[str, int] = {}
    unique = []
    for name in normalized:
        count = seen.get(name, 0)
        candidate = name if count == 0 else f"{name}_{count + 1}"
        while candidate in seen:
            count += 1
            candidate = f"{name}_{count + 1}"
        seen[name] = count + 1
        seen[candidate] = 0
        unique.append(candidate)

    result.columns = unique
    return result


def trim_text_values(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for column in result.select_dtypes(include=["object", "string"]).columns:
        result[column] = result[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
    return result


def _coerce_numeric_candidate(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.replace(",", "", regex=False).str.replace("%", "", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")


def coerce_obvious_types(df: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """Safely coerce high-confidence numeric/date text columns.

    Identifier-like columns are excluded. Ambiguous columns remain unchanged.
    """
    result = df.copy()
    for column in result.select_dtypes(include=["object", "string"]).columns:
        name = str(column).lower()
        if any(token in name for token in ("id", "code", "key", "zip", "postal", "phone", "mobile")):
            continue

        numeric = _coerce_numeric_candidate(result[column])
        non_null = result[column].notna().sum()
        if non_null and numeric.notna().sum() / non_null >= threshold:
            result[column] = numeric
            continue

        parsed = pd.to_datetime(result[column], errors="coerce", format="mixed")
        if non_null and parsed.notna().sum() / non_null >= threshold:
            result[column] = parsed

    return result


def remove_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    before = len(df)
    result = df.drop_duplicates().copy()
    return result, before - len(result)


def clean_basic(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    result = normalize_column_names(df)
    result = trim_text_values(result)
    result = coerce_obvious_types(result)
    result, duplicates_removed = remove_exact_duplicates(result)

    return result, {
        "column_names_normalized": True,
        "text_values_trimmed": True,
        "obvious_types_coerced": True,
        "duplicates_removed": duplicates_removed,
    }
