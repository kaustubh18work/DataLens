from __future__ import annotations

from typing import Any

import pandas as pd

from src.profiling.semantic_types import infer_semantic_types


def _result(
    column: str,
    rule_id: str,
    passed: bool,
    invalid_count: int,
    total_count: int,
    message: str,
) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "column": column,
        "passed": passed,
        "invalid_count": int(invalid_count),
        "total_count": int(total_count),
        "message": message,
    }


def validate_numeric_columns(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Validate columns classified as numeric or metric."""
    semantic = infer_semantic_types(df)
    results: list[dict[str, Any]] = []

    for column, semantic_type in semantic.items():
        if semantic_type not in {"numeric", "metric"}:
            continue

        non_null = df[column].dropna()

        if non_null.empty:
            results.append(
                _result(
                    column,
                    "validity.numeric_values",
                    False,
                    0,
                    0,
                    "No non-null values are available for numeric validation.",
                )
            )
            continue

        converted = pd.to_numeric(non_null, errors="coerce")
        invalid_count = int(converted.isna().sum())

        results.append(
            _result(
                column,
                "validity.numeric_values",
                invalid_count == 0,
                invalid_count,
                len(non_null),
                (
                    "All non-null values are numerically valid."
                    if invalid_count == 0
                    else f"{invalid_count:,} values could not be interpreted as numeric."
                ),
            )
        )

    return results


def validate_datetime_columns(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Validate columns classified as datetime."""
    semantic = infer_semantic_types(df)
    results: list[dict[str, Any]] = []

    for column, semantic_type in semantic.items():
        if semantic_type != "datetime":
            continue

        series = df[column]
        non_null = series.dropna()

        if non_null.empty:
            results.append(
                _result(
                    column,
                    "validity.datetime_values",
                    False,
                    0,
                    0,
                    "No non-null values are available for datetime validation.",
                )
            )
            continue

        if pd.api.types.is_datetime64_any_dtype(series):
            invalid_count = 0
        else:
            parsed = pd.to_datetime(
                non_null,
                errors="coerce",
                format="mixed",
            )
            invalid_count = int(parsed.isna().sum())

        results.append(
            _result(
                column,
                "validity.datetime_values",
                invalid_count == 0,
                invalid_count,
                len(non_null),
                (
                    "All non-null values are valid datetime values."
                    if invalid_count == 0
                    else f"{invalid_count:,} values could not be parsed as datetime values."
                ),
            )
        )

    return results


def validate_percentage_columns(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Validate percentage-like fields against a stable semantic range.

    Fractional percentage fields use 0..1 representation.

    Explicit percentage/percent column names use 0..100 representation.
    The allowed range is not inferred from the observed maximum because
    doing so would allow an invalid value to redefine the validation range.
    """
    semantic = infer_semantic_types(df)
    results: list[dict[str, Any]] = []

    for column, semantic_type in semantic.items():
        if semantic_type != "percentage":
            continue

        series = pd.to_numeric(df[column], errors="coerce")
        non_null = series.dropna()

        if non_null.empty:
            results.append(
                _result(
                    column,
                    "validity.percentage_values",
                    False,
                    0,
                    0,
                    "No non-null values are available for percentage validation.",
                )
            )
            continue

        name = str(column).lower()

        # Fields explicitly named percent/percentage are interpreted as
        # percentage points (0..100). Other percentage semantic fields,
        # such as discount/rate/ratio/margin, use fractional 0..1 values.
        percentage_point = (
            "percent" in name or "percentage" in name
        )

        upper_bound = 100.0 if percentage_point else 1.0

        invalid = (non_null < 0) | (non_null > upper_bound)
        invalid_count = int(invalid.sum())

        results.append(
            _result(
                column,
                "validity.percentage_values",
                invalid_count == 0,
                invalid_count,
                len(non_null),
                (
                    f"All values fall within the expected 0..{upper_bound:g} "
                    "percentage range."
                    if invalid_count == 0
                    else (
                        f"{invalid_count:,} values fall outside the expected "
                        f"0..{upper_bound:g} percentage range."
                    )
                ),
            )
        )

    return results


def run_validity_checks(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Run all semantic-type-aware validity checks."""
    return (
        validate_numeric_columns(df)
        + validate_datetime_columns(df)
        + validate_percentage_columns(df)
    )
