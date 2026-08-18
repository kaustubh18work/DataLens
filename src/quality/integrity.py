from __future__ import annotations

from typing import Any

import pandas as pd

from src.profiling.semantic_types import infer_semantic_types


def _result(
    column: str,
    rule_id: str,
    passed: bool,
    violation_count: int,
    checked_rows: int,
    message: str,
    severity: str = "warning",
    status: str | None = None,
    **metadata: Any,
) -> dict[str, Any]:
    integrity_rate = (
        100.0 * (1 - violation_count / checked_rows)
        if checked_rows
        else 100.0
    )

    return {
        "column": column,
        "rule_id": rule_id,
        "passed": passed,
        "violation_count": violation_count,
        "checked_rows": checked_rows,
        "integrity_rate": round(max(0.0, integrity_rate), 2),
        "severity": severity,
        "status": status or ("PASS" if passed else "REVIEW"),
        "message": message,
        **metadata,
    }


def _identifier_columns(df: pd.DataFrame) -> list[str]:
    semantic_types = infer_semantic_types(df)
    return [
        column
        for column, semantic_type in semantic_types.items()
        if semantic_type == "identifier"
    ]


def _looks_like_primary_identifier(column: str) -> bool:
    """
    Conservative heuristic for identifiers where uniqueness is normally
    expected.

    Generic identifiers such as customer_id are intentionally excluded
    because they commonly represent reusable business/entity keys.
    """
    name = str(column).lower()

    primary_tokens = (
        "order_id",
        "transaction_id",
        "transaction_key",
        "record_id",
        "row_id",
        "invoice_id",
        "invoice_number",
        "receipt_id",
        "purchase_id",
        "shipment_id",
        "ticket_id",
        "employee_id",
        "product_id",
    )

    return name in primary_tokens or name.endswith(("_record_id", "_transaction_id"))


def validate_identifier_completeness(
    df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Check identifier fields for missing values."""
    results: list[dict[str, Any]] = []

    for column in _identifier_columns(df):
        missing = int(df[column].isna().sum())
        checked = len(df)

        results.append(
            _result(
                column,
                "integrity.identifier_completeness",
                missing == 0,
                missing,
                checked,
                (
                    f"Identifier column '{column}' contains no missing values."
                    if missing == 0
                    else (
                        f"Identifier column '{column}' contains "
                        f"{missing:,} missing values."
                    )
                ),
            )
        )

    return results


def validate_primary_identifier_uniqueness(
    df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """
    Check uniqueness only for identifiers that are conservatively classified
    as record/entity-level keys.

    Reusable identifiers such as customer_id are not treated as failures.
    """
    results: list[dict[str, Any]] = []

    for column in _identifier_columns(df):
        values = df[column].dropna()

        if not _looks_like_primary_identifier(column):
            duplicate_values = int(values.duplicated().sum())

            results.append(
                _result(
                    column,
                    "integrity.identifier_reuse",
                    True,
                    0,
                    len(values),
                    (
                        f"Identifier column '{column}' is treated as a reusable "
                        "business/entity key; repeated values are allowed."
                    ),
                    severity="info",
                    status="INFO",
                    duplicate_values=duplicate_values,
                    unique_values=int(values.nunique()),
                )
            )
            continue

        duplicate_values = int(values.duplicated().sum())

        results.append(
            _result(
                column,
                "integrity.primary_identifier_uniqueness",
                duplicate_values == 0,
                duplicate_values,
                len(values),
                (
                    f"Primary identifier '{column}' contains unique non-null values."
                    if duplicate_values == 0
                    else (
                        f"{duplicate_values:,} duplicate values were detected "
                        f"in primary identifier '{column}'."
                    )
                ),
                unique_values=int(values.nunique()),
            )
        )

    return results


def validate_identifier_structure(
    df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Check identifier columns for inconsistent value structure."""
    results: list[dict[str, Any]] = []

    for column in _identifier_columns(df):
        values = df[column].dropna().astype(str).str.strip()

        if values.empty:
            continue

        lengths = values.str.len()
        mode_length = int(lengths.mode().iloc[0])
        inconsistent = int((lengths != mode_length).sum())

        results.append(
            _result(
                column,
                "integrity.identifier_structure",
                inconsistent == 0,
                inconsistent,
                len(values),
                (
                    f"Identifier column '{column}' has a consistent "
                    f"{mode_length}-character structure."
                    if inconsistent == 0
                    else (
                        f"{inconsistent:,} identifier values in '{column}' "
                        f"have a different length from the dominant "
                        f"{mode_length}-character structure."
                    )
                ),
                expected_length=mode_length,
            )
        )

    return results


def run_integrity_checks(
    df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Run all conservative identifier integrity checks."""
    return (
        validate_identifier_completeness(df)
        + validate_primary_identifier_uniqueness(df)
        + validate_identifier_structure(df)
    )
