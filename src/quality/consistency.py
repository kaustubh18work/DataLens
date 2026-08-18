from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _relative_error(actual: pd.Series, expected: pd.Series) -> pd.Series:
    denominator = expected.abs().clip(lower=np.finfo(float).eps)
    return (actual - expected).abs() / denominator


def _check_relationship(
    df: pd.DataFrame,
    actual_column: str,
    expected_columns: tuple[str, str],
    formula: str,
    tolerance: float = 0.05,
) -> dict[str, Any] | None:
    required = (actual_column, *expected_columns)

    if not all(column in df.columns for column in required):
        return None

    work = df[list(required)].apply(
        pd.to_numeric,
        errors="coerce",
    ).dropna()

    if work.empty:
        return None

    if formula == "revenue_minus_cost":
        expected = work[expected_columns[0]] - work[expected_columns[1]]
    elif formula == "revenue_minus_returns":
        expected = work[expected_columns[0]] - work[expected_columns[1]]
    else:
        return None

    error = _relative_error(work[actual_column], expected)
    violations = error > tolerance

    violation_count = int(violations.sum())
    checked_rows = len(work)
    consistency_rate = float((~violations).mean() * 100)

    return {
        "rule_id": "consistency.business_relationships",
        "relationship": f"{actual_column} ≈ {formula}",
        "columns": list(required),
        "formula": formula,
        "tolerance_pct": tolerance * 100,
        "checked_rows": checked_rows,
        "violation_count": violation_count,
        "consistency_rate": round(consistency_rate, 2),
        "passed": violation_count == 0,
        "message": (
            f"{actual_column} is consistent with the candidate relationship "
            f"within a {tolerance * 100:.1f}% relative tolerance."
            if violation_count == 0
            else (
                f"{violation_count:,} of {checked_rows:,} rows differ from the "
                f"candidate relationship by more than {tolerance * 100:.1f}%."
            )
        ),
    }


def detect_business_relationships(
    df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Detect conservative candidate relationships among business metrics."""
    results: list[dict[str, Any]] = []

    # Candidate: profit ≈ revenue - cost.
    result = _check_relationship(
        df,
        actual_column="profit",
        expected_columns=("revenue", "cost"),
        formula="revenue_minus_cost",
    )
    if result is not None:
        results.append(result)

    # Candidate: net_revenue ≈ revenue - return_amount.
    result = _check_relationship(
        df,
        actual_column="net_revenue",
        expected_columns=("revenue", "return_amount"),
        formula="revenue_minus_returns",
    )
    if result is not None:
        results.append(result)

    return results


def run_consistency_checks(
    df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Run all conservative business consistency checks."""
    return detect_business_relationships(df)
