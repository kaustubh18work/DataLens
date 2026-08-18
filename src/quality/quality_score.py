from __future__ import annotations

from typing import Any

import pandas as pd

from src.quality.consistency import run_consistency_checks
from src.quality.integrity import run_integrity_checks
from src.quality.validity import run_validity_checks


DEFAULT_WEIGHTS = {
    "completeness": 0.25,
    "uniqueness": 0.15,
    "validity": 0.25,
    "consistency": 0.20,
    "integrity": 0.15,
}


def _clamp_score(value: float) -> float:
    return round(max(0.0, min(100.0, float(value))), 2)


def _check_score(results: list[dict[str, Any]]) -> float:
    """
    Convert rule-level check results into a 0-100 dimension score.

    Supports both the legacy validity result contract
    (invalid_count/total_count) and the unified quality-rule contract
    (violation_count/checked_rows).
    """
    scored = [
        result
        for result in results
        if result.get("status") != "INFO"
    ]

    if not scored:
        return 100.0

    total_checked = 0
    total_violations = 0

    for result in scored:
        checked_rows = result.get("checked_rows")
        violation_count = result.get("violation_count")

        if checked_rows is None:
            checked_rows = result.get("total_count", 0)

        if violation_count is None:
            violation_count = result.get("invalid_count", 0)

        total_checked += max(int(checked_rows), 0)
        total_violations += max(int(violation_count), 0)

    if total_checked <= 0:
        return 100.0

    return _clamp_score(
        100.0 * (1 - total_violations / total_checked)
    )


def _rule_findings(
    dimension: str,
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    findings = []

    for result in results:
        if result.get("status") == "INFO":
            findings.append({
                "dimension": dimension,
                "severity": "info",
                "status": "INFO",
                "column": result.get("column"),
                "rule_id": result.get("rule_id"),
                "message": result.get("message", ""),
            })
            continue

        if not result.get("passed", False):
            findings.append({
                "dimension": dimension,
                "severity": result.get("severity", "warning"),
                "status": "REVIEW",
                "column": result.get("column"),
                "rule_id": result.get("rule_id"),
                "violation_count": result.get(
                    "violation_count",
                    result.get("invalid_count", 0),
                ),
                "message": result.get("message", ""),
            })

    return findings


def _completeness_score(df: pd.DataFrame) -> float:
    total_cells = max(df.shape[0] * df.shape[1], 1)
    missing_cells = int(df.isna().sum().sum())

    return _clamp_score(
        100.0 * (1 - missing_cells / total_cells)
    )


def _uniqueness_score(df: pd.DataFrame) -> float:
    duplicate_rows = int(df.duplicated().sum())

    return _clamp_score(
        100.0 * (1 - duplicate_rows / max(len(df), 1))
    )


def _dimension_findings(
    components: dict[str, float],
    df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Create deterministic findings for score-based quality dimensions."""
    findings: list[dict[str, Any]] = []

    missing_cells = int(df.isna().sum().sum())
    if components["completeness"] < 100:
        findings.append({
            "dimension": "completeness",
            "severity": "warning",
            "status": "REVIEW",
            "column": None,
            "rule_id": "completeness.missing_values",
            "violation_count": missing_cells,
            "message": (
                f"{missing_cells:,} missing cells were detected across the dataset."
            ),
        })

    duplicate_rows = int(df.duplicated().sum())
    if components["uniqueness"] < 100:
        findings.append({
            "dimension": "uniqueness",
            "severity": "warning",
            "status": "REVIEW",
            "column": None,
            "rule_id": "uniqueness.duplicate_rows",
            "violation_count": duplicate_rows,
            "message": (
                f"{duplicate_rows:,} duplicate rows were detected in the dataset."
            ),
        })

    return findings


def calculate_quality_score(
    df: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> dict:
    """
    Calculate the unified DataLens data-quality score.

    The public score/components contract is preserved while exposing
    rule-level findings and dimension metadata for downstream governance,
    dashboards and reports.
    """
    if df.empty:
        return {
            "score": 0.0,
            "components": {},
            "weights": dict(weights or DEFAULT_WEIGHTS),
            "findings": [],
            "summary": "Dataset is empty; no quality dimensions can be scored.",
        }

    selected_weights = dict(DEFAULT_WEIGHTS)

    if weights is not None:
        unknown = set(weights) - set(DEFAULT_WEIGHTS)
        if unknown:
            raise ValueError(
                f"Unknown quality dimensions: {sorted(unknown)}"
            )

        selected_weights.update(weights)

    total_weight = sum(selected_weights.values())
    if total_weight <= 0:
        raise ValueError("Quality-score weights must sum to a positive value.")

    # Normalize weights so custom configurations do not need to sum exactly
    # to 1.0.
    selected_weights = {
        key: value / total_weight
        for key, value in selected_weights.items()
    }

    completeness = _completeness_score(df)
    uniqueness = _uniqueness_score(df)

    validity_results = run_validity_checks(df)
    consistency_results = run_consistency_checks(df)
    integrity_results = run_integrity_checks(df)

    validity = _check_score(validity_results)
    consistency = _check_score(consistency_results)
    integrity = _check_score(integrity_results)

    components = {
        "completeness": completeness,
        "uniqueness": uniqueness,
        "validity": validity,
        "consistency": consistency,
        "integrity": integrity,
    }

    score = _clamp_score(
        sum(
            components[dimension] * selected_weights[dimension]
            for dimension in components
        )
    )

    findings = (
        _dimension_findings(components, df)
        + _rule_findings("validity", validity_results)
        + _rule_findings("consistency", consistency_results)
        + _rule_findings("integrity", integrity_results)
    )

    failed = [
        finding
        for finding in findings
        if finding["status"] == "REVIEW"
    ]

    weakest_dimension = min(
        components,
        key=components.get,
    )
    weakest_score = components[weakest_dimension]

    if score >= 99.5 and weakest_score >= 99.5:
        summary = "Excellent data quality with minimal detected issues."
    elif score >= 95:
        if weakest_score < 90:
            summary = (
                "Good overall data quality, with a material "
                f"{weakest_dimension} issue requiring review."
            )
        elif weakest_score < 95:
            summary = (
                "Good overall data quality, with some "
                f"{weakest_dimension} issues requiring review."
            )
        else:
            summary = "Good overall data quality with minimal issues requiring review."
    elif score >= 85:
        summary = (
            "Moderate data quality; several areas require attention, "
            f"especially {weakest_dimension}."
        )
    elif score >= 70:
        summary = (
            "Data quality requires attention before relying on the results, "
            f"with {weakest_dimension} as the weakest dimension."
        )
    else:
        summary = (
            "Data quality requires significant attention before critical analysis, "
            f"with {weakest_dimension} as the weakest dimension."
        )

    return {
        "score": score,
        "components": components,
        "weights": selected_weights,
        "findings": findings,
        "summary": summary,
        "failed_checks": len(failed),
    }
