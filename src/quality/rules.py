from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QualityRule:
    rule_id: str
    dimension: str
    description: str
    severity: str = "warning"


DEFAULT_RULES = (
    QualityRule(
        rule_id="completeness.missing_values",
        dimension="completeness",
        description="Detect missing values across the dataset and individual columns.",
        severity="warning",
    ),
    QualityRule(
        rule_id="uniqueness.duplicate_rows",
        dimension="uniqueness",
        description="Detect exact duplicate rows.",
        severity="warning",
    ),
    QualityRule(
        rule_id="validity.numeric_values",
        dimension="validity",
        description="Validate values expected to be numeric according to their semantic type.",
        severity="warning",
    ),
    QualityRule(
        rule_id="validity.datetime_values",
        dimension="validity",
        description="Validate values expected to represent dates or timestamps.",
        severity="warning",
    ),
    QualityRule(
        rule_id="validity.percentage_values",
        dimension="validity",
        description="Validate percentage-like fields against their detected numeric range.",
        severity="warning",
    ),
    QualityRule(
        rule_id="consistency.business_relationships",
        dimension="consistency",
        description="Identify suspicious inconsistencies between related business measures.",
        severity="warning",
    ),
    QualityRule(
        rule_id="integrity.identifiers",
        dimension="integrity",
        description="Check identifier fields for missing or structurally inconsistent values.",
        severity="warning",
    ),
)


def get_default_rules() -> list[QualityRule]:
    """Return the default DataLens quality rule set."""
    return list(DEFAULT_RULES)
