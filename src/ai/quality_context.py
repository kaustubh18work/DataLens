from __future__ import annotations

from typing import Any


def build_quality_context(quality: dict[str, Any]) -> dict[str, Any]:
    """
    Convert the DataLens quality result into a compact AI reasoning context.

    The context is deterministic and grounded only in the quality engine output.
    """
    score = float(quality.get("score", 0.0))

    # AI reliability is intentionally stricter than the overall quality
    # classification. A dataset can still score highly while containing a
    # concrete issue that should be disclosed alongside an analytical answer.
    if score >= 99.5:
        reliability = "high"
        warning_level = "none"
    elif score >= 95:
        reliability = "good"
        warning_level = "minor"
    elif score >= 85:
        reliability = "moderate"
        warning_level = "significant"
    elif score >= 70:
        reliability = "low"
        warning_level = "strong"
    else:
        reliability = "critical"
        warning_level = "critical"

    findings = quality.get("findings", [])
    components = quality.get("components", {})

    review_findings = [
        {
            "dimension": finding.get("dimension"),
            "column": finding.get("column"),
            "rule_id": finding.get("rule_id"),
            "severity": finding.get("severity", "warning"),
            "violation_count": int(finding.get("violation_count", 0)),
            "message": finding.get("message", ""),
        }
        for finding in findings
        if finding.get("status") == "REVIEW"
    ]

    dimension_scores = {
        dimension: float(score)
        for dimension, score in components.items()
    }

    affected_dimensions = sorted({
        finding["dimension"]
        for finding in review_findings
        if finding.get("dimension")
    })

    if dimension_scores:
        weakest_dimension = min(
            dimension_scores,
            key=dimension_scores.get,
        )
        weakest_dimension_score = dimension_scores[weakest_dimension]
    else:
        weakest_dimension = None
        weakest_dimension_score = None

    return {
        "score": score,
        "reliability": reliability,
        "warning_level": warning_level,
        "summary": quality.get("summary", ""),
        "failed_checks": int(quality.get("failed_checks", 0)),
        "dimensions": dimension_scores,
        "weakest_dimension": weakest_dimension,
        "weakest_dimension_score": weakest_dimension_score,
        "affected_dimensions": affected_dimensions,
        "review_findings": review_findings,
    }


def quality_warning(quality: dict[str, Any]) -> str | None:
    """
    Generate a concise deterministic warning for analyst answers.

    High-quality datasets receive no warning. Lower-quality datasets receive
    evidence-backed warnings derived from quality-engine findings.
    """
    context = build_quality_context(quality)

    if context["warning_level"] == "none":
        return None

    findings = context["review_findings"]

    if not findings:
        if context["warning_level"] == "minor":
            return (
                f"Data quality is {context['score']:.1f}/100. "
                "Minor quality issues should be considered when interpreting this result."
            )

        if context["warning_level"] == "significant":
            return (
                f"Data quality is {context['score']:.1f}/100. "
                "This result should be interpreted with caution because the dataset "
                "has significant quality issues."
            )

        return (
            f"Data quality is {context['score']:.1f}/100. "
            "This result may be unreliable because the dataset has critical quality issues."
        )

    messages = [
        str(item["message"]).strip()
        for item in findings
        if str(item["message"]).strip()
    ]

    if context["warning_level"] == "minor":
        prefix = (
            f"Data quality is {context['score']:.1f}/100. "
            "Minor quality issues should be considered."
        )
    elif context["warning_level"] == "significant":
        prefix = (
            f"Data quality is {context['score']:.1f}/100. "
            "Interpret this result with caution because quality issues were detected."
        )
    else:
        prefix = (
            f"Data quality is {context['score']:.1f}/100. "
            "This result may be unreliable because critical quality issues were detected."
        )

    if messages:
        unique_messages = list(dict.fromkeys(messages))
        details = " ".join(unique_messages[:3])
        return f"{prefix} {details}"

    return prefix


def apply_quality_warning(
    answer: str,
    quality: dict[str, Any],
) -> str:
    """Append a grounded quality warning when the dataset requires one."""
    warning = quality_warning(quality)

    if not warning:
        return answer

    return f"{answer}\n\n⚠️ {warning}"
