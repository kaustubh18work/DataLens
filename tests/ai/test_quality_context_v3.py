from __future__ import annotations

import pandas as pd

from src.ai.quality_context import build_quality_context
from src.quality.quality_score import calculate_quality_score


def test_quality_context_identifies_weakest_dimension():
    df = pd.DataFrame({
        "region": ["West", "East", "North"],
        "revenue": [100.0, None, 300.0],
    })

    quality = calculate_quality_score(df)
    context = build_quality_context(quality)

    assert context["weakest_dimension"] == "completeness"
    assert context["weakest_dimension_score"] == 83.33


def test_clean_quality_context_has_no_affected_dimensions():
    df = pd.DataFrame({
        "region": ["West", "East", "North"],
        "revenue": [100.0, 200.0, 300.0],
    })

    quality = calculate_quality_score(df)
    context = build_quality_context(quality)

    assert context["weakest_dimension"] is not None
    assert context["weakest_dimension_score"] == 100.0
    assert context["affected_dimensions"] == []
    assert context["review_findings"] == []


def test_quality_context_preserves_dimension_scores():
    df = pd.DataFrame({
        "region": ["West", "East", "North"],
        "revenue": [100.0, None, 300.0],
    })

    quality = calculate_quality_score(df)
    context = build_quality_context(quality)

    assert context["dimensions"] == quality["components"]
    assert context["score"] == quality["score"]
    assert context["failed_checks"] == quality["failed_checks"]
