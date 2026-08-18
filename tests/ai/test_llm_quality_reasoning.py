from __future__ import annotations

import pandas as pd

from src.ai.agent import run_analyst
from src.ai.quality_context import build_quality_context
from src.quality.quality_score import calculate_quality_score


def test_quality_context_contains_dimension_specific_reasoning_data():
    df = pd.DataFrame({
        "region": ["West", "East", "North"],
        "revenue": [100.0, None, 300.0],
    })

    quality = calculate_quality_score(df)
    context = build_quality_context(quality)

    assert context["weakest_dimension"] == "completeness"
    assert context["weakest_dimension_score"] == 83.33
    assert context["affected_dimensions"] == ["completeness"]

    assert context["review_findings"]
    assert (
        context["review_findings"][0]["rule_id"]
        == "completeness.missing_values"
    )


def test_deterministic_agent_keeps_quality_context_grounded():
    df = pd.DataFrame({
        "region": ["West", "East", "North"],
        "revenue": [100.0, None, 300.0],
    })

    result = run_analyst(
        "Which region has the highest revenue?",
        df,
        use_llm=False,
    )

    assert result.quality is not None
    assert result.quality["weakest_dimension"] == "completeness"
    assert result.quality["weakest_dimension_score"] == 83.33
    assert "⚠️" in result.answer
