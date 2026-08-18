from __future__ import annotations

import pandas as pd

from src.ai.agent import run_analyst


def test_analyst_quality_context_is_exposed_in_response():
    df = pd.DataFrame({
        "region": ["West", "East", "North"],
        "revenue": [100.0, 200.0, 300.0],
    })

    result = run_analyst(
        "Which region has the highest revenue?",
        df,
        use_llm=False,
    )

    assert result.quality is not None
    assert result.quality["score"] == 100.0
    assert result.quality["failed_checks"] == 0


def test_degraded_quality_context_contains_review_findings():
    df = pd.DataFrame({
        "order_id": ["ORD001", "ORD002", "ORD003"],
        "region": ["West", "East", "North"],
        "revenue": [100.0, None, 300.0],
    })

    result = run_analyst(
        "Which region has the highest revenue?",
        df,
        use_llm=False,
    )

    assert result.quality is not None
    assert result.quality["score"] < 99.5
    assert result.quality["components"]["completeness"] < 100
    assert "⚠️" in result.answer
