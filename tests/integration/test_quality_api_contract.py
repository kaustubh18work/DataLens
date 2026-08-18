from __future__ import annotations

import pandas as pd

from src.api.service import analyze_dataset, ask_dataset


def test_analyze_dataset_exposes_quality_governance():
    df = pd.DataFrame({
        "region": ["West", "East", "North"],
        "revenue": [100.0, None, 300.0],
    })

    result = analyze_dataset(df)

    assert "quality" in result

    quality = result["quality"]

    assert quality["score"] < 99.5
    assert "components" in quality
    assert "findings" in quality
    assert "failed_checks" in quality

    assert quality["components"]["completeness"] < 100

    assert any(
        finding["dimension"] == "completeness"
        for finding in quality["findings"]
        if finding["status"] == "REVIEW"
    )


def test_ask_dataset_exposes_quality_context():
    df = pd.DataFrame({
        "region": ["West", "East", "North"],
        "revenue": [100.0, None, 300.0],
    })

    result = ask_dataset(
        df,
        "Which region has the highest revenue?",
        use_llm=False,
    )

    assert "quality" in result

    quality = result["quality"]

    assert quality is not None
    assert quality["score"] < 99.5
    assert quality["weakest_dimension"] == "completeness"
    assert quality["weakest_dimension_score"] == 83.33
    assert quality["affected_dimensions"] == ["completeness"]

    assert "⚠️" in result["answer"]
    assert "limitations" in result
    assert "assumptions" in result
    assert "visualization" in result
