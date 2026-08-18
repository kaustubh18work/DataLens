from __future__ import annotations

import pandas as pd

from src.quality.quality_score import calculate_quality_score


def test_clean_dataset_has_excellent_summary():
    df = pd.DataFrame({
        "region": ["West", "East", "North"],
        "revenue": [100.0, 200.0, 300.0],
    })

    result = calculate_quality_score(df)

    assert result["score"] == 100.0
    assert result["summary"] == (
        "Excellent data quality with minimal detected issues."
    )


def test_high_overall_score_with_weak_dimension_is_not_called_excellent():
    df = pd.DataFrame({
        "region": ["West", "East", "North"],
        "revenue": [100.0, None, 300.0],
    })

    result = calculate_quality_score(df)

    assert result["score"] == 95.83
    assert result["components"]["completeness"] < 90
    assert "completeness" in result["summary"].lower()
    assert "material" in result["summary"].lower()
    assert "excellent" not in result["summary"].lower()


def test_moderate_quality_summary_identifies_weakest_dimension():
    df = pd.DataFrame({
        "region": ["West", "East", "North", "South"],
        "revenue": [100.0, None, None, None],
    })

    result = calculate_quality_score(df)

    assert result["components"]["completeness"] < 70
    assert "completeness" in result["summary"].lower()
    assert "attention" in result["summary"].lower()
