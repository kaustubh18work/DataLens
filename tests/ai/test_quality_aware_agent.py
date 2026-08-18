from __future__ import annotations

import pandas as pd

from src.ai.agent import run_analyst


def baseline_df() -> pd.DataFrame:
    return pd.DataFrame({
        "order_id": ["ORD001", "ORD002", "ORD003", "ORD004"],
        "customer_id": ["CUS001", "CUS001", "CUS002", "CUS003"],
        "order_date": [
            "2026-01-01",
            "2026-01-02",
            "2026-01-03",
            "2026-01-04",
        ],
        "region": ["West", "East", "West", "North"],
        "revenue": [100.0, 200.0, 300.0, 400.0],
        "cost": [60.0, 120.0, 180.0, 240.0],
        "profit": [40.0, 80.0, 120.0, 160.0],
        "return_amount": [0.0, 10.0, 20.0, 30.0],
        "net_revenue": [100.0, 190.0, 280.0, 370.0],
        "discount": [0.10, 0.15, 0.20, 0.25],
    })


def run(df: pd.DataFrame):
    return run_analyst(
        "Which region has the highest revenue?",
        df,
        use_llm=False,
    )


def test_clean_dataset_has_no_quality_warning():
    result = run(baseline_df())

    assert result.quality is not None
    assert result.quality["score"] >= 99.5
    assert "⚠️" not in result.answer


def test_missing_value_triggers_quality_warning():
    df = baseline_df()
    df.loc[0, "revenue"] = None

    result = run(df)

    assert result.quality["score"] < 99.5
    assert "⚠️" in result.answer
    assert "data quality" in result.answer.lower()


def test_invalid_percentage_triggers_quality_warning():
    df = baseline_df()
    df.loc[0, "discount"] = 1.50

    result = run(df)

    assert result.quality["components"]["validity"] < 100
    assert "⚠️" in result.answer
    assert "percentage" in result.answer.lower()


def test_broken_business_relationship_triggers_quality_warning():
    df = baseline_df()
    df.loc[1, "profit"] = 999.0

    result = run(df)

    assert result.quality["components"]["consistency"] < 100
    assert "⚠️" in result.answer


def test_missing_primary_identifier_triggers_quality_warning():
    df = baseline_df()
    df.loc[1, "order_id"] = None

    result = run(df)

    assert result.quality["components"]["integrity"] < 100
    assert "⚠️" in result.answer
    assert "order_id" in result.answer


def test_duplicate_primary_identifier_triggers_quality_warning():
    df = baseline_df()
    df.loc[1, "order_id"] = "ORD001"

    result = run(df)

    assert result.quality["components"]["integrity"] < 100
    assert "⚠️" in result.answer
    assert "duplicate" in result.answer.lower()


def test_bad_identifier_structure_triggers_quality_warning():
    df = baseline_df()
    df.loc[1, "order_id"] = "BAD"

    result = run(df)

    assert result.quality["components"]["integrity"] < 100
    assert "⚠️" in result.answer
    assert "identifier" in result.answer.lower()


def test_multiple_quality_failures_produce_one_consolidated_warning():
    df = baseline_df()

    df.loc[0, "revenue"] = None
    df.loc[1, "discount"] = 1.50
    df.loc[2, "profit"] = 999.0
    df.loc[3, "order_id"] = None

    result = run(df)

    assert result.quality["failed_checks"] >= 3
    assert "⚠️" in result.answer
    assert result.answer.count("⚠️") == 1
