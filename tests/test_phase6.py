import pandas as pd

from src.ai.agent import run_analyst
from src.ai.planner import plan_analysis
from src.exports import build_excel_workbook, build_powerbi_package
from src.privacy.pii import detect_pii
from src.profiling.semantic_types import infer_semantic_types


def sample_df():
    return pd.DataFrame({
        "order_date": pd.date_range("2025-01-31", periods=12, freq="ME"),
        "region": ["West", "North", "South"] * 4,
        "revenue": list(range(100, 112)),
        "profit": list(range(20, 32)),
        "customer_id": [f"C{i:03d}" for i in range(12)],
    })


def test_planner_detects_forecasting_and_ranking():
    df = sample_df()
    assert plan_analysis("predict next 6 month revenue", df).intent == "forecasting"
    assert plan_analysis("which region has the highest profit?", df).intent == "ranking"


def test_ai_answers_are_business_readable_and_visualized():
    result = run_analyst("Which region has the highest profit?", sample_df(), use_llm=False)
    assert "tools" not in result.answer.lower()
    assert "intent" not in result.answer.lower()
    assert result.visualization["type"] == "bar"


def test_semantic_types_cover_business_fields():
    df = pd.DataFrame({
        "order_date": pd.date_range("2026-01-01", periods=2),
        "revenue": [10.0, 20.0],
        "region": ["West", "East"],
        "customer_id": ["001", "002"],
        "feedback": ["good", "great"],
        "is_returned": [True, False],
    })
    types = infer_semantic_types(df)
    assert types["order_date"] == "datetime"
    assert types["revenue"] == "metric"
    assert types["region"] == "geographic"
    assert types["customer_id"] == "identifier"
    assert types["feedback"] == "text"
    assert types["is_returned"] == "boolean"


def test_date_is_not_false_positive_phone_pii():
    df = pd.DataFrame({
        "order_date": ["2026-01-01", "2026-01-02", "2026-01-03"],
    })
    result = detect_pii(df)
    row = result.iloc[0]
    assert "phone" not in row["pii_types"]
    assert row["risk"] == "low"


def test_business_exports_are_generated():
    df = sample_df()
    excel = build_excel_workbook(df, "sample.csv")
    powerbi = build_powerbi_package(df, "sample.csv")
    assert excel[:2] == b"PK"
    assert powerbi[:2] == b"PK"
