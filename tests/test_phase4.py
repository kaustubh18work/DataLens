import pandas as pd

from src.ai.planner import plan_analysis
from src.ai.agent import run_analyst


def sample_df():
    return pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=12, freq="ME"),
        "region": ["A", "A", "B", "B"] * 3,
        "revenue": list(range(100, 112)),
        "orders": list(range(10, 22)),
    })


def test_planner_detects_trend():
    plan = plan_analysis("Show me the revenue trend over time", sample_df())
    assert plan.intent == "trend_analysis"
    assert "run_trend" in plan.tools


def test_planner_detects_root_cause():
    plan = plan_analysis("Why did revenue decline by region?", sample_df())
    assert plan.intent == "root_cause"


def test_agent_has_grounded_fallback():
    result = run_analyst("Show the revenue trend", sample_df(), use_llm=False)
    assert result.answer
    assert result.tool_results
    assert result.plan.intent == "trend_analysis"
