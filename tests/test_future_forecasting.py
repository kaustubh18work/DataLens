import pandas as pd
import pytest

from src.ai.planner import plan_analysis
from src.ai.tools import run_forecast


def sample_df(months: int = 36) -> pd.DataFrame:
    dates = pd.date_range("2023-01-31", periods=months, freq="ME")
    return pd.DataFrame({
        "date": dates,
        "revenue": [100 + i * 3 + (i % 12) for i in range(months)],
        "profit": [30 + i * 1.2 for i in range(months)],
    })


def test_planner_uses_user_selected_months():
    plan = plan_analysis("Predict revenue for the next 6 months", sample_df())
    assert plan.intent == "forecasting"
    assert plan.parameters["periods"] == 6


def test_planner_converts_years_to_months():
    plan = plan_analysis("Forecast profit for the next 5 years", sample_df())
    assert plan.intent == "forecasting"
    assert plan.parameters["periods"] == 60


def test_planner_supports_two_year_outlook():
    plan = plan_analysis("What will revenue look like in 2 years?", sample_df())
    assert plan.parameters["periods"] == 24


def test_forecast_returns_user_horizon_and_uncertainty():
    result = run_forecast(sample_df(), "date", "revenue", periods=60)
    assert result["horizon_months"] == 60
    assert len(result["forecast"]) == 60
    assert result["confidence_level"] == "lower"
    assert len(result["annual_summary"]) >= 5
    assert "uncertainty" in result["uncertainty_note"].lower()


def test_forecast_rejects_more_than_ten_years():
    with pytest.raises(ValueError, match="120 months"):
        run_forecast(sample_df(), "date", "revenue", periods=121)
