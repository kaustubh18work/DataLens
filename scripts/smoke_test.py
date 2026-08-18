from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.analytics.kpis import calculate_kpis
from src.analytics.correlation import correlation_matrix
from src.ai.agent import run_analyst
from src.profiling.profiler import profile_dataframe
from src.quality.quality_score import calculate_quality_score


def main():
    df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=12, freq="ME"),
        "region": ["Pune", "Mumbai", "Delhi", "Pune"] * 3,
        "revenue": [100, 120, 110, 140, 105, 130, 125, 160, 115, 150, 145, 180],
        "orders": [10, 12, 11, 14, 11, 13, 12, 16, 11, 15, 14, 18],
    })

    assert profile_dataframe(df)["rows"] == 12
    assert 0 <= calculate_quality_score(df)["score"] <= 100
    assert not calculate_kpis(df).empty
    assert not correlation_matrix(df).empty

    result = run_analyst("Show the revenue trend over time", df, use_llm=False)
    assert result.answer
    assert result.plan.intent == "trend_analysis"

    print("DataLens smoke test: PASS")


if __name__ == "__main__":
    main()
