from __future__ import annotations

import pandas as pd

from src.ai.agent import run_analyst
from src.profiling.profiler import profile_dataframe
from src.quality.quality_score import calculate_quality_score


def analyze_dataset(df: pd.DataFrame) -> dict:
    profile = profile_dataframe(df)
    quality = calculate_quality_score(df)
    return {
        "profile": {
            "rows": profile["rows"],
            "columns": profile["columns"],
            "missing_cells": profile["missing_cells"],
            "duplicate_rows": profile["duplicate_rows"],
        },
        "quality": quality,
    }


def ask_dataset(df: pd.DataFrame, question: str, use_llm: bool = False) -> dict:
    result = run_analyst(question, df, use_llm=use_llm)
    return {
        "question": result.question,
        "answer": result.answer,
        "confidence": result.confidence,
        "intent": result.plan.intent,
        "tools": result.plan.tools,
        "limitations": result.limitations,
        "assumptions": result.assumptions,
        "visualization": result.visualization,
        "quality": result.quality,
    }
