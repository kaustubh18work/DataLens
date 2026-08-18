from __future__ import annotations

import pandas as pd


def apply_numeric_scenario(
    df: pd.DataFrame,
    adjustments: dict[str, float],
) -> pd.DataFrame:
    """
    Apply transparent percentage adjustments to numeric columns.
    Example: {"revenue": 10} means +10%.
    Original data is never modified.
    """
    result = df.copy()
    for column, percent in adjustments.items():
        if column not in result.columns:
            raise KeyError(f"Unknown column: {column}")
        result[column] = pd.to_numeric(result[column], errors="coerce") * (
            1 + percent / 100
        )
    return result


def scenario_delta(
    baseline: pd.DataFrame,
    scenario: pd.DataFrame,
    metric: str,
) -> dict:
    base = pd.to_numeric(baseline[metric], errors="coerce").sum()
    alt = pd.to_numeric(scenario[metric], errors="coerce").sum()
    return {
        "metric": metric,
        "baseline_total": round(float(base), 10),
        "scenario_total": round(float(alt), 10),
        "absolute_delta": round(float(alt - base), 10),
        "percentage_delta": round(float((alt - base) / abs(base) * 100), 10) if base else None,
    }
