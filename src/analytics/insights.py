from __future__ import annotations

import pandas as pd


def generate_basic_insights(
    df: pd.DataFrame,
    quality_score: float | None = None,
) -> list[dict]:
    insights = []

    if quality_score is not None:
        if quality_score >= 90:
            insights.append({
                "priority": "positive",
                "title": "Strong data quality",
                "message": f"Dataset quality score is {quality_score:.1f}/100.",
                "evidence": "Calculated from completeness and uniqueness.",
            })
        elif quality_score < 70:
            insights.append({
                "priority": "high",
                "title": "Data quality requires attention",
                "message": f"Dataset quality score is {quality_score:.1f}/100.",
                "evidence": "Calculated from completeness and uniqueness.",
            })

    missing = df.isna().mean().sort_values(ascending=False)
    if len(missing) and missing.iloc[0] > 0:
        column = missing.index[0]
        insights.append({
            "priority": "important",
            "title": "Missing-data concentration",
            "message": f"{column} has {missing.iloc[0] * 100:.1f}% missing values.",
            "evidence": "Column-level missing-value profiling.",
        })

    duplicates = int(df.duplicated().sum())
    if duplicates:
        insights.append({
            "priority": "important",
            "title": "Duplicate records detected",
            "message": f"{duplicates:,} exact duplicate rows were detected.",
            "evidence": "Exact-row duplicate scan.",
        })

    return insights
