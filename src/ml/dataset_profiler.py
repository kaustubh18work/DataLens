from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.profiling.semantic_types import infer_semantic_types


@dataclass
class DatasetMLProfile:
    counts: dict[str, int]
    columns_by_type: dict[str, list[str]]
    recommended_tasks: list[dict[str, Any]]


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _rank_targets(df: pd.DataFrame, candidates: list[str]) -> list[str]:
    """Rank candidate targets using business semantics without changing eligibility."""
    priority_tokens = (
        "net_revenue", "revenue", "sales", "net_profit", "profit",
        "income", "amount", "cost", "price", "quantity", "value",
    )

    def score(column: str) -> tuple[int, float, str]:
        name = str(column).lower()
        priority = next((len(priority_tokens) - i for i, token in enumerate(priority_tokens) if token in name), 0)
        numeric = pd.to_numeric(df[column], errors="coerce")
        variation = float(numeric.nunique(dropna=True))
        return priority, variation, name

    return sorted(_unique(candidates), key=score, reverse=True)

def profile_for_ml(df: pd.DataFrame) -> DatasetMLProfile:
    semantic = infer_semantic_types(df)
    groups: dict[str, list[str]] = {}
    for col, kind in semantic.items():
        groups.setdefault(kind, []).append(col)

    groups = {key: _unique(values) for key, values in groups.items()}

    counts = {k: len(v) for k, v in groups.items()}
    # Always expose an explicit unknown bucket so the ML Lab can account for
    # every column instead of silently dropping unsupported semantic types.
    groups.setdefault("unknown", [])
    counts.setdefault("unknown", 0)
    identifiers = set(groups.get("identifier", []))
    metrics = _unique([
        c for c in groups.get("metric", []) + groups.get("numeric", []) + groups.get("percentage", [])
        if c not in identifiers
    ])
    dates = _unique(groups.get("datetime", []))
    categorical = _unique([
        c for c in groups.get("categorical", [])
        + groups.get("binary", [])
        + groups.get("boolean", [])
        + groups.get("geographic", [])
        if c not in identifiers
    ])

    tasks: list[dict[str, Any]] = []

    classification_targets = [
        c for c in categorical
        if 2 <= df[c].nunique(dropna=True) <= 20 and df[c].notna().sum() >= 10
    ]
    if classification_targets:
        tasks.append({
            "task": "Classification",
            "target": classification_targets[0],
            "targets": classification_targets,
            "confidence": "High",
            "reason": "A categorical outcome with a manageable number of classes can be predicted.",
        })

    regression_targets = _rank_targets(df, [
        c for c in metrics
        if df[c].nunique(dropna=True) >= 5 and df[c].notna().sum() >= 10
    ])
    if regression_targets:
        tasks.append({
            "task": "Regression",
            "target": regression_targets[0],
            "targets": regression_targets,
            "confidence": "High",
            "reason": "A numeric business measure has enough observations and variation for prediction.",
        })

    if dates and regression_targets:
        tasks.append({
            "task": "Forecasting",
            "target": regression_targets[0],
            "targets": regression_targets,
            "date": dates[0],
            "confidence": "High",
            "reason": "A time field and numeric business measure were detected.",
        })

    if len(metrics) >= 2:
        tasks.append({
            "task": "Clustering",
            "target": None,
            "targets": metrics,
            "confidence": "Medium",
            "reason": "Multiple numeric behavioral features can support segmentation.",
        })
        tasks.append({
            "task": "Anomaly Detection",
            "target": None,
            "targets": metrics,
            "confidence": "Medium",
            "reason": "Multiple numeric measures are available for unusual-record detection.",
        })

    text_columns = _unique(groups.get("text", []) + groups.get("high_cardinality_text", []))
    if text_columns:
        tasks.append({
            "task": "Text Analytics",
            "target": text_columns[0],
            "targets": text_columns,
            "confidence": "Medium",
            "reason": "Text-like fields were detected and can support NLP exploration.",
        })

    # Hard de-duplication at the presentation boundary protects the UI even if
    # future recommendation rules accidentally emit the same task family twice.
    unique_tasks = []
    seen = set()
    for task in tasks:
        key = (task.get("task"), task.get("target"), tuple(task.get("targets", [])))
        if key not in seen:
            seen.add(key)
            unique_tasks.append(task)

    return DatasetMLProfile(counts=counts, columns_by_type=groups, recommended_tasks=unique_tasks)
