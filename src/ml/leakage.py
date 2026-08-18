from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def detect_target_leakage(X: pd.DataFrame, y: pd.Series, target_name: str | None = None) -> list[dict[str, Any]]:
    """Identify features that are suspiciously identical to the target.

    This is a guardrail rather than an automatic rejection of every highly
    predictive feature: derived business features can be legitimate when they
    are available before prediction time. The UI should surface these findings
    so the analyst can make the final modeling decision.
    """
    target = pd.Series(y).reset_index(drop=True)
    findings: list[dict[str, Any]] = []
    target_norm = _norm(target_name or "")
    for column in X.columns:
        series = X[column].reset_index(drop=True)
        if len(series) != len(target):
            continue
        if target_name and _norm(column) == target_norm:
            findings.append({"column": column, "reason": "Feature name matches the prediction target."})
            continue
        if pd.api.types.is_numeric_dtype(series) and pd.api.types.is_numeric_dtype(target):
            a = pd.to_numeric(series, errors="coerce")
            b = pd.to_numeric(target, errors="coerce")
            mask = a.notna() & b.notna()
            if mask.sum() >= 3 and np.allclose(
                a[mask].to_numpy(), b[mask].to_numpy(), rtol=1e-10, atol=1e-12
            ):
                findings.append({"column": column, "reason": "Feature values are identical to the target."})
    return findings
