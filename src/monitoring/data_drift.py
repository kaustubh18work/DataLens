from __future__ import annotations

import pandas as pd


def compare_schema(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    ref_cols = set(reference.columns)
    cur_cols = set(current.columns)

    return {
        "added_columns": sorted(cur_cols - ref_cols),
        "removed_columns": sorted(ref_cols - cur_cols),
        "common_columns": sorted(ref_cols & cur_cols),
        "reference_rows": len(reference),
        "current_rows": len(current),
        "row_change_pct": float(
            (len(current) - len(reference)) / max(len(reference), 1) * 100
        ),
    }


def numeric_distribution_shift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for column in reference.select_dtypes(include="number").columns:
        if column not in current.columns:
            continue
        ref = pd.to_numeric(reference[column], errors="coerce").dropna()
        cur = pd.to_numeric(current[column], errors="coerce").dropna()
        if ref.empty or cur.empty:
            continue
        rows.append({
            "column": column,
            "reference_mean": float(ref.mean()),
            "current_mean": float(cur.mean()),
            "mean_change_pct": float(
                (cur.mean() - ref.mean()) / abs(ref.mean()) * 100
            ) if ref.mean() else None,
            "reference_std": float(ref.std()),
            "current_std": float(cur.std()),
        })
    return pd.DataFrame(rows)
