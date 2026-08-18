from __future__ import annotations

import pandas as pd

from src.profiling.semantic_types import infer_semantic_types


def profile_dataframe(df: pd.DataFrame) -> dict:
    semantic_types = infer_semantic_types(df)

    records = []
    for column in df.columns:
        series = df[column]
        numeric = pd.api.types.is_numeric_dtype(series)

        record = {
            "column": column,
            "dtype": str(series.dtype),
            "semantic_type": semantic_types[column],
            "missing": int(series.isna().sum()),
            "missing_pct": round(float(series.isna().mean() * 100), 2),
            "unique": int(series.nunique(dropna=True)),
            "unique_pct": round(float(series.nunique(dropna=True) / max(len(df), 1) * 100), 2),
        }

        if numeric:
            record.update({
                "min": series.min(),
                "max": series.max(),
                "mean": series.mean(),
                "median": series.median(),
                "std": series.std(),
            })
        else:
            record.update({
                "min": None,
                "max": None,
                "mean": None,
                "median": None,
                "std": None,
            })

        records.append(record)

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_mb": round(float(df.memory_usage(deep=True).sum() / 1024**2), 3),
        "semantic_types": semantic_types,
        "column_profile": pd.DataFrame(records),
    }
