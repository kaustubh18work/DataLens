from __future__ import annotations
import pandas as pd

def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.select_dtypes(include="number")
    if numeric.empty:
        return pd.DataFrame()
    return numeric.describe().T.reset_index().rename(columns={"index": "column"})

def categorical_summary(df: pd.DataFrame, top_n: int = 10) -> dict[str, pd.DataFrame]:
    result = {}
    for column in df.select_dtypes(include=["object", "string", "category"]).columns:
        counts = (
            df[column].value_counts(dropna=False)
            .head(top_n)
            .rename_axis(column)
            .reset_index(name="count")
        )
        counts["percentage"] = counts["count"] / max(len(df), 1) * 100
        result[column] = counts
    return result
