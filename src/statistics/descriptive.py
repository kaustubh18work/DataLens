from __future__ import annotations
import pandas as pd
from scipy.stats import skew, kurtosis

def descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in df.select_dtypes(include="number").columns:
        s = pd.to_numeric(df[column], errors="coerce").dropna()
        if s.empty:
            continue
        rows.append({
            "column": column,
            "count": int(s.count()),
            "mean": float(s.mean()),
            "median": float(s.median()),
            "std": float(s.std()),
            "min": float(s.min()),
            "q25": float(s.quantile(.25)),
            "q75": float(s.quantile(.75)),
            "max": float(s.max()),
            "skewness": float(skew(s, bias=False)) if len(s) > 2 else None,
            "kurtosis": float(kurtosis(s, bias=False)) if len(s) > 3 else None,
        })
    return pd.DataFrame(rows)
