from __future__ import annotations
import pandas as pd

METRIC_HINTS = ("revenue", "sales", "profit", "income", "amount", "price", "cost", "salary")

def discover_metrics(df: pd.DataFrame) -> list[str]:
    numeric = list(df.select_dtypes(include="number").columns)
    hinted = [c for c in numeric if any(h in c.lower() for h in METRIC_HINTS)]
    return hinted + [c for c in numeric if c not in hinted]

def calculate_kpis(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in discover_metrics(df):
        s = pd.to_numeric(df[column], errors="coerce").dropna()
        if s.empty:
            continue
        rows.append({
            "metric": column,
            "total": float(s.sum()),
            "average": float(s.mean()),
            "median": float(s.median()),
            "minimum": float(s.min()),
            "maximum": float(s.max()),
        })
    return pd.DataFrame(rows)
