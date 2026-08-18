from __future__ import annotations
import pandas as pd
import numpy as np

def iqr_anomalies(df: pd.DataFrame, column: str) -> pd.DataFrame:
    result = df.copy()
    values = pd.to_numeric(result[column], errors="coerce")
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    if pd.isna(iqr) or iqr == 0:
        result["anomaly"] = False
        result["anomaly_score"] = 0.0
        return result
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    result["anomaly"] = (values < lower) | (values > upper)
    distance = np.where(
        values < lower, lower - values,
        np.where(values > upper, values - upper, 0)
    )
    result["anomaly_score"] = pd.Series(distance, index=result.index).fillna(0.0)
    return result
