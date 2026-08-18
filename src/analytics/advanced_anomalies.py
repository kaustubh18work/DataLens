from __future__ import annotations

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def isolation_forest_anomalies(
    df: pd.DataFrame,
    columns: list[str],
    contamination: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    if not columns:
        raise ValueError("At least one numeric column is required.")

    work = df[columns].apply(pd.to_numeric, errors="coerce")
    valid = work.dropna()

    if len(valid) < 10:
        raise ValueError("At least 10 complete observations are required.")

    scaled = StandardScaler().fit_transform(valid)
    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    predictions = model.fit_predict(scaled)
    scores = -model.decision_function(scaled)

    result = df.copy()
    result["isolation_anomaly"] = False
    result["isolation_score"] = 0.0
    result.loc[valid.index, "isolation_anomaly"] = predictions == -1
    result.loc[valid.index, "isolation_score"] = scores
    return result
