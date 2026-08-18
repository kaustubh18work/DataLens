from __future__ import annotations

import pandas as pd
from sklearn.inspection import permutation_importance


def permutation_feature_importance(
    pipeline,
    X_test: pd.DataFrame,
    y_test,
    scoring: str,
    top_n: int = 20,
) -> pd.DataFrame:
    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring=scoring,
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )
    frame = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })
    return frame.sort_values("importance_mean", ascending=False).head(top_n)
