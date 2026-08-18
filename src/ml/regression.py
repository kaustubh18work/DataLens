from __future__ import annotations

from dataclasses import dataclass
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from src.ml.preprocessing import build_preprocessor
from src.ml.evaluation import regression_metrics


@dataclass
class RegressionResult:
    model_name: str
    pipeline: Pipeline
    holdout_metrics: dict
    cv_metrics: dict


def train_regression_models(X_train: pd.DataFrame, X_test: pd.DataFrame, y_train, y_test) -> list[RegressionResult]:
    if len(X_train) < 4 or len(X_test) < 1:
        raise ValueError("Not enough rows for a reliable regression train/test split.")
    if pd.Series(y_train).nunique(dropna=True) < 2:
        raise ValueError("The regression target must contain at least two distinct values.")
    n_splits = min(5, len(X_train))
    if len(X_train) >= 2000:
        n_splits = min(n_splits, 3)
    if n_splits < 2:
        raise ValueError("At least two training observations are required for cross-validation.")

    models = {
        "Ridge Regression": Ridge(),
        "Random Forest": RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=120, max_depth=6, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=2),
        "LightGBM": LGBMRegressor(n_estimators=120, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=2, verbosity=-1),
    }
    results = []
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    for name, model in models.items():
        pipeline = Pipeline([("preprocessor", build_preprocessor(X_train)), ("model", model)])
        pipeline.set_output(transform="pandas")
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        cv_result = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=["neg_mean_absolute_error", "r2"], n_jobs=1)
        results.append(RegressionResult(
            model_name=name,
            pipeline=pipeline,
            holdout_metrics=regression_metrics(y_test, pred),
            cv_metrics={
                "cv_mae_mean": float(-cv_result["test_neg_mean_absolute_error"].mean()),
                "cv_r2_mean": float(cv_result["test_r2"].mean()),
                "cv_folds": int(n_splits),
            },
        ))
    return results
