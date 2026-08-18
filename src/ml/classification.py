from __future__ import annotations

from dataclasses import dataclass
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.ml.preprocessing import build_preprocessor
from src.ml.evaluation import classification_metrics


@dataclass
class ClassificationResult:
    model_name: str
    pipeline: Pipeline
    holdout_metrics: dict
    cv_metrics: dict
    target_classes: list


def train_classification_models(X_train: pd.DataFrame, X_test: pd.DataFrame, y_train, y_test) -> list[ClassificationResult]:
    if len(X_train) < 4 or len(X_test) < 1:
        raise ValueError("Not enough rows for a reliable classification train/test split.")
    y_train = pd.Series(y_train).reset_index(drop=True)
    y_test = pd.Series(y_test).reset_index(drop=True)
    if y_train.isna().any() or y_test.isna().any():
        raise ValueError("Classification targets cannot contain missing values after validation.")

    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    class_counts = pd.Series(y_train_encoded).value_counts()
    if len(class_counts) < 2:
        raise ValueError("The training target must contain at least two classes.")
    min_class = int(class_counts.min())
    n_splits = min(5, min_class)
    if len(X_train) >= 2000:
        n_splits = min(n_splits, 3)
    if n_splits < 2:
        raise ValueError("Each training class needs at least two observations for cross-validation.")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=120, max_depth=6, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, random_state=42,
            n_jobs=2, eval_metric="logloss",
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=120, learning_rate=0.05, num_leaves=31,
            random_state=42, n_jobs=2, verbosity=-1,
        ),
    }
    results = []
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    for name, model in models.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", model),
        ])
        pipeline.set_output(transform="pandas")
        pipeline.fit(X_train, y_train_encoded)
        pred_encoded = pipeline.predict(X_test)
        pred = label_encoder.inverse_transform(pred_encoded.astype(int))
        proba = pipeline.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        cv_result = cross_validate(
            pipeline, X_train, y_train_encoded, cv=cv,
            scoring=["accuracy", "f1_weighted"], n_jobs=1,
        )
        results.append(ClassificationResult(
            model_name=name,
            pipeline=pipeline,
            holdout_metrics=classification_metrics(y_test, pred, proba),
            cv_metrics={
                "cv_accuracy_mean": float(cv_result["test_accuracy"].mean()),
                "cv_f1_mean": float(cv_result["test_f1_weighted"].mean()),
                "cv_folds": int(n_splits),
            },
            target_classes=list(label_encoder.classes_),
        ))
    return results
