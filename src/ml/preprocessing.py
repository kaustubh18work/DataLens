from __future__ import annotations

import re

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


_ID_TOKENS = {"id", "identifier", "key", "code"}
_DATE_TOKENS = {"date", "time", "timestamp", "month", "year"}


def _looks_like_identifier(column: str) -> bool:
    tokens = [token for token in re.split(r"[^a-z0-9]+", str(column).lower()) if token]
    return bool(set(tokens) & _ID_TOKENS) or str(column).lower().endswith("_code")


def _looks_like_datetime(column: str) -> bool:
    tokens = [token for token in re.split(r"[^a-z0-9]+", str(column).lower()) if token]
    return bool(set(tokens) & _DATE_TOKENS)


def usable_feature_columns(X: pd.DataFrame) -> list[str]:
    """Return model-safe columns with observed data and useful cardinality."""
    if X.empty:
        return []
    usable: list[str] = []
    for column in X.columns:
        series = X[column]
        if series.isna().all():
            continue
        # Explicit IDs/codes are identifiers, not predictive business features.
        non_null_unique = int(series.nunique(dropna=True))
        if _looks_like_identifier(str(column)) and non_null_unique > 2:
            continue
        if pd.api.types.is_datetime64_any_dtype(series) or _looks_like_datetime(str(column)):
            # Datetime is handled by forecasting/trend workflows rather than a generic tabular model.
            continue
        usable.append(column)
    return usable


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    usable = usable_feature_columns(X)
    numeric = [c for c in X[usable].select_dtypes(include="number").columns if X[c].notna().any()]
    categorical = [
        c for c in X[usable].select_dtypes(include=["object", "string", "category", "bool"]).columns
        if X[c].notna().any()
        and not (X[c].nunique(dropna=True) > 50 and X[c].nunique(dropna=True) / max(len(X), 1) > 0.5)
    ]

    if not numeric and not categorical:
        raise ValueError("No usable feature columns remain after removing empty, identifier or high-cardinality fields.")

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric),
            ("categorical", categorical_pipe, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
