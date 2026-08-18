from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score,
    silhouette_score, davies_bouldin_score,
)


def classification_metrics(y_true, y_pred, y_proba=None) -> dict:
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    # Keep the legacy short names for existing reports/UI while exposing the
    # explicit weighted metrics for production consumers.
    result.update({
        "precision": result["precision_weighted"],
        "recall": result["recall_weighted"],
        "f1": result["f1_weighted"],
    })
    if y_proba is not None:
        try:
            if getattr(y_proba, "ndim", 1) == 2:
                if y_proba.shape[1] == 2:
                    result["roc_auc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
                else:
                    result["roc_auc_ovr_weighted"] = float(
                        roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
                    )
        except ValueError:
            pass
    return result


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    nonzero = np.abs(y_true) > np.finfo(float).eps
    mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero]))) if nonzero.any() else None
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)),
        "mape": mape,
    }


def clustering_metrics(X, labels) -> dict:
    unique = len(set(labels))
    if unique < 2 or unique >= len(labels):
        return {"silhouette": None, "davies_bouldin": None}
    return {
        "silhouette": float(silhouette_score(X, labels)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
    }
