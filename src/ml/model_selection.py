from __future__ import annotations


def choose_best_classification(results):
    if not results:
        raise ValueError("No model results.")
    return max(results, key=lambda r: (r.cv_metrics.get("cv_f1_mean", float("-inf")), r.holdout_metrics.get("f1", float("-inf"))))


def choose_best_regression(results):
    if not results:
        raise ValueError("No model results.")
    return min(results, key=lambda r: (r.cv_metrics.get("cv_mae_mean", float("inf")), -r.cv_metrics.get("cv_r2_mean", float("-inf"))))
