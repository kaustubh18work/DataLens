import pandas as pd

from src.ml.evaluation import classification_metrics, regression_metrics
from src.ml.clustering import kmeans_clustering
from src.ml.model_selection import choose_best_regression


def test_classification_metrics():
    result = classification_metrics([0, 1, 1, 0], [0, 1, 0, 0])
    assert 0 <= result["accuracy"] <= 1
    assert "f1" in result


def test_regression_metrics():
    result = regression_metrics([1, 2, 3], [1, 2, 4])
    assert result["rmse"] > 0
    assert "r2" in result


def test_kmeans():
    df = pd.DataFrame({
        "x": [1, 1, 2, 2, 10, 10, 11, 11],
        "y": [1, 2, 1, 2, 10, 11, 10, 11],
    })
    result = kmeans_clustering(df, ["x", "y"], 2)
    assert len(result.labels) == len(df)


def test_regression_selection():
    class R:
        def __init__(self, name, mae):
            self.model_name = name
            self.cv_metrics = {"cv_mae_mean": mae}
    best = choose_best_regression([R("a", 10), R("b", 5)])
    assert best.model_name == "b"
