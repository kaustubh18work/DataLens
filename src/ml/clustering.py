from __future__ import annotations

from dataclasses import dataclass
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from src.ml.evaluation import clustering_metrics


@dataclass
class ClusteringResult:
    model: KMeans
    labels: pd.Series
    metrics: dict


def kmeans_clustering(
    df: pd.DataFrame,
    columns: list[str],
    n_clusters: int = 3,
) -> ClusteringResult:
    if len(columns) < 1:
        raise ValueError("Select at least one numeric feature.")
    if n_clusters < 2:
        raise ValueError("n_clusters must be >= 2.")

    X = df[columns].apply(pd.to_numeric, errors="coerce")
    X = SimpleImputer(strategy="median").fit_transform(X)
    X = StandardScaler().fit_transform(X)

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    labels = model.fit_predict(X)

    return ClusteringResult(
        model=model,
        labels=pd.Series(labels, index=df.index, name="cluster"),
        metrics=clustering_metrics(X, labels),
    )
