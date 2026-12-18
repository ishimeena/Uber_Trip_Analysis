"""K-Means pickup clustering."""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def choose_cluster_count(df: pd.DataFrame, max_clusters: int = 8):
    coords = df[["latitude", "longitude"]].dropna()
    if len(coords) < 3:
        raise ValueError("At least three coordinate records are required")
    scaled = StandardScaler().fit_transform(coords)
    upper = min(max_clusters, len(coords) - 1)
    candidates = range(2, upper + 1)
    scores = {}
    for k in candidates:
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(scaled)
        scores[k] = silhouette_score(scaled, labels)
    return max(scores, key=scores.get), scores


def cluster_pickups(df: pd.DataFrame, n_clusters: int):
    coords = df[["latitude", "longitude"]].dropna().copy()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(coords)
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    coords["cluster"] = model.fit_predict(scaled)
    centers = pd.DataFrame(
        scaler.inverse_transform(model.cluster_centers_),
        columns=["latitude", "longitude"],
    )
    centers["cluster"] = range(n_clusters)
    counts = coords["cluster"].value_counts().rename("count")
    centers = centers.join(counts, on="cluster")
    return coords, centers

