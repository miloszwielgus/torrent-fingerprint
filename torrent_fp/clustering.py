from dataclasses import dataclass

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class ClusterResult:
    labels: np.ndarray       # -1 = noise
    probabilities: np.ndarray
    n_clusters: int
    n_noise: int


def cluster(
    matrix: np.ndarray,
    min_cluster_size: int = 2,
    min_samples: int | None = None,
) -> ClusterResult:
    normed = normalize(matrix, norm='l2')
    sim = cosine_similarity(normed)
    dist = np.clip(1.0 - sim, 0.0, 2.0).astype(np.float64)

    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='precomputed',
        copy=True,
    )
    clusterer.fit(dist)

    labels = clusterer.labels_
    n_clusters = int(len(set(labels)) - (1 if -1 in labels else 0))
    n_noise = int((labels == -1).sum())

    return ClusterResult(
        labels=labels,
        probabilities=clusterer.probabilities_,
        n_clusters=n_clusters,
        n_noise=n_noise,
    )
