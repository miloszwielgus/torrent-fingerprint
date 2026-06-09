from collections import defaultdict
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


def _merge_by_epsilon(labels: np.ndarray, dist: np.ndarray, epsilon: float) -> np.ndarray:
    """
    Post-processing step: merge any two clusters whose nearest-pair cosine
    distance is <= epsilon.  Uses single-linkage + union-find.
    This avoids a bug in sklearn 1.9 where cluster_selection_epsilon crashes
    when it would actually trigger a merge.
    """
    cluster_ids = sorted(set(labels) - {-1})
    if len(cluster_ids) < 2:
        return labels

    members: dict[int, list[int]] = defaultdict(list)
    for i, l in enumerate(labels):
        if l != -1:
            members[l].append(i)

    # union-find over cluster index positions
    cid_to_pos = {c: i for i, c in enumerate(cluster_ids)}
    parent = list(range(len(cluster_ids)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    for i, ca in enumerate(cluster_ids):
        for cb in cluster_ids[i + 1:]:
            pa, pb = find(cid_to_pos[ca]), find(cid_to_pos[cb])
            if pa == pb:
                continue
            min_d = min(dist[a, b] for a in members[ca] for b in members[cb])
            if min_d <= epsilon:
                union(cid_to_pos[ca], cid_to_pos[cb])

    root_map: dict[int, int] = {}
    new_labels = labels.copy()
    for i, l in enumerate(labels):
        if l == -1:
            continue
        root = find(cid_to_pos[l])
        if root not in root_map:
            root_map[root] = len(root_map)
        new_labels[i] = root_map[root]

    return new_labels


def cluster(
    matrix: np.ndarray,
    min_cluster_size: int = 2,
    min_samples: int | None = None,
    epsilon: float = 0.0,
    method: str = 'eom',
) -> ClusterResult:
    """
    Parameters
    ----------
    min_cluster_size : int
        Minimum points to form a cluster.  Higher → fewer, larger clusters.
    min_samples : int | None
        Controls conservatism; defaults to min_cluster_size.
        Higher → more noise points, tighter core clusters.
    epsilon : float  [0.0 – 1.0]
        Merge clusters whose nearest-pair cosine distance is within this threshold.
        0.0 = strict (default), 0.5 = quite permissive.
        Raise this first when you have too many small clusters.
    method : 'eom' | 'leaf'
        'eom'  (default) – variable-density clusters, prefers larger clusters.
        'leaf' – finds the smallest stable leaf clusters; more granular.
    """
    normed = normalize(matrix, norm='l2').astype(np.float64)
    dist = np.clip(1.0 - cosine_similarity(normed), 0.0, 2.0).astype(np.float64)

    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_epsilon=0.0,
        cluster_selection_method=method,
        metric='precomputed',
        copy=True,
    )
    clusterer.fit(dist)

    labels = clusterer.labels_
    if epsilon > 0.0:
        labels = _merge_by_epsilon(labels, dist, epsilon)

    n_clusters = int(len(set(labels)) - (1 if -1 in labels else 0))
    n_noise = int((labels == -1).sum())

    return ClusterResult(
        labels=labels,
        probabilities=clusterer.probabilities_,
        n_clusters=n_clusters,
        n_noise=n_noise,
    )
