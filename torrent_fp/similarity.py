import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from .weighting import FeatureDict, IdfMap, compute_idf, featurize, term_weight


def build_matrix(
    corpus_features: list[FeatureDict],
    idf: IdfMap | None = None,
) -> tuple[np.ndarray, list[tuple[str, str]]]:
    if idf is None:
        idf = compute_idf(corpus_features)

    all_terms = sorted(idf.keys())
    term_idx = {t: i for i, t in enumerate(all_terms)}
    matrix = np.zeros((len(corpus_features), len(all_terms)), dtype=np.float32)

    for i, features in enumerate(corpus_features):
        for term, weight in featurize(features, idf).items():
            matrix[i, term_idx[term]] = weight

    return matrix, all_terms


def pairwise_similarity(matrix: np.ndarray) -> np.ndarray:
    normed = normalize(matrix, norm='l2')
    return cosine_similarity(normed).astype(np.float32)


def score_pair(
    features_a: FeatureDict,
    features_b: FeatureDict,
    idf: IdfMap,
) -> float:
    vec_a = featurize(features_a, idf)
    vec_b = featurize(features_b, idf)
    all_terms = set(vec_a) | set(vec_b)
    if not all_terms:
        return 0.0

    a = np.array([vec_a.get(t, 0.0) for t in all_terms], dtype=np.float64)
    b = np.array([vec_b.get(t, 0.0) for t in all_terms], dtype=np.float64)
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def explain_pair(
    features_a: FeatureDict,
    features_b: FeatureDict,
    idf: IdfMap,
) -> list[dict]:
    vec_a = featurize(features_a, idf)
    vec_b = featurize(features_b, idf)

    rows = []
    for term in sorted(set(vec_a) | set(vec_b), key=lambda t: -term_weight(t, idf)):
        rows.append({
            'feature': term[0],
            'value': term[1],
            'weight': round(term_weight(term, idf), 3),
            'in_a': term in vec_a,
            'in_b': term in vec_b,
            'match': term in vec_a and term in vec_b,
        })
    return rows
