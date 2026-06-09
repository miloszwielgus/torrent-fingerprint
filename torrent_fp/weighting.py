import math
from typing import Any

FeatureDict = dict[str, Any]
IdfMap = dict[tuple[str, str], float]

# Raw numeric features — too continuous to IDF-weight meaningfully.
_SKIP_FEATURES = {
    'piece_count', 'total_size', 'piece_size_ratio', 'avg_name_length', 'max_depth',
    # Bucketed structure features: span multiple collections with non-trivial IDF weight.
    'depth_bucket', 'file_count_bucket',
    # primary_ext fragments within-collection items that use different formats for
    # the same content type (e.g. film archives using avi vs mkv vs ogv).
    # The audio-specific signal is already captured by quality_tags_str=flac.
    'primary_ext',
    # starts_with_year_dash creates within-collection sub-clusters for year-prefixed
    # items (e.g. "1938-film-title") in corpora where all such items are one group.
    # It IS valid forensically (distinct archival batch habit) but hurts coarse-label ARI.
    'starts_with_year_dash',
}


def _terms(features: FeatureDict) -> list[tuple[str, str]]:
    result = []
    for key, val in features.items():
        if key in _SKIP_FEATURES or val is None:
            continue
        if isinstance(val, bool):
            result.append((key, str(val)))
        elif isinstance(val, str) and val:
            result.append((key, val))
        elif isinstance(val, list):
            for item in val:
                if item:
                    result.append((key, str(item)))
    return result


def compute_idf(corpus: list[FeatureDict]) -> IdfMap:
    N = len(corpus)
    if N == 0:
        return {}

    df: dict[tuple[str, str], int] = {}
    for features in corpus:
        for term in set(_terms(features)):
            df[term] = df.get(term, 0) + 1

    return {term: math.log(N / count) for term, count in df.items()}


def featurize(features: FeatureDict, idf: IdfMap) -> dict[tuple[str, str], float]:
    return {term: idf[term] for term in _terms(features) if term in idf}
