import math
from typing import Any

FeatureDict = dict[str, Any]
IdfMap = dict[tuple[str, str], float]

# Continuous numerics — too high-cardinality to treat as categorical IDF terms.
# (Their categorical proxies are kept: piece_length_log2 for piece_length, the
# *_bucket features for raw depth/count.)
_SKIP_FEATURES = {
    'piece_count', 'total_size', 'piece_size_ratio', 'piece_length',
    'avg_name_length', 'max_depth', 'padding_count', 'padding_ratio',
}

# ── category-aware weighting ─────────────────────────────────────────────────
#
# IDF alone weights a term purely by rarity, which conflates two unrelated
# things: how *rare* a value is, and how *identity-bearing* the feature is.
# A rare bencode key-ordering (reflects the creation software, hard to fake) is
# worth far more than an equally-rare naming separator (a trivial, mutable
# style choice). We encode that domain knowledge as a per-category prior and
# multiply it with IDF:  weight = IDF(term) × prior[category(feature)].
# Rarity still discriminates *within* a category; the prior orders categories.
#
# This replaces the old hand-tuned skip-list of "features that hurt ARI": a weak
# feature now simply gets a small prior instead of being deleted outright.

_CATEGORY_PRIORS = {
    'toolchain': 3.0,   # creation tool + bencode key ordering — reflects the software, hard to fake
    'tracker':   2.0,   # tracker set / URL schemes — strong infrastructure tell
    'habit':     1.5,   # optional-field habits: comment / publisher / source / private flags
    'pieces':    1.5,   # piece-length choice
    'padding':   1.5,   # padding style (v1 .pad dirs vs v2 attr flag, naming)
    'naming':    1.0,   # separators, case, tag format, name patterns
    'content':   1.0,   # codec / quality tags, primary extension
    'timestamp': 1.0,   # creation hour / day / year habits
    'structure': 0.5,   # depth / file-count buckets — weakly identity-bearing
}
_DEFAULT_PRIOR = 1.0

_FEATURE_CATEGORY = {
    # toolchain — the creation-software fingerprint
    'created_by_raw': 'toolchain', 'created_by_tool': 'toolchain',
    'top_key_order': 'toolchain', 'info_key_order': 'toolchain',
    'encoding_value': 'toolchain', 'has_encoding': 'toolchain',
    # optional-field habits
    'has_comment': 'habit', 'has_publisher': 'habit', 'has_publisher_url': 'habit',
    'has_source': 'habit', 'is_private': 'habit',
    # tracker / announce
    'tracker_domains': 'tracker', 'tracker_domains_str': 'tracker',
    'url_schemes': 'tracker', 'url_schemes_str': 'tracker',
    'has_announce_list': 'tracker', 'single_tracker': 'tracker',
    'tracker_count': 'tracker', 'tier_count': 'tracker',
    # pieces
    'piece_length_log2': 'pieces', 'is_piece_length_pow2': 'pieces',
    # padding
    'has_padding': 'padding', 'padding_dir': 'padding', 'padding_naming': 'padding',
    'has_v2_padding': 'padding',
    # naming
    'separator': 'naming', 'case_style': 'naming', 'tag_format': 'naming',
    'has_iso_date': 'naming', 'starts_with_digits_underscore': 'naming',
    'starts_with_year_dash': 'naming', 'starts_with_abbrev': 'naming',
    'has_crc_tag': 'naming', 'group_tag_style': 'naming',
    'has_sample_dir': 'naming', 'has_subs_dir': 'naming',
    # content type
    'codec_tags': 'content', 'codec_tags_str': 'content',
    'quality_tags': 'content', 'quality_tags_str': 'content',
    'primary_ext': 'content',
    # timestamps
    'has_creation_date': 'timestamp', 'creation_hour_utc': 'timestamp',
    'creation_dow_utc': 'timestamp', 'creation_year': 'timestamp',
    'creation_month': 'timestamp',
    # structure
    'depth_bucket': 'structure', 'file_count_bucket': 'structure',
}


def category_prior(feature_key: str) -> float:
    """Forensic prior for a feature's category (1.0 if uncategorised)."""
    return _CATEGORY_PRIORS.get(_FEATURE_CATEGORY.get(feature_key, ''), _DEFAULT_PRIOR)


def term_weight(term: tuple[str, str], idf: IdfMap) -> float:
    """Effective weight of a term: rarity (IDF) scaled by its category prior."""
    return idf.get(term, 0.0) * category_prior(term[0])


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
    return {term: term_weight(term, idf) for term in _terms(features) if term in idf}
