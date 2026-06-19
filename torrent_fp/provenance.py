"""
Provenance classification + feature-zone awareness.

A .torrent has two zones, and where it was obtained determines which one still
carries the *original packager's* fingerprint:

  OUTER dict  — announce/trackers, `created by`, `creation date`, `comment`,
                `encoding`, and the outer key ordering.  These live outside the
                info dict, so any index/site can rewrite them, and magnet+DHT
                (BEP-9) never transfers them at all.

  INNER info  — name, file list, piece length, padding, `source`, `private`,
                and the key ordering *inside* info.  The info-hash is computed
                over this dict, so it is the original packager's work and cannot
                be altered without changing the torrent's identity.

Attribution must therefore trust only the zone the source preserved, and say so.
"""
from typing import Any

FeatureDict = dict[str, Any]

# ── feature → zone ──────────────────────────────────────────────────────────
# OUTER: site-editable / absent from magnet recoveries.
# INNER: covered by the info-hash → the original packager's, hash-verified.

OUTER_FEATURES = {
    'created_by_raw', 'created_by_tool', 'top_key_order',
    'has_comment', 'has_publisher', 'has_publisher_url',
    'has_encoding', 'encoding_value',
    'tracker_count', 'tier_count', 'has_announce_list', 'single_tracker',
    'tracker_domains', 'tracker_domains_str', 'url_schemes', 'url_schemes_str',
    'has_creation_date', 'creation_hour_utc', 'creation_dow_utc',
    'creation_year', 'creation_month',
}

INNER_FEATURES = {
    'piece_length', 'piece_length_log2', 'is_piece_length_pow2', 'piece_count',
    'total_size', 'piece_size_ratio',
    'has_padding', 'padding_dir', 'padding_naming', 'padding_count',
    'padding_ratio', 'has_v2_padding',
    'info_key_order', 'is_private', 'has_source',
    'separator', 'case_style', 'tag_format', 'max_depth', 'depth_bucket',
    'avg_name_length', 'file_count_bucket', 'codec_tags', 'quality_tags',
    'codec_tags_str', 'quality_tags_str', 'has_iso_date',
    'starts_with_digits_underscore', 'starts_with_year_dash',
    'starts_with_abbrev', 'primary_ext',
    'has_crc_tag', 'group_tag_style', 'has_sample_dir', 'has_subs_dir',
}


def zone_of(feature_key: str) -> str:
    """'outer', 'inner', or 'unknown' for a feature key."""
    if feature_key in INNER_FEATURES:
        return 'inner'
    if feature_key in OUTER_FEATURES:
        return 'outer'
    return 'unknown'


# ── provenance classification ────────────────────────────────────────────────

# created-by substrings and tracker-domain substrings that mark a torrent as
# regenerated/re-wrapped by an index or content-rehosting archive rather than
# carrying the original uploader's outer metadata.
_REINDEXER_CREATED_BY = ('nyaav2',)
_REINDEXER_TRACKERS = ('nyaa.tracker.wf',)
# NOTE: archive.org trackers (bt1/bt2.archive.org) do NOT imply rehosting — many
# projects (e.g. Rocky Linux) legitimately use them as a seedbox. Content-rehost
# is identified by archive.org's *generator* signature, set when archive.org
# rebuilds the info dict from the files it stores.
_REHOST_CREATED_BY = ('archive.org', 'ia ', 'internet archive')

ORIGINAL = 'original'              # full outer fields → trust everything
REINDEXED = 'reindexed'           # outer rewritten by a site → trust inner only
MAGNET_RECOVERED = 'magnet'       # outer absent (magnet/DHT) → trust inner only
CONTENT_REHOST = 'rehost'         # even the info dict is synthetic → trust nothing

_RELIABILITY = {
    ORIGINAL: 'full fingerprint (original outer + inner)',
    REINDEXED: 'outer rewritten by index — trust info-dict (inner) only',
    MAGNET_RECOVERED: 'magnet/DHT recovery — only info-dict (inner) available',
    CONTENT_REHOST: 'content rehosted — info dict is synthetic, unusable for attribution',
}


def classify_provenance(features: FeatureDict) -> str:
    created = (features.get('created_by_raw') or '').lower()
    trackers = ' '.join(features.get('tracker_domains') or []).lower()

    if any(c in created for c in _REHOST_CREATED_BY):
        return CONTENT_REHOST
    if any(c in created for c in _REINDEXER_CREATED_BY) or any(t in trackers for t in _REINDEXER_TRACKERS):
        return REINDEXED

    # No outer metadata at all → consistent with a magnet/DHT recovery.
    has_outer = (
        features.get('created_by_tool')
        or features.get('has_comment')
        or features.get('has_creation_date')
        or (features.get('tracker_count') or 0) > 0
    )
    if not has_outer:
        return MAGNET_RECOVERED

    return ORIGINAL


def trusted_zones(provenance: str) -> set[str]:
    """Which feature zones to trust for attribution given a provenance class."""
    if provenance == ORIGINAL:
        return {'outer', 'inner'}
    if provenance in (REINDEXED, MAGNET_RECOVERED):
        return {'inner'}
    return set()  # content rehost — nothing is the original packager's


def reliability_note(provenance: str) -> str:
    return _RELIABILITY.get(provenance, provenance)


def filter_to_zones(features: FeatureDict, zones: set[str]) -> FeatureDict:
    """Keep only features in a trusted zone (unknown-zone kept iff anything is trusted)."""
    if not zones:
        return {}
    return {k: v for k, v in features.items() if zone_of(k) in zones or zone_of(k) == 'unknown'}


def trusted_features(features: FeatureDict) -> FeatureDict:
    """Reduce one record to only the features its provenance lets us trust."""
    return filter_to_zones(features, trusted_zones(classify_provenance(features)))


def apply_provenance_filter(corpus_features: list[FeatureDict]) -> list[FeatureDict]:
    """Provenance-aware view of a corpus: each record keeps only its trusted zone.

    In a mixed corpus this stops a re-indexed torrent from matching an original
    one on the *site's* outer fields, while leaving all-original corpora intact.
    """
    return [trusted_features(f) for f in corpus_features]
