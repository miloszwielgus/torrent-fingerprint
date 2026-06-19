"""
One-to-many attribution: given a query torrent and a labeled reference corpus,
rank candidate uploaders by fingerprint similarity.

The comparison is provenance-aware: it is restricted to the feature zones the
*query's* source preserved (e.g. a re-indexed or magnet-recovered query is
matched on info-dict features only), so an attribution is never driven by a
site's rewritten outer fields. Every result carries the shared distinctive
features that produced it, for forensic defensibility.
"""
import math
from typing import Any

from .weighting import compute_idf, featurize, IdfMap
from .provenance import classify_provenance, trusted_zones, zone_of, reliability_note

FeatureDict = dict[str, Any]


# A shared term only counts as evidence if it is reasonably rare in the
# reference (IDF here ≈ appears in < 25% of reference torrents). Matching on
# generic features every torrent shares (default key order, common case style)
# is not evidence of common authorship.
_DISCRIMINATING_IDF = math.log(4)


def _verdict(score: float, support: float, n_distinctive: int) -> str:
    # Open-set guard: real same-packager matches corroborate across *several*
    # distinctive features. A single coincidentally-rare shared feature (often a
    # content-structure artifact, not a packaging habit) is not evidence of
    # common authorship, however high the raw cosine.
    if n_distinctive < 2:
        return 'none'
    if score >= 0.80 and n_distinctive >= 3 and support >= 4.0:
        return 'strong'
    if score >= 0.55:
        return 'possible'
    if score >= 0.35:
        return 'weak'
    return 'none'


def _zone_vec(features: FeatureDict, idf: IdfMap, zones: set[str]) -> dict:
    """Weighted vector restricted to the trusted feature zones."""
    return {
        t: w for t, w in featurize(features, idf).items()
        if zone_of(t[0]) in zones or zone_of(t[0]) == 'unknown'
    }


def _cosine(a: dict, b: dict) -> float:
    shared = set(a) & set(b)
    if not shared:
        return 0.0
    dot = sum(a[k] * b[k] for k in shared)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def _shared_features(a: dict, b: dict, idf: IdfMap, top_n: int = 6) -> list[dict]:
    shared = sorted(set(a) & set(b), key=lambda t: -a[t])
    return [{
        'feature': t[0], 'value': t[1], 'weight': round(a[t], 3),
        'distinctive': idf.get(t, 0.0) >= _DISCRIMINATING_IDF,
    } for t in shared[:top_n]]


def _evidence(a: dict, b: dict, idf: IdfMap) -> tuple[float, int]:
    """Discriminating support: summed weight & count of rare shared features."""
    support = 0.0
    n = 0
    for t in set(a) & set(b):
        if idf.get(t, 0.0) >= _DISCRIMINATING_IDF:
            support += a[t]
            n += 1
    return support, n


def attribute(
    query_features: FeatureDict,
    ref_features: list[FeatureDict],
    ref_labels: list[str],
    ref_names: list[str] | None = None,
    top_n: int = 5,
    calibrator=None,
) -> dict:
    """
    Returns a dict with the query's provenance/reliability and a ranked list of
    candidate uploaders, each with a similarity score, verdict, the nearest
    reference torrent, and the shared distinctive features driving the match.
    """
    prov = classify_provenance(query_features)
    zones = trusted_zones(prov)
    result: dict = {
        'provenance': prov,
        'reliability': reliability_note(prov),
        'zones_used': sorted(zones),
        'candidates': [],
    }
    if not zones:
        return result  # content-rehosted: nothing trustworthy to compare

    idf = compute_idf(ref_features)
    qv = _zone_vec(query_features, idf, zones)
    if not qv:
        return result

    # nearest reference torrent per uploader
    best: dict[str, tuple[float, int]] = {}
    for i, rf in enumerate(ref_features):
        score = _cosine(qv, _zone_vec(rf, idf, zones))
        if ref_labels[i] not in best or score > best[ref_labels[i]][0]:
            best[ref_labels[i]] = (score, i)

    ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:top_n]
    for uploader, (score, i) in ranked:
        rv = _zone_vec(ref_features[i], idf, zones)
        support, n_distinctive = _evidence(qv, rv, idf)
        cand = {
            'uploader': uploader,
            'score': round(score, 3),
            'support': round(support, 3),
            'verdict': _verdict(score, support, n_distinctive),
            'distinctive_matches': n_distinctive,
            'nearest': ref_names[i] if ref_names else None,
            'shared': _shared_features(qv, rv, idf),
        }
        if calibrator is not None:
            cand['probability'] = round(calibrator(score, n_distinctive, support), 3)
        result['candidates'].append(cand)
    return result


def fit_calibrator(
    ref_features: list[FeatureDict],
    ref_labels: list[str],
):
    """
    Calibrate a same-uploader probability to *this* reference corpus.

    Runs leave-one-out attribution to collect (score, distinctive_matches,
    support) for every (query, candidate-uploader) pair with a known
    same/different outcome, and fits a logistic regression. Returns a callable
    (score, n_distinctive, support) -> probability, with `.coef_` exposed for
    forensic transparency. Calibrating to the investigator's own corpus is the
    point: similarity means different things in different corpora.
    """
    from sklearn.linear_model import LogisticRegression

    def _feat(c: dict) -> list[float]:
        return [c['score'], c['distinctive_matches'], math.log1p(c['support'])]

    X: list[list[float]] = []
    y: list[int] = []
    n = len(ref_features)
    uploaders = len(set(ref_labels))
    for i in range(n):
        true = ref_labels[i]
        rf = ref_features[:i] + ref_features[i + 1:]
        rl = ref_labels[:i] + ref_labels[i + 1:]
        res = attribute(ref_features[i], rf, rl, top_n=uploaders)
        for c in res['candidates']:
            X.append(_feat(c))
            y.append(1 if c['uploader'] == true else 0)

        # open-set hard negative: same query with its true uploader removed.
        # The nearest remaining candidate is a non-match by construction — this
        # teaches the model that a high score alone is not authorship.
        keep = [j for j in range(n) if j != i and ref_labels[j] != true]
        if len({ref_labels[j] for j in keep}) >= 2:
            res2 = attribute(ref_features[i], [ref_features[j] for j in keep],
                             [ref_labels[j] for j in keep], top_n=1)
            for c in res2['candidates']:
                X.append(_feat(c))
                y.append(0)

    if len(set(y)) < 2:
        return None  # not enough signal to calibrate

    clf = LogisticRegression(class_weight='balanced', max_iter=1000)
    clf.fit(X, y)

    def _prob(score: float, n_distinctive: int, support: float) -> float:
        return float(clf.predict_proba([[score, n_distinctive, math.log1p(support)]])[0, 1])

    _prob.coef_ = dict(zip(('score', 'distinctive_matches', 'log_support'), clf.coef_[0]))
    _prob.intercept_ = float(clf.intercept_[0])
    return _prob
