import io
import pytest
from torrent_fp.parser import make_test_torrent, parse_torrent, _decode, _bencode
from torrent_fp.features import extract_all
from torrent_fp.features.toolchain import ToolchainExtractor
from torrent_fp.features.pieces import PiecesExtractor
from torrent_fp.features.padding import PaddingExtractor
from torrent_fp.features.announce import AnnounceExtractor
from torrent_fp.features.naming import NamingExtractor
from torrent_fp.features.timestamps import TimestampExtractor
from torrent_fp.weighting import compute_idf, featurize
from torrent_fp.similarity import score_pair, explain_pair


def _make_record(overrides=None):
    data = make_test_torrent(overrides)
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix='.torrent', delete=False) as f:
        f.write(data)
        path = f.name
    record = parse_torrent(path)
    os.unlink(path)
    return record


# --- parser ---

def test_bencode_roundtrip():
    original = {b'key': b'value', b'num': 42, b'lst': [b'a', b'b']}
    encoded = _bencode(original)
    decoded, pos = _decode(encoded, 0)
    assert decoded == original
    assert pos == len(encoded)


def test_parse_basic():
    record = _make_record()
    assert record.info_hash  # non-empty sha1
    assert record.name == 'Test.File.2023.1080p'


# --- toolchain ---

def test_toolchain_created_by():
    record = _make_record()
    feat = ToolchainExtractor().extract(record)
    assert feat['created_by_raw'] == 'mktorrent/1.1'
    assert feat['created_by_tool'] == 'mktorrent'
    assert not feat['has_comment']
    assert not feat['is_private']


def test_toolchain_key_order_preserved():
    record = _make_record()
    feat = ToolchainExtractor().extract(record)
    # top-level keys should appear in the order the bencode was written
    assert 'announce' in feat['top_key_order']
    assert 'info' in feat['top_key_order']


# --- pieces ---

def test_pieces_pow2():
    record = _make_record()
    feat = PiecesExtractor().extract(record)
    assert feat['piece_length'] == 524288
    assert feat['is_piece_length_pow2'] is True
    assert feat['piece_length_log2'] == 19
    assert feat['total_size'] == 500000
    assert feat['piece_count'] == 1


# --- padding ---

def test_no_padding_single_file():
    record = _make_record()
    feat = PaddingExtractor().extract(record)
    assert feat['has_padding'] is False
    assert feat['padding_count'] == 0


def test_padding_detected():
    multi_file = {
        b'announce': b'udp://t.example.com:6969',
        b'created by': b'qBittorrent/4.4.2',
        b'info': {
            b'name': b'Album',
            b'piece length': 262144,
            b'pieces': b'\x00' * 20,
            b'files': [
                {b'path': [b'track01.flac'], b'length': 30000000},
                {b'path': [b'.pad', b'123456'], b'length': 4096},
                {b'path': [b'track02.flac'], b'length': 28000000},
            ],
        },
    }
    record = _make_record(multi_file)
    feat = PaddingExtractor().extract(record)
    assert feat['has_padding'] is True
    assert feat['padding_dir'] == '.pad'
    assert feat['padding_naming'] == 'numeric'
    assert feat['padding_count'] == 1


# --- announce ---

def test_announce_single_tracker():
    record = _make_record()
    feat = AnnounceExtractor().extract(record)
    assert feat['tracker_count'] == 1
    assert feat['single_tracker'] is True
    assert 'tracker.example.com' in feat['tracker_domains_str']
    assert 'udp' in feat['url_schemes']


def test_announce_list():
    with_list = {
        b'announce': b'udp://t1.example.com:6969',
        b'announce-list': [
            [b'udp://t1.example.com:6969'],
            [b'https://t2.example.org/announce'],
        ],
        b'info': {b'name': b'X', b'piece length': 524288, b'pieces': b'\x00' * 20, b'length': 100},
    }
    record = _make_record(with_list)
    feat = AnnounceExtractor().extract(record)
    assert feat['tier_count'] == 2
    assert feat['has_announce_list'] is True
    assert feat['tracker_count'] == 2


# --- naming ---

def test_naming_dot_separator():
    record = _make_record()
    feat = NamingExtractor().extract(record)
    assert feat['separator'] == 'dot'
    assert '1080p' in feat['quality_tags']


def test_naming_tag_format():
    with_group = {
        b'info': {
            b'name': b'Some.Show.S01E01.[GroupName]',
            b'piece length': 524288, b'pieces': b'\x00' * 20, b'length': 1000,
        },
    }
    record = _make_record(with_group)
    feat = NamingExtractor().extract(record)
    assert feat['tag_format'] == 'bracket'


# --- timestamps ---

def test_timestamp_present():
    record = _make_record()
    feat = TimestampExtractor().extract(record)
    assert feat['has_creation_date'] is True
    assert feat['creation_year'] == 2023
    assert 0 <= feat['creation_hour_utc'] <= 23
    assert 0 <= feat['creation_dow_utc'] <= 6


def test_timestamp_absent():
    # None values in overrides remove the key from the torrent dict
    no_ts = {
        b'creation date': None,
        b'info': {b'name': b'X', b'piece length': 524288, b'pieces': b'\x00' * 20, b'length': 1},
    }
    record = _make_record(no_ts)
    feat = TimestampExtractor().extract(record)
    assert feat['has_creation_date'] is False
    assert feat['creation_hour_utc'] is None


# --- weighting & similarity ---

def test_idf_rare_features_higher():
    common = {'created_by_tool': 'qBittorrent', 'separator': 'dot'}
    rare   = {'created_by_tool': 'qBittorrent', 'separator': 'dot', 'tracker_domains_str': 'private.tracker.xyz'}
    unrelated = {'created_by_tool': 'mktorrent', 'separator': 'space'}

    corpus = [common, rare, unrelated]
    idf = compute_idf(corpus)

    # private tracker only appears in 1/3 docs — high idf
    assert idf[('tracker_domains_str', 'private.tracker.xyz')] > idf[('separator', 'dot')]


def test_score_pair_identical():
    # IDF requires variation in the corpus — use a second distinct record so weights are non-zero
    r1 = _make_record()
    r_other = _make_record({
        b'created by': b'Transmission/3.00',
        b'announce': b'udp://other.tracker.net:1234',
    })
    feat1 = extract_all(r1)
    feat_other = extract_all(r_other)
    idf = compute_idf([feat1, feat_other])
    score = score_pair(feat1, feat1, idf)
    assert score == pytest.approx(1.0, abs=0.01)


def test_score_pair_different():
    r1 = _make_record()
    r2 = _make_record({
        b'created by': b'Transmission/3.00',
        b'announce': b'udp://completely.different.tracker.net:1234',
    })
    feat1 = extract_all(r1)
    feat2 = extract_all(r2)
    idf = compute_idf([feat1, feat2])
    score = score_pair(feat1, feat2, idf)
    assert score < 0.9


def test_explain_pair_has_matches_and_diverging():
    r1 = _make_record()
    r2 = _make_record({b'created by': b'Transmission/3.00'})
    feat1, feat2 = extract_all(r1), extract_all(r2)
    idf = compute_idf([feat1, feat2])
    rows = explain_pair(feat1, feat2, idf)
    assert any(r['match'] for r in rows)
    assert any(not r['match'] for r in rows)


# --- provenance ---

def test_provenance_original():
    from torrent_fp.provenance import classify_provenance, ORIGINAL
    feat = extract_all(_make_record())  # has created by + announce + creation date
    assert classify_provenance(feat) == ORIGINAL


def test_provenance_reindexed_nyaa():
    from torrent_fp.provenance import classify_provenance, REINDEXED, trusted_zones
    feat = extract_all(_make_record({b'created by': b'NyaaV2'}))
    assert classify_provenance(feat) == REINDEXED
    assert trusted_zones(REINDEXED) == {'inner'}


def test_provenance_magnet_recovered():
    from torrent_fp.provenance import classify_provenance, MAGNET_RECOVERED
    # strip every outer-zone field → consistent with a magnet/DHT recovery
    feat = extract_all(_make_record({
        b'created by': None, b'announce': None, b'announce-list': None,
        b'comment': None, b'creation date': None,
    }))
    assert classify_provenance(feat) == MAGNET_RECOVERED


def test_zone_filtering_drops_outer():
    from torrent_fp.provenance import trusted_features, zone_of
    feat = extract_all(_make_record({b'created by': b'NyaaV2'}))  # reindexed → inner only
    kept = trusted_features(feat)
    assert 'created_by_tool' not in kept            # outer dropped
    assert 'separator' in kept or 'piece_length_log2' in kept  # inner kept
    assert all(zone_of(k) != 'outer' for k in kept)


# --- attribution ---

def _ref_corpus():
    specs = [('ToolA', b'udp://a.example:1'), ('ToolB', b'udp://b.example:2'),
             ('ToolC', b'udp://c.example:3'), ('ToolD', b'udp://d.example:4'),
             ('ToolE', b'udp://e.example:5'), ('ToolF', b'udp://f.example:6')]
    feats, labels, names = [], [], []
    for tool, ann in specs:
        r = _make_record({b'created by': tool.encode(), b'announce': ann})
        feats.append(extract_all(r)); labels.append(tool); names.append(tool)
    return feats, labels, names


def test_attribute_matches_known_uploader():
    from torrent_fp.attribution import attribute
    feats, labels, names = _ref_corpus()
    q = extract_all(_make_record({b'created by': b'ToolA', b'announce': b'udp://a.example:1'}))
    res = attribute(q, feats, labels, names, top_n=3)
    assert res['provenance'] == 'original'
    assert res['candidates'][0]['uploader'] == 'ToolA'
    assert res['candidates'][0]['verdict'] in ('strong', 'possible')


def test_attribute_open_set_abstains():
    from torrent_fp.attribution import attribute
    feats, labels, names = _ref_corpus()
    # a query whose fingerprint matches none of the known uploaders: shares only
    # generic features, so attribution must abstain rather than pick the nearest.
    q = extract_all(_make_record({b'created by': b'TotallyUniqueZZ', b'announce': b'udp://zz.unique:9'}))
    res = attribute(q, feats, labels, names, top_n=3)
    assert all(c['verdict'] == 'none' for c in res['candidates'])


# --- triage CLI ---

def test_triage_cli_dedup_and_signatures(tmp_path):
    import json
    from click.testing import CliRunner
    from torrent_fp.cli import main

    # 2 byte-identical re-posts of packager A + one distinct packager B
    recs = []
    a = _make_record({b'created by': b'ToolA', b'announce': b'udp://a.x:1'})
    fa = extract_all(a)
    for i in range(2):
        recs.append({'path': f'a{i}', 'info_hash': a.info_hash, 'name': f'a{i}', 'features': fa})
    b = _make_record({b'created by': b'ToolB', b'announce': b'udp://b.x:2',
                      b'info': {b'name': b'Other', b'piece length': 262144,
                                b'pieces': b'\x00' * 20, b'length': 1}})
    recs.append({'path': 'b', 'info_hash': b.info_hash, 'name': 'b', 'features': extract_all(b)})

    fpath = tmp_path / 'f.json'
    fpath.write_text(json.dumps({'torrents': recs}))
    out = CliRunner().invoke(main, ['triage', str(fpath)])
    assert out.exit_code == 0
    assert '2 distinct info-hashes' in out.output       # the two A re-posts collapsed
    assert 'packaging signatures' in out.output


# --- calibration ---

def _calib_corpus():
    feats, labels = [], []
    for tool, ann in [('A', b'udp://a:1'), ('B', b'udp://b:2'), ('C', b'udp://c:3')]:
        for k in range(3):
            r = _make_record({b'created by': tool.encode(), b'announce': ann,
                              b'info': {b'name': f'{tool}_rel_{k}'.encode(),
                                        b'piece length': 262144, b'pieces': b'\x00' * 20,
                                        b'length': 100 + k}})
            feats.append(extract_all(r)); labels.append(tool)
    return feats, labels


def test_calibrator_ranks_true_uploader_highest():
    from torrent_fp.attribution import fit_calibrator, attribute
    feats, labels = _calib_corpus()
    cal = fit_calibrator(feats, labels)
    assert cal is not None and hasattr(cal, 'coef_')
    q = extract_all(_make_record({b'created by': b'A', b'announce': b'udp://a:1',
                                  b'info': {b'name': b'A_rel_9', b'piece length': 262144,
                                            b'pieces': b'\x00' * 20, b'length': 999}}))
    res = attribute(q, feats, labels, top_n=3, calibrator=cal)
    by = {c['uploader']: c['probability'] for c in res['candidates']}
    assert 'probability' in res['candidates'][0]
    assert by['A'] == max(by.values())
