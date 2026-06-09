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
