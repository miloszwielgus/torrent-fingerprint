import re
from collections import Counter
from typing import Any

from .base import FeatureExtractor
from ..parser import TorrentRecord

_CODEC_TAGS = {'x264', 'x265', 'h264', 'h265', 'hevc', 'avc', 'xvid', 'divx', 'av1', 'vp9'}
_QUALITY_TAGS = {
    'web-dl', 'webrip', 'bluray', 'bdrip', 'brrip', 'hdtv', 'dvdrip',
    '1080p', '720p', '480p', '2160p', '4k', 'uhd', 'hdr', 'remux',
    'dts', 'aac', 'ac3', 'flac', 'atmos',
}

# Extensions that are metadata/sidecar files, not content — excluded from primary_ext
_META_EXTS = {
    'xml', 'sqlite', 'sha1', 'md5', 'sfv', 'ffp', 'txt', 'jpg', 'jpeg',
    'png', 'gif', 'nfo', 'log', 'cue', 'db', 'json', 'html', 'htm',
    'torrent', 'sig', 'asc',
    'afpk',    # Apple Fingerprint Key — archive.org metadata artifact
    'ia',      # archive.org internal format
}

_ISO_DATE_RE = re.compile(r'\d{4}-\d{2}-\d{2}')
_DIGITS_UNDERSCORE_RE = re.compile(r'^\d{3,}_')
_YEAR_DASH_RE = re.compile(r'^\d{4}-[a-zA-Z]')
_ABBREV_NUM_RE = re.compile(r'^[A-Z]{2,6}\d')


class NamingExtractor(FeatureExtractor):
    name = "naming"

    def extract(self, record: TorrentRecord) -> dict[str, Any]:
        info = record.info
        files = info.get(b'files', [])

        names: list[str] = []
        max_depth = 0

        if files:
            for f in files:
                parts = [p.decode('utf-8', errors='replace') for p in f.get(b'path', [])]
                names.extend(parts)
                max_depth = max(max_depth, len(parts))
        else:
            top = info.get(b'name', b'').decode('utf-8', errors='replace')
            if top:
                names.append(top)
                max_depth = 1

        top_name = info.get(b'name', b'').decode('utf-8', errors='replace')
        all_text = ' '.join(names).lower()

        codec_tags = sorted(t for t in _CODEC_TAGS if t in all_text)
        quality_tags = sorted(t for t in _QUALITY_TAGS if t in all_text)
        avg_len = round(sum(len(n) for n in names) / len(names), 1) if names else 0.0

        file_count = len(files) if files else (1 if top_name else 0)

        return {
            'separator': _detect_separator(top_name),
            'case_style': _detect_case(top_name),
            'tag_format': _detect_tag_format(top_name),
            'max_depth': max_depth,
            'depth_bucket': _bucket_depth(max_depth),
            'avg_name_length': avg_len,
            'file_count_bucket': _bucket_file_count(file_count),
            'codec_tags': codec_tags,
            'quality_tags': quality_tags,
            'codec_tags_str': '|'.join(codec_tags) or None,
            'quality_tags_str': '|'.join(quality_tags) or None,
            # structural name patterns
            'has_iso_date': bool(_ISO_DATE_RE.search(top_name)),
            'starts_with_digits_underscore': bool(_DIGITS_UNDERSCORE_RE.match(top_name)),
            'starts_with_year_dash': bool(_YEAR_DASH_RE.match(top_name)),
            'starts_with_abbrev': bool(_ABBREV_NUM_RE.match(top_name)),
            # content type inferred from file extensions
            'primary_ext': _primary_content_ext(names),
        }


def _detect_separator(name: str) -> str:
    if not name:
        return 'unknown'
    counts = {
        'dot': name.count('.'),
        'underscore': name.count('_'),
        'dash': name.count('-'),
        'space': name.count(' '),
    }
    max_count = max(counts.values())
    if max_count == 0:
        return 'none'
    winners = [k for k, v in counts.items() if v == max_count]
    return winners[0] if len(winners) == 1 else 'mixed'


def _detect_case(name: str) -> str:
    alpha = [c for c in name if c.isalpha()]
    if not alpha:
        return 'none'
    upper_ratio = sum(1 for c in alpha if c.isupper()) / len(alpha)
    if upper_ratio > 0.9:
        return 'upper'
    if upper_ratio < 0.1:
        return 'lower'
    if name[0].isupper() and upper_ratio < 0.4:
        return 'title'
    return 'mixed'


def _detect_tag_format(name: str) -> str:
    if re.search(r'\[[\w.+\-]+\]', name):
        return 'bracket'
    if re.search(r'\([\w.+\-]+\)', name):
        return 'paren'
    if re.search(r'-[\w]+$', name):
        return 'dash_suffix'
    return 'none'


def _bucket_depth(d: int) -> str:
    if d <= 1:
        return 'single'
    if d <= 3:
        return 'shallow'
    return 'deep'


def _bucket_file_count(n: int) -> str:
    if n <= 1:
        return 'single'
    if n <= 5:
        return 'few'
    if n <= 20:
        return 'medium'
    return 'many'


def _primary_content_ext(names: list[str]) -> str | None:
    counts: Counter = Counter()
    for name in names:
        if '.' in name:
            ext = name.rsplit('.', 1)[-1].lower()
            if ext not in _META_EXTS and 1 <= len(ext) <= 5 and ext.isalpha():
                counts[ext] += 1
    return counts.most_common(1)[0][0] if counts else None
