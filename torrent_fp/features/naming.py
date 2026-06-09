import re
from typing import Any

from .base import FeatureExtractor
from ..parser import TorrentRecord

_CODEC_TAGS = {'x264', 'x265', 'h264', 'h265', 'hevc', 'avc', 'xvid', 'divx', 'av1', 'vp9'}
_QUALITY_TAGS = {
    'web-dl', 'webrip', 'bluray', 'bdrip', 'brrip', 'hdtv', 'dvdrip',
    '1080p', '720p', '480p', '2160p', '4k', 'uhd', 'hdr', 'remux',
    'dts', 'aac', 'ac3', 'flac', 'atmos',
}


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

        return {
            'separator': _detect_separator(top_name),
            'case_style': _detect_case(top_name),
            'tag_format': _detect_tag_format(top_name),
            'max_depth': max_depth,
            'avg_name_length': avg_len,
            'codec_tags': codec_tags,
            'quality_tags': quality_tags,
            'codec_tags_str': '|'.join(codec_tags) or None,
            'quality_tags_str': '|'.join(quality_tags) or None,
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
    dominant = max(counts, key=counts.get)
    return dominant if counts[dominant] > 0 else 'none'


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
