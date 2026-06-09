import re
from typing import Any

from .base import FeatureExtractor
from ..parser import TorrentRecord

_VERSION_RE = re.compile(r'[\s/\\-][\d]+(?:[._][\d]+)*(?:\s|$)')
_BUILD_RE = re.compile(r'\s*\([^)]*\)')


def _normalize_tool(raw: str) -> str:
    s = _VERSION_RE.sub('', raw)
    s = _BUILD_RE.sub('', s)
    return s.strip()


class ToolchainExtractor(FeatureExtractor):
    name = "toolchain"

    def extract(self, record: TorrentRecord) -> dict[str, Any]:
        raw = record.raw
        info = record.info

        created_by_raw = raw.get(b'created by', b'').decode('utf-8', errors='replace').strip()
        created_by_tool = _normalize_tool(created_by_raw) or None

        top_keys = '|'.join(k.decode('utf-8', errors='replace') for k in raw.keys())
        info_keys = '|'.join(k.decode('utf-8', errors='replace') for k in info.keys())

        return {
            'created_by_raw': created_by_raw or None,
            'created_by_tool': created_by_tool,
            'has_comment': b'comment' in raw,
            'has_publisher': b'publisher' in raw,
            'has_publisher_url': b'publisher-url' in raw,
            'has_source': b'source' in info or b'source' in raw,
            'has_encoding': b'encoding' in raw,
            'encoding_value': raw.get(b'encoding', b'').decode('utf-8', errors='replace') or None,
            'top_key_order': top_keys,
            'info_key_order': info_keys,
            'is_private': bool(info.get(b'private', 0)),
        }
