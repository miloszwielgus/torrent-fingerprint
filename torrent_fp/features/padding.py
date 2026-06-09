import re
from typing import Any

from .base import FeatureExtractor
from ..parser import TorrentRecord

_PAD_DIRS = {b'.pad', b'_pad', b'.padding', b'_padding'}


class PaddingExtractor(FeatureExtractor):
    name = "padding"

    def extract(self, record: TorrentRecord) -> dict[str, Any]:
        info = record.info
        files = info.get(b'files', [])

        if not files:
            return {
                'has_padding': False,
                'padding_dir': None,
                'padding_naming': None,
                'padding_count': 0,
                'padding_ratio': 0.0,
                'has_v2_padding': False,
            }

        padding_files = []
        pad_dir: str | None = None

        for f in files:
            path_parts = f.get(b'path', [])
            attr = f.get(b'attr', b'')

            is_v2_pad = isinstance(attr, bytes) and b'p' in attr
            is_v1_pad = len(path_parts) >= 1 and path_parts[0] in _PAD_DIRS

            if is_v1_pad or is_v2_pad:
                padding_files.append(f)
                if is_v1_pad and pad_dir is None:
                    pad_dir = path_parts[0].decode('utf-8', errors='replace')

        pad_count = len(padding_files)
        total = len(files)

        naming: str | None = None
        for pf in padding_files:
            parts = pf.get(b'path', [])
            sample = parts[-1] if parts else b''
            if sample:
                s = sample.decode('utf-8', errors='replace')
                if re.match(r'^\d+$', s):
                    naming = 'numeric'
                elif re.match(r'^[0-9a-fA-F]+$', s):
                    naming = 'hex'
                elif re.match(r'^_+$', s):
                    naming = 'underscores'
                else:
                    naming = 'other'
                break

        has_v2 = any(isinstance(f.get(b'attr', b''), bytes) and b'p' in f.get(b'attr', b'') for f in files)

        return {
            'has_padding': pad_count > 0,
            'padding_dir': pad_dir,
            'padding_naming': naming,
            'padding_count': pad_count,
            'padding_ratio': round(pad_count / total, 4) if total > 0 else 0.0,
            'has_v2_padding': has_v2,
        }
