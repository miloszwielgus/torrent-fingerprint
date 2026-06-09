import math
from typing import Any

from .base import FeatureExtractor
from ..parser import TorrentRecord


class PiecesExtractor(FeatureExtractor):
    name = "pieces"

    def extract(self, record: TorrentRecord) -> dict[str, Any]:
        info = record.info
        piece_length = info.get(b'piece length', 0)

        files = info.get(b'files')
        if files:
            total_size = sum(f.get(b'length', 0) for f in files)
        else:
            total_size = info.get(b'length', 0)

        is_pow2 = piece_length > 0 and (piece_length & (piece_length - 1)) == 0
        log2_val = int(math.log2(piece_length)) if is_pow2 and piece_length > 0 else None

        pieces_data = info.get(b'pieces', b'')
        piece_count = len(pieces_data) // 20 if pieces_data else 0

        size_ratio = round(piece_length / total_size, 6) if total_size > 0 and piece_length > 0 else None

        return {
            'piece_length': piece_length,
            'piece_length_log2': log2_val,
            'is_piece_length_pow2': is_pow2,
            'piece_count': piece_count,
            'total_size': total_size,
            'piece_size_ratio': size_ratio,
        }
