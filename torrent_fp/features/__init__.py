from .toolchain import ToolchainExtractor
from .pieces import PiecesExtractor
from .padding import PaddingExtractor
from .announce import AnnounceExtractor
from .naming import NamingExtractor
from .timestamps import TimestampExtractor
from ..parser import TorrentRecord

_EXTRACTORS = [
    ToolchainExtractor(),
    PiecesExtractor(),
    PaddingExtractor(),
    AnnounceExtractor(),
    NamingExtractor(),
    TimestampExtractor(),
]


def extract_all(record: TorrentRecord) -> dict:
    features: dict = {}
    for extractor in _EXTRACTORS:
        features.update(extractor.extract(record))
    return features
