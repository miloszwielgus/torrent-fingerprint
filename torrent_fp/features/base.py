from abc import ABC, abstractmethod
from typing import Any

from ..parser import TorrentRecord


class FeatureExtractor(ABC):
    name: str

    @abstractmethod
    def extract(self, record: TorrentRecord) -> dict[str, Any]:
        ...
