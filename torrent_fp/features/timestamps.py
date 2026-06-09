from datetime import datetime, timezone
from typing import Any

from .base import FeatureExtractor
from ..parser import TorrentRecord


class TimestampExtractor(FeatureExtractor):
    name = "timestamps"

    def extract(self, record: TorrentRecord) -> dict[str, Any]:
        creation_ts = record.raw.get(b'creation date')

        if creation_ts is None:
            return {
                'has_creation_date': False,
                'creation_hour_utc': None,
                'creation_dow_utc': None,
                'creation_year': None,
                'creation_month': None,
            }

        try:
            dt = datetime.fromtimestamp(int(creation_ts), tz=timezone.utc)
            return {
                'has_creation_date': True,
                'creation_hour_utc': dt.hour,
                'creation_dow_utc': dt.weekday(),
                'creation_year': dt.year,
                'creation_month': dt.month,
            }
        except (ValueError, OSError, OverflowError):
            return {
                'has_creation_date': False,
                'creation_hour_utc': None,
                'creation_dow_utc': None,
                'creation_year': None,
                'creation_month': None,
            }
