from urllib.parse import urlparse
from typing import Any

from .base import FeatureExtractor
from ..parser import TorrentRecord


class AnnounceExtractor(FeatureExtractor):
    name = "announce"

    def extract(self, record: TorrentRecord) -> dict[str, Any]:
        raw = record.raw
        trackers: set[str] = set()
        domains: set[str] = set()
        schemes: set[str] = set()
        tiers: list[list[str]] = []

        def _add(url: str) -> None:
            url = url.strip()
            if not url:
                return
            trackers.add(url)
            parsed = urlparse(url)
            if parsed.netloc:
                domains.add(parsed.netloc)
            if parsed.scheme:
                schemes.add(parsed.scheme)

        announce = raw.get(b'announce', b'').decode('utf-8', errors='replace')
        _add(announce)

        for tier in raw.get(b'announce-list', []):
            tier_urls = []
            for url_bytes in tier:
                url = url_bytes.decode('utf-8', errors='replace')
                _add(url)
                if url.strip():
                    tier_urls.append(url.strip())
            if tier_urls:
                tiers.append(tier_urls)

        has_announce_list = bool(raw.get(b'announce-list'))

        return {
            'tracker_count': len(trackers),
            'tier_count': len(tiers) if tiers else (1 if announce.strip() else 0),
            'has_announce_list': has_announce_list,
            'single_tracker': len(trackers) == 1,
            'tracker_domains': sorted(domains),
            'tracker_domains_str': '|'.join(sorted(domains)),
            'url_schemes': sorted(schemes),
            'url_schemes_str': '|'.join(sorted(schemes)),
        }
