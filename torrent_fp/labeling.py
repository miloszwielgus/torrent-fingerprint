import time
from pathlib import Path

try:
    import internetarchive as ia
    _IA_AVAILABLE = True
except ImportError:
    _IA_AVAILABLE = False

from .parser import parse_torrent


def _require_ia() -> None:
    if not _IA_AVAILABLE:
        raise ImportError("internetarchive not installed — run: pip install internetarchive")


def discover_uploaders(
    query: str,
    min_items: int = 5,
    scan_limit: int = 500,
) -> list[tuple[str, int]]:
    """
    Scan up to scan_limit items matching query, return uploaders with >= min_items items.
    Sorted by item count descending.
    """
    _require_ia()
    from collections import Counter

    counts: Counter = Counter()
    results = ia.search_items(
        query,
        fields=['identifier', 'uploader'],
        params={'rows': scan_limit},
    )
    for item in results:
        uploader = item.get('uploader')
        if uploader:
            counts[uploader] += 1

    return [(u, c) for u, c in counts.most_common() if c >= min_items]


def fetch_uploader_torrents(
    uploader: str,
    out_dir: Path,
    limit: int = 20,
    delay: float = 0.5,
) -> list[Path]:
    """
    Download up to limit Archive BitTorrent files for an uploader into out_dir/<uploader>/.
    Returns paths of saved files.
    """
    _require_ia()

    dest = out_dir / uploader
    dest.mkdir(parents=True, exist_ok=True)

    results = ia.search_items(
        f'uploader:{uploader} format:"Archive BitTorrent"',
        fields=['identifier'],
        params={'rows': limit},
    )

    saved: list[Path] = []
    for item_meta in results:
        if len(saved) >= limit:
            break
        identifier = item_meta.get('identifier')
        if not identifier:
            continue
        try:
            item = ia.get_item(identifier)
            torrent_files = list(item.get_files(formats=['Archive BitTorrent']))
            if not torrent_files:
                continue
            tf = torrent_files[0]
            tf.download(destdir=str(dest), verbose=False, no_change=True)
            path = dest / tf.name
            if path.exists():
                saved.append(path)
            time.sleep(delay)
        except Exception:
            continue

    return saved


def build_labels(torrents_dir: Path) -> dict[str, str]:
    """
    Walk a directory where each subdirectory name is the uploader label.
    Returns {info_hash: uploader_label}.
    """
    labels: dict[str, str] = {}
    for subdir in sorted(torrents_dir.iterdir()):
        if not subdir.is_dir():
            continue
        label = subdir.name
        for torrent_path in subdir.glob('*.torrent'):
            try:
                record = parse_torrent(torrent_path)
                labels[record.info_hash] = label
            except Exception:
                continue
    return labels
