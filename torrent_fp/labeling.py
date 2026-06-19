import re
import time
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import Request, urlopen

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


# ── real-world distro corpus ────────────────────────────────────────────────
#
# Each Linux distribution publishes its own .torrent files from its own
# infrastructure: distinct creation tools, key orderings, tracker sets, piece
# sizes and naming conventions.  That makes the project name a *perfect* ground
# truth label for uploader/packager fingerprinting — and, unlike archive.org,
# the toolchain features actually vary across labels.  These are publicly
# distributed, legal, and the canonical "legitimate BitTorrent" use case.

DISTRO_LISTINGS: dict[str, list[str]] = {
    'debian': [
        'https://cdimage.debian.org/debian-cd/current/amd64/bt-cd/',
        'https://cdimage.debian.org/debian-cd/current/amd64/bt-dvd/',
        'https://cdimage.debian.org/debian-cd/current/arm64/bt-cd/',
        'https://cdimage.debian.org/debian-cd/current-live/amd64/bt-hybrid/',
    ],
    'ubuntu': [
        'https://releases.ubuntu.com/24.04/',
        'https://releases.ubuntu.com/22.04/',
        'https://releases.ubuntu.com/20.04/',
    ],
    'kali': [
        'https://kali.download/base-images/current/',
    ],
    'fedora': [
        'https://torrent.fedoraproject.org/torrents/',
    ],
    'qubes': [
        'https://mirrors.dotsrc.org/qubes/iso/',
    ],
    # Two independent RHEL clones — a deliberately hard pair to separate.
    'almalinux': [
        'https://mirror.rackspace.com/almalinux/8/isos/x86_64/',
        'https://mirror.rackspace.com/almalinux/9/isos/x86_64/',
        'https://mirror.rackspace.com/almalinux/10/isos/x86_64/',
    ],
    'rocky': [
        'https://download.rockylinux.org/pub/rocky/8/isos/x86_64/',
        'https://download.rockylinux.org/pub/rocky/9/isos/x86_64/',
        'https://download.rockylinux.org/pub/rocky/10/isos/x86_64/',
    ],
}

_HREF_RE = re.compile(r'href="([^"]+\.torrent)"', re.IGNORECASE)
_UA = 'torrent-fp/0.1 (DFIR research; metadata only)'


def _http_get(url: str, timeout: float = 30.0) -> bytes:
    req = Request(url, headers={'User-Agent': _UA})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def list_distro_torrent_urls(listing_urls: list[str]) -> list[str]:
    """Scrape directory-listing pages for .torrent links, de-duplicated."""
    found: list[str] = []
    seen: set[str] = set()
    for listing in listing_urls:
        try:
            html = _http_get(listing).decode('utf-8', errors='replace')
        except Exception:
            continue
        for href in _HREF_RE.findall(html):
            url = urljoin(listing, href)
            if url not in seen:
                seen.add(url)
                found.append(url)
    return found


def fetch_distro_torrents(
    project: str,
    listing_urls: list[str],
    out_dir: Path,
    limit: int = 15,
    delay: float = 0.3,
) -> list[Path]:
    """
    Download up to `limit` .torrent files for a distro into out_dir/<project>/.
    Returns paths of saved files.  Only metadata (.torrent) is fetched — never
    the ISO payloads themselves.
    """
    dest = out_dir / project
    dest.mkdir(parents=True, exist_ok=True)

    urls = list_distro_torrent_urls(listing_urls)
    saved: list[Path] = []
    for url in urls:
        if len(saved) >= limit:
            break
        name = url.rsplit('/', 1)[-1]
        path = dest / name
        if not path.exists():
            try:
                path.write_bytes(_http_get(url))
                time.sleep(delay)
            except Exception:
                continue
        saved.append(path)
    return saved


# ── release-group corpus (nyaa.si) ──────────────────────────────────────────
#
# A real-world corpus with full .torrent metadata AND a meaningful packager
# label. Each release group is a distinct submitter whose torrents carry its
# own toolchain, tracker set, key ordering and naming convention — exactly the
# uploader-fingerprinting scenario. The submitter name is the ground-truth
# label. Only .torrent metadata is fetched — never the media payloads.

NYAA_GROUPS: list[str] = [
    # deliberately includes stylistically overlapping groups (several sub groups,
    # dub groups, encode/raw groups) — a hard, real, re-indexed corpus.
    'subsplease',     # automated WEB-DL pipeline
    'Erai-raws',      # WEB-DL, multi-sub batches
    'Judas',          # HEVC x265 dual-audio encodes
    'Tsundere-Raws',  # WEB encodes
    'LostYears',      # BDRip HEVC encodes
    'smol',           # DVD/BD ISO raws
    'Commie',         # fansub group
    'Kaleido-subs',   # fansub group
    'NanDesuKa',      # multi-source releases
    'Yameii',         # English dub releases
    'AnimeRG',        # general encode group
]

_VIEW_RE = re.compile(r'nyaa\.si/view/(\d+)')


def fetch_nyaa_torrents(
    group: str,
    out_dir: Path,
    limit: int = 20,
    delay: float = 0.3,
) -> list[Path]:
    """
    Download up to `limit` .torrent files submitted by `group` into
    out_dir/<group>/, via the per-submitter RSS feed.  Returns saved paths.
    """
    dest = out_dir / group
    dest.mkdir(parents=True, exist_ok=True)

    try:
        rss = _http_get(f'https://nyaa.si/?page=rss&u={group}').decode('utf-8', errors='replace')
    except Exception:
        return []

    ids: list[str] = []
    seen: set[str] = set()
    for tid in _VIEW_RE.findall(rss):
        if tid not in seen:
            seen.add(tid)
            ids.append(tid)

    saved: list[Path] = []
    for tid in ids[:limit]:
        path = dest / f'{tid}.torrent'
        if not path.exists():
            try:
                path.write_bytes(_http_get(f'https://nyaa.si/download/{tid}.torrent'))
                time.sleep(delay)
            except Exception:
                continue
        saved.append(path)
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
