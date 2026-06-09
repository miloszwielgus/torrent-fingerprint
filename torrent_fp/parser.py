import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class TorrentRecord:
    path: str
    info_hash: str
    raw: dict

    @property
    def info(self) -> dict:
        return self.raw.get(b'info', {})

    @property
    def name(self) -> str:
        return self.info.get(b'name', b'').decode('utf-8', errors='replace')


def _decode(data: bytes, pos: int) -> tuple[Any, int]:
    ch = data[pos: pos + 1]
    if ch == b'i':
        end = data.index(b'e', pos + 1)
        return int(data[pos + 1: end]), end + 1
    elif ch == b'l':
        pos += 1
        result: list = []
        while data[pos: pos + 1] != b'e':
            val, pos = _decode(data, pos)
            result.append(val)
        return result, pos + 1
    elif ch == b'd':
        pos += 1
        result: dict = {}  # insertion order preserved (Python 3.7+)
        while data[pos: pos + 1] != b'e':
            key, pos = _decode(data, pos)
            val, pos = _decode(data, pos)
            result[key] = val
        return result, pos + 1
    else:
        colon = data.index(b':', pos)
        length = int(data[pos: colon])
        start = colon + 1
        return data[start: start + length], start + length


def _bencode(v: Any) -> bytes:
    if isinstance(v, bytes):
        return str(len(v)).encode() + b':' + v
    if isinstance(v, bool):
        return b'i' + str(int(v)).encode() + b'e'
    if isinstance(v, int):
        return b'i' + str(v).encode() + b'e'
    if isinstance(v, list):
        return b'l' + b''.join(_bencode(x) for x in v) + b'e'
    if isinstance(v, dict):
        parts = [b'd']
        for k in sorted(v.keys()):
            parts.append(_bencode(k))
            parts.append(_bencode(v[k]))
        parts.append(b'e')
        return b''.join(parts)
    raise TypeError(f'Cannot bencode {type(v)}')


def _raw_info_bytes(data: bytes) -> bytes | None:
    """Extract the exact bytes of the info value from the file for hashing."""
    marker = b'4:info'
    pos = data.find(marker)
    if pos < 0:
        return None
    start = pos + len(marker)
    _, end = _decode(data, start)
    return data[start:end]


def parse_torrent(path: str | Path) -> TorrentRecord:
    data = Path(path).read_bytes()
    raw, _ = _decode(data, 0)

    info_bytes = _raw_info_bytes(data)
    if info_bytes is None:
        info_bytes = _bencode(raw.get(b'info', {}))

    info_hash = hashlib.sha1(info_bytes).hexdigest()
    return TorrentRecord(path=str(path), info_hash=info_hash, raw=raw)


def make_test_torrent(overrides: dict | None = None) -> bytes:
    """Build a minimal valid bencode torrent — used in tests."""
    base: dict = {
        b'announce': b'udp://tracker.example.com:6969/announce',
        b'created by': b'mktorrent/1.1',
        b'creation date': 1700000000,
        b'info': {
            b'name': b'Test.File.2023.1080p',
            b'piece length': 524288,
            b'pieces': b'\x00' * 20,
            b'length': 500000,
        },
    }
    if overrides:
        base.update(overrides)
        for k in [k for k, v in list(base.items()) if v is None]:
            del base[k]
    return _bencode(base)
