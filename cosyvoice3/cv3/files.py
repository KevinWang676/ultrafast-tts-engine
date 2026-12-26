"""Files of the caches.  Whoever reads one finds it complete or not at all: it is written under another name first, and
its checksum stands in front, because after a power failure a file can be there without its content."""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path


def read(path: Path) -> bytes | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return data[32:] if hashlib.sha256(data[32:]).digest() == data[:32] else None


def write(path: Path, content: bytes) -> None:
    """Raises OSError if that is impossible, for example because the disk is full."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(temporary, "wb") as f:
            f.write(hashlib.sha256(content).digest())
            f.write(content)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
