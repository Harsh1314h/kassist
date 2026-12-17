"""Original uploaded files, stored on disk by content hash.

Why keep them: the ingestion queue is durable only if the bytes survive a restart — a
document recorded as QUEUED with nothing to process is a lost upload. The originals also
make re-indexing possible after a parser or chunker upgrade without asking anyone to
upload again, and they are what a backup restores the vector index from.

Content addressing (`ab/abcdef…`, the SHA-256 the registry already stores) gives
de-duplication for free and makes the key safe to turn into a path: only 64 lowercase
hex characters are accepted, so a key can never climb out of the root folder.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

_KEY = re.compile(r"^[0-9a-f]{64}$")


class BlobStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        if not _KEY.fullmatch(key):
            raise ValueError("blob key must be a lowercase SHA-256 hex digest")
        return self.root / key[:2] / key

    def put(self, key: str, data: bytes) -> None:
        """Atomic: a crash mid-write leaves a temp file, never a truncated blob."""
        path = self._path(key)
        if path.exists():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".upload-")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def get(self, key: str) -> bytes | None:
        path = self._path(key)
        return path.read_bytes() if path.exists() else None

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)

    def exists(self, key: str) -> bool:
        return self._path(key).exists()
