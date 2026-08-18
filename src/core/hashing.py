from __future__ import annotations

import hashlib


def sha256_bytes(data: bytes) -> str:
    """Return the canonical SHA-256 hex digest for byte content."""
    return hashlib.sha256(data).hexdigest()
