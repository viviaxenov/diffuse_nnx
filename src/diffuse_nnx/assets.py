"""Utilities for securely loading explicit local model assets."""

from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a local file."""

    path = Path(path).expanduser().resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_local_file(
    path: str | Path,
    *,
    expected_sha256: str,
    description: str,
) -> Path:
    """Resolve a local file and reject it unless its trusted digest matches."""

    if (
        not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in expected_sha256)
    ):
        raise ValueError(f"{description} expected_sha256 must be 64 hexadecimal characters")
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{description} is missing: {path}")
    actual = sha256_file(path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"{description} SHA-256 mismatch: expected {expected_sha256.lower()}, "
            f"got {actual}"
        )
    return path
