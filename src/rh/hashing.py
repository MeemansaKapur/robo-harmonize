"""Content hashing helpers. Everything that identifies a snapshot goes through here."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, no NaN."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json(obj).encode())


# Modules whose code can change the bytes of a snapshot. Reporting, the release gate, the
# CLI and the corruption harness are deliberately excluded: changing them must not change
# snapshot identity.
BUILD_MODULES = ("adapters", "canonical", "validators", "config.py", "fetch.py", "hashing.py",
                 "metrics.py", "pipeline.py", "quat.py", "registry.py", "snapshot.py", "video.py")


def code_hash(root: str | Path) -> str:
    """Hash of the build code + dependency lock.

    Used instead of the git SHA in the snapshot id so that documentation-only commits
    do not change snapshot identity, and so a build works outside a git checkout.
    """
    root = Path(root)
    pkg = root / "src" / "rh"
    files = sorted(
        [p for m in BUILD_MODULES for p in ([pkg / m] if m.endswith(".py") else (pkg / m).rglob("*.py"))]
        + [p for p in (root / "uv.lock",) if p.exists()]
    )
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(root).as_posix().encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()
