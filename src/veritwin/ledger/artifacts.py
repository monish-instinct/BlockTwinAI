"""Content-addressed artifact store and canonical JSON (M10).

Canonical JSON (docs/PHASE2_6_DESIGN.md, L-a): keys sorted, no whitespace (separators ``,``
and ``:``), floats rounded to 6 decimal places, UTF-8 bytes with non-ASCII escaped. The REPORT
and INPUTS meta values committed in a plan root are the sha256 digests of these bytes, so the
same report object always yields the same digest, on any machine.

Accepted values: ``dict`` (string or integer keys; integer keys become strings), ``list``,
``tuple``, ``str``, ``int``, ``float``, ``bool``, ``None``, numpy scalars and arrays, ``bytes``
(as ``0x`` hex), dates/timestamps (ISO 8601), ``pathlib.Path`` (as string), dataclasses (as
dicts) and objects with a ``to_dict()`` method. NaN and infinities are rejected (``ValueError``)
because JSON has no representation for them: callers must map them explicitly (e.g. to None).
Sets are rejected because they have no order.

The store keeps each blob once at ``<root>/<first two hex chars>/<sha256 hex>``; writes are
atomic (temporary file + rename) and idempotent.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FLOAT_DECIMALS = 6
"""Decimal places kept for floats in canonical JSON."""

_HEX = set("0123456789abcdef")


def _canon_float(x: float) -> float:
    if not math.isfinite(x):
        raise ValueError(f"canonical JSON cannot hold non-finite float {x!r}")
    r = round(x, FLOAT_DECIMALS)
    return 0.0 if r == 0 else r  # fold -0.0 into 0.0


def _canon_key(k: Any) -> str:
    if isinstance(k, str):
        return k
    if isinstance(k, bool):
        raise TypeError("canonical JSON does not accept boolean dict keys")
    if isinstance(k, int | np.integer):
        return str(int(k))
    raise TypeError(f"canonical JSON dict keys must be str or int, got {type(k).__name__}")


def canonicalize(obj: Any) -> Any:
    """Convert ``obj`` to plain JSON types with floats rounded (see module docstring)."""
    if obj is None or isinstance(obj, str | bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, int | np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        return _canon_float(float(obj))
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            ck = _canon_key(k)
            if ck in out:
                raise ValueError(f"duplicate key {ck!r} after key canonicalisation")
            out[ck] = canonicalize(v)
        return out
    if isinstance(obj, list | tuple):
        return [canonicalize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [canonicalize(v) for v in obj.tolist()]
    if isinstance(obj, bytes | bytearray | memoryview):
        return "0x" + bytes(obj).hex()
    if isinstance(obj, pd.Timestamp | _dt.datetime | _dt.date | _dt.time):
        return obj.isoformat()
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, set | frozenset):
        raise TypeError("canonical JSON does not accept sets (no defined order)")
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        to_dict = getattr(obj, "to_dict", None)
        if callable(to_dict):
            return canonicalize(to_dict())
        return canonicalize({f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)})
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        return canonicalize(to_dict())
    raise TypeError(f"canonical JSON cannot encode {type(obj).__name__}")


def canonical_json(obj: Any) -> bytes:
    """Canonical JSON bytes of ``obj``: sorted keys, no spaces, floats rounded to 6 dp."""
    text = json.dumps(
        canonicalize(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return text.encode("ascii")


def sha256_hex(data: bytes) -> str:
    """Lowercase hex sha256 digest of ``data`` (64 chars, no prefix)."""
    return hashlib.sha256(bytes(data)).hexdigest()


def json_sha256(obj: Any) -> str:
    """sha256 hex of ``canonical_json(obj)`` (the REPORT / INPUTS meta values)."""
    return sha256_hex(canonical_json(obj))


def normalise_digest(digest: str | bytes) -> str:
    """Lowercase 64-char hex from hex (``0x`` optional, any case) or 32 raw bytes."""
    if isinstance(digest, bytes | bytearray | memoryview):
        raw = bytes(digest)
        if len(raw) != 32:
            raise ValueError(f"a sha256 digest has 32 bytes, got {len(raw)}")
        return raw.hex()
    s = digest.lower()
    s = s.removeprefix("0x")
    if len(s) != 64 or not set(s) <= _HEX:
        raise ValueError(f"not a sha256 hex digest: {digest!r}")
    return s


class ArtifactStore:
    """Content-addressed blob store keyed by sha256 hex.

    ``put_bytes``/``put_json`` return the digest (64 lowercase hex chars). ``get`` returns the
    bytes and, by default, re-checks them against the address, raising ``ValueError`` when the
    stored file was altered. ``verify`` reports integrity without raising.
    """

    def __init__(self, root: str | Path = "artifacts/") -> None:
        self.root = Path(root)

    # -- paths --
    def path(self, digest: str | bytes) -> Path:
        """Filesystem path of a blob (whether or not it exists)."""
        d = normalise_digest(digest)
        return self.root / d[:2] / d

    def __contains__(self, digest: object) -> bool:
        try:
            return self.path(digest).is_file()  # type: ignore[arg-type]
        except (TypeError, ValueError, AttributeError):
            return False

    def has(self, digest: str | bytes) -> bool:
        return digest in self

    def __iter__(self) -> Iterator[str]:
        """Digests of all stored blobs (sorted)."""
        if not self.root.is_dir():
            return iter(())
        found = sorted(
            p.name
            for p in self.root.glob("??/*")
            if p.is_file() and len(p.name) == 64 and p.parent.name == p.name[:2]
        )
        return iter(found)

    # -- writes --
    def put_bytes(self, data: bytes) -> str:
        """Store ``data`` and return its sha256 hex. Re-putting the same bytes is a no-op;
        a corrupted existing copy is replaced."""
        blob = bytes(data)
        digest = sha256_hex(blob)
        target = self.path(digest)
        if target.is_file() and sha256_hex(target.read_bytes()) == digest:
            return digest
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=target.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(blob)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, target)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return digest

    def put_json(self, obj: Any) -> str:
        """Store ``canonical_json(obj)`` and return its sha256 hex."""
        return self.put_bytes(canonical_json(obj))

    # -- reads --
    def get(self, digest: str | bytes, *, check: bool = True) -> bytes:
        """Bytes stored under ``digest``. ``KeyError`` if absent; ``ValueError`` if ``check``
        and the content no longer hashes to its address."""
        p = self.path(digest)
        if not p.is_file():
            raise KeyError(f"artifact {normalise_digest(digest)} not in store {self.root}")
        data = p.read_bytes()
        if check and sha256_hex(data) != normalise_digest(digest):
            raise ValueError(f"artifact {normalise_digest(digest)} is corrupted")
        return data

    def get_json(self, digest: str | bytes) -> Any:
        """Parsed JSON stored under ``digest`` (integrity-checked)."""
        return json.loads(self.get(digest).decode("utf-8"))

    def verify(self, digest: str | bytes) -> bool:
        """True when the blob exists and its bytes hash to ``digest``."""
        try:
            self.get(digest, check=True)
        except (KeyError, ValueError):
            return False
        return True
