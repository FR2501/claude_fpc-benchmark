"""Canonical hashing of configs, arrays and files.

Config identity is SHA-256 over canonical JSON: keys sorted, no whitespace,
UTF-8, and floats encoded as ``{"__float__": float.hex(v)}`` so that ``1e-3``
hashes identically on every machine and a float can never collide with a
string or an int.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

_CHUNK = 1 << 20


def _canonicalize(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return {"__float__": float(obj).hex()}
    if isinstance(obj, Mapping):
        out = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"config keys must be str, got {type(k).__name__}")
            out[k] = _canonicalize(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_canonicalize(v) for v in obj]
    if isinstance(obj, np.dtype):
        return np.dtype(obj).str
    raise TypeError(f"cannot canonicalize {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    """Deterministic JSON text for hashing."""
    return json.dumps(
        _canonicalize(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def readable_json(obj: Any) -> str:
    """Sorted, human-readable JSON (plain floats). Stored next to the hash; not hashed."""

    def default(o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.dtype):
            return o.str
        raise TypeError(type(o).__name__)

    def fix(o: Any) -> Any:  # JSON has no inf/nan; keep them readable
        if isinstance(o, float) and not math.isfinite(o):
            return repr(o)
        if isinstance(o, Mapping):
            return {k: fix(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [fix(v) for v in o]
        return o

    return json.dumps(fix(obj), sort_keys=True, indent=None, default=default)


def sha256_bytes(data: bytes | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def config_hash(obj: Any) -> str:
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(x: np.ndarray) -> str:
    """Hash of the array *content*: C order, little-endian, plus dtype kind/size and shape.

    Re-saving a file changes its file hash but not this one.
    """
    le = x.astype(x.dtype.newbyteorder("<"), copy=False)
    le = np.ascontiguousarray(le)
    h = hashlib.sha256()
    h.update(canonical_json({"dtype": le.dtype.str, "shape": list(x.shape)}).encode())
    h.update(memoryview(le).cast("B"))
    return h.hexdigest()
