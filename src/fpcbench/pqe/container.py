"""Byte layout of a PQE payload.

``b"FPCB" | u8 format | u32 header_len | header JSON | body``

The header records shape, dtype, the absolute bound (as float.hex) and the
pipeline's config hash, so a payload cannot be decoded by a different pipeline.
The body is the lossless-compressed section container:
``u32 n | (u16 name_len | name | u64 len | bytes)*``.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass

import numpy as np

MAGIC = b"FPCB"
FORMAT_VERSION = 1


@dataclass(frozen=True)
class Header:
    shape: tuple[int, ...]
    dtype: np.dtype
    eb_abs: float
    config_hash: str


def pack_header(h: Header) -> bytes:
    meta = json.dumps(
        {
            "shape": list(h.shape),
            "dtype": np.dtype(h.dtype).str,
            "eb_abs": float(h.eb_abs).hex(),
            "config_hash": h.config_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return MAGIC + struct.pack("<BI", FORMAT_VERSION, len(meta)) + meta


def unpack_header(payload: bytes) -> tuple[Header, int]:
    if payload[:4] != MAGIC:
        raise ValueError("not an fpcbench PQE payload")
    fmt, n = struct.unpack_from("<BI", payload, 4)
    if fmt != FORMAT_VERSION:
        raise ValueError(f"unsupported payload format {fmt}")
    start = 4 + 5
    meta = json.loads(payload[start : start + n])
    h = Header(
        shape=tuple(meta["shape"]),
        dtype=np.dtype(meta["dtype"]),
        eb_abs=float.fromhex(meta["eb_abs"]),
        config_hash=meta["config_hash"],
    )
    return h, start + n


def pack_sections(sections: dict[str, bytes]) -> bytes:
    parts = [struct.pack("<I", len(sections))]
    for name in sorted(sections):
        nb = name.encode()
        data = sections[name]
        parts.append(struct.pack("<H", len(nb)) + nb + struct.pack("<Q", len(data)))
        parts.append(bytes(data))
    return b"".join(parts)


def unpack_sections(data: bytes) -> dict[str, bytes]:
    (n,) = struct.unpack_from("<I", data, 0)
    off = 4
    out: dict[str, bytes] = {}
    for _ in range(n):
        (ln,) = struct.unpack_from("<H", data, off)
        off += 2
        name = data[off : off + ln].decode()
        off += ln
        (sz,) = struct.unpack_from("<Q", data, off)
        off += 8
        out[name] = bytes(data[off : off + sz])
        off += sz
    if off != len(data):
        raise ValueError("trailing bytes in section container")
    return out
