"""ctypes binding for libbsc (https://github.com/IlyaGrebnov/libbsc).

Found via ``$FPCBENCH_LIBBSC`` (path to the shared library), then the
checkout-local build from ``scripts/build-libbsc.sh`` (``.local/libbsc``),
then the system library path.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from functools import lru_cache
from pathlib import Path

from fpcbench.hashing import sha256_file

HEADER_SIZE = 28
FEATURE_NONE = 0  # single-threaded, no fast mode, no large pages, no CUDA
SORTERS = {"bwt": 1, "st3": 3, "st4": 4, "st5": 5, "st6": 6, "st7": 7, "st8": 8}
CODERS = {"qlfc_static": 1, "qlfc_adaptive": 2, "qlfc_fast": 3}


def candidates() -> list[str]:
    out = []
    env = os.environ.get("FPCBENCH_LIBBSC")
    if env:
        out.append(env)
    local = Path(__file__).resolve().parents[3] / ".local" / "libbsc" / "lib"
    out += [str(p) for p in sorted(local.glob("libbsc*.so*"))] if local.is_dir() else []
    sys_lib = ctypes.util.find_library("bsc")
    if sys_lib:
        out.append(sys_lib)
    return out


@lru_cache(maxsize=1)
def load() -> ctypes.CDLL:
    errors = []
    for c in candidates():
        try:
            lib = ctypes.CDLL(c)
        except OSError as e:
            errors.append(f"{c}: {e}")
            continue
        lib.bsc_version.restype = ctypes.c_char_p
        lib.bsc_init.argtypes = [ctypes.c_int]
        lib.bsc_compress.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.bsc_block_info.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                       ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        lib.bsc_decompress.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        rc = lib.bsc_init(FEATURE_NONE)
        if rc != 0:
            raise RuntimeError(f"bsc_init failed: {rc}")
        lib._fpcbench_path = c  # type: ignore[attr-defined]
        return lib
    raise ImportError(
        "libbsc not found. Build it with scripts/build-libbsc.sh, or set FPCBENCH_LIBBSC to libbsc.so"
        + (f" (tried: {'; '.join(errors)})" if errors else "")
    )


def available() -> bool:
    try:
        load()
    except ImportError:
        return False
    return True


def compress(lib, data: bytes, lzp_hash_bits: int, lzp_min_len: int, sorter: str, coder: str) -> bytes:
    n = len(data)
    out = ctypes.create_string_buffer(n + HEADER_SIZE)
    r = lib.bsc_compress(data, out, n, lzp_hash_bits, lzp_min_len, SORTERS[sorter], CODERS[coder], FEATURE_NONE)
    if r < 0:
        raise RuntimeError(f"bsc_compress failed: {r}")
    return out.raw[:r]


def decompress(lib, block: bytes) -> bytes:
    bsize, dsize = ctypes.c_int(), ctypes.c_int()
    r = lib.bsc_block_info(block, HEADER_SIZE, ctypes.byref(bsize), ctypes.byref(dsize), FEATURE_NONE)
    if r != 0 or bsize.value != len(block):
        raise ValueError(f"corrupt bsc block (info {r}, size {bsize.value} vs {len(block)})")
    out = ctypes.create_string_buffer(max(dsize.value, 1))
    r = lib.bsc_decompress(block, len(block), out, dsize.value, FEATURE_NONE)
    if r != 0:
        raise RuntimeError(f"bsc_decompress failed: {r}")
    return out.raw[: dsize.value]


def versions(lib) -> dict[str, str]:
    path = lib._fpcbench_path
    v = {"libbsc": lib.bsc_version().decode()}
    p = Path(path)
    if p.is_file():
        v["libbsc_sha256"] = sha256_file(p)
        commit = p.parent.parent / "COMMIT"
        if commit.is_file():
            v["libbsc_commit"] = commit.read_text().strip()
    return v
