"""Lossless backends (bytes -> bytes) applied to the packed sections."""

from __future__ import annotations

import bz2
import gzip
import struct
import sys
import zlib
from abc import ABC, abstractmethod
from typing import Literal

from pydantic import Field as PydField
from pydantic import model_validator

from fpcbench.registry import Component, ComponentConfig, register


class Lossless(Component, ABC):
    @abstractmethod
    def compress(self, data: bytes) -> bytes: ...

    @abstractmethod
    def decompress(self, data: bytes) -> bytes: ...

    def versions(self) -> dict[str, str]:
        return {}


@register("lossless", "none")
class NoLossless(Lossless):
    def compress(self, data):
        return bytes(data)

    def decompress(self, data):
        return bytes(data)


class ZstdConfig(ComponentConfig):
    level: int = PydField(3, ge=-7, le=22)


@register("lossless", "zstd")
class Zstd(Lossless):
    Config = ZstdConfig
    cfg: ZstdConfig

    def __init__(self, cfg=None):
        super().__init__(cfg)
        import zstandard

        self._z = zstandard

    def compress(self, data):
        # Single-threaded, with content size: deterministic output for a given library version.
        return self._z.ZstdCompressor(level=self.cfg.level, write_content_size=True).compress(data)

    def decompress(self, data):
        return self._z.ZstdDecompressor().decompress(data)

    def versions(self):
        return {"zstandard": self._z.__version__, "zstd": ".".join(map(str, self._z.ZSTD_VERSION))}


class ZlibConfig(ComponentConfig):
    level: int = PydField(6, ge=0, le=9)


@register("lossless", "zlib")
class Zlib(Lossless):
    Config = ZlibConfig
    cfg: ZlibConfig

    def compress(self, data):
        return zlib.compress(data, self.cfg.level)

    def decompress(self, data):
        return zlib.decompress(data)

    def versions(self):
        return {"zlib": zlib.ZLIB_RUNTIME_VERSION}


class Bzip2Config(ComponentConfig):
    level: int = PydField(9, ge=1, le=9, description="block size in 100 kB units (bzip2 -1..-9)")


@register("lossless", "bzip2")
class Bzip2(Lossless):
    """bzip2 (BWT + MTF + Huffman) from the Python standard library."""

    Config = Bzip2Config
    cfg: Bzip2Config

    def compress(self, data):
        return bz2.compress(data, self.cfg.level)

    def decompress(self, data):
        return bz2.decompress(data)

    def versions(self):
        return {"bz2": "python " + sys.version.split()[0]}


class GzipConfig(ComponentConfig):
    level: int = PydField(6, ge=0, le=9)


@register("lossless", "gzip")
class Gzip(Lossless):
    """gzip container (deflate) with a fixed header (mtime 0), so output is deterministic."""

    Config = GzipConfig
    cfg: GzipConfig

    def compress(self, data):
        return gzip.compress(data, self.cfg.level, mtime=0)

    def decompress(self, data):
        return gzip.decompress(data)

    def versions(self):
        return {"zlib": zlib.ZLIB_RUNTIME_VERSION}


class BscConfig(ComponentConfig):
    block_mb: int = PydField(25, ge=1, le=2047, description="block size in MiB (bsc CLI -b, default 25)")
    lzp_hash_bits: int = PydField(15, description="LZP hash table bits, 0 disables LZP (CLI -H, default 15)")
    lzp_min_len: int = PydField(72, description="LZP minimum match length, 0 disables (CLI -M, default 72)")
    sorter: Literal["bwt", "st3", "st4", "st5", "st6", "st7", "st8"] = "bwt"
    coder: Literal["qlfc_static", "qlfc_adaptive", "qlfc_fast"] = PydField(
        "qlfc_static", description="CLI -e1 (default), -e2, -e0"
    )

    @model_validator(mode="after")
    def _lzp(self):
        if not (self.lzp_hash_bits == 0 or 10 <= self.lzp_hash_bits <= 28):
            raise ValueError("lzp_hash_bits must be 0 or in 10..28")
        if not (self.lzp_min_len == 0 or 4 <= self.lzp_min_len <= 255):
            raise ValueError("lzp_min_len must be 0 or in 4..255")
        return self


@register("lossless", "bsc")
class Bsc(Lossless):
    """libbsc (BWT/ST + QLFC, with LZP preprocessing), through ctypes.

    Defaults match the ``bsc`` command line (``-b25 -m0 -e1 -H15 -M72``).
    Single-threaded. Data larger than one block is split like the CLI does;
    framing: ``u32 nblocks`` then per block ``u32 length`` and the libbsc block.
    Build the library with ``scripts/build-libbsc.sh``.
    """

    Config = BscConfig
    cfg: BscConfig

    def __init__(self, cfg=None):
        super().__init__(cfg)
        from fpcbench.backends import libbsc

        self._lib = libbsc.load()
        self._libbsc = libbsc

    def compress(self, data):
        c = self.cfg
        bs = c.block_mb << 20
        blocks = [bytes(data[i : i + bs]) for i in range(0, len(data), bs)] or [b""]
        out = [struct.pack("<I", len(blocks))]
        for b in blocks:
            enc = self._libbsc.compress(self._lib, b, c.lzp_hash_bits, c.lzp_min_len, c.sorter, c.coder)
            out += [struct.pack("<I", len(enc)), enc]
        return b"".join(out)

    def decompress(self, data):
        (n,) = struct.unpack_from("<I", data, 0)
        off = 4
        parts = []
        for _ in range(n):
            (ln,) = struct.unpack_from("<I", data, off)
            off += 4
            parts.append(self._libbsc.decompress(self._lib, bytes(data[off : off + ln])))
            off += ln
        return b"".join(parts)

    def versions(self):
        return self._libbsc.versions(self._lib)
