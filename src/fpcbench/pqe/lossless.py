"""Lossless backends (bytes -> bytes) applied to the packed sections."""

from __future__ import annotations

import zlib
from abc import ABC, abstractmethod

from pydantic import Field as PydField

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
