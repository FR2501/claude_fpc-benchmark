"""The single interface every benchmarked compressor implements."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np

from fpcbench.errorbound import ErrorBound


@dataclass(frozen=True)
class Encoded:
    """A compressed field.

    ``payload`` holds everything the decoder needs, side information included,
    so ``len(payload)`` is the honest compressed size. ``sections`` optionally
    reports a size breakdown (e.g. codes vs. outliers vs. predictor state)
    measured *before* any final lossless stage; it is informational only.
    """

    payload: bytes
    shape: tuple[int, ...]
    dtype: np.dtype
    sections: Mapping[str, int] = field(default_factory=dict)

    @property
    def nbytes(self) -> int:
        return len(self.payload)


@runtime_checkable
class Compressor(Protocol):
    """End-to-end compressor: our PQE pipelines and LibPressio plugins alike."""

    name: str

    def config(self) -> Mapping[str, Any]:
        """Fully resolved configuration, defaults included. Hashed for identity."""

    def config_hash(self) -> str:
        """SHA-256 of the canonical form of :meth:`config`."""

    def versions(self) -> Mapping[str, Any]:
        """Versions of the code and libraries that implement this compressor."""

    def compress(self, x: np.ndarray, eb: ErrorBound) -> Encoded: ...

    def decompress(self, enc: Encoded) -> np.ndarray: ...
