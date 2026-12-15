"""Typed intermediates passed between PQE stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generic, TypeVar

import numpy as np

#: Code reserved for points the quantizer cannot represent; they are stored exactly.
OUTLIER = 0


@dataclass(frozen=True)
class StageContext:
    """What every stage may know besides its input. Recorded in the payload header."""

    shape: tuple[int, ...]
    dtype: np.dtype
    eb_abs: float


@dataclass(frozen=True)
class Field:
    """A floating-point field (input, or output of a Field->Field transform)."""

    data: np.ndarray
    side_info: dict[str, bytes] = field(default_factory=dict)


@dataclass(frozen=True)
class QuantCodes:
    """Output of a PQLoop.

    ``codes`` has the field's shape (raster order) and dtype uint32; ``OUTLIER``
    marks points whose exact values are in ``outliers`` (raster order, field dtype).
    ``side_info`` holds e.g. the encoded predictor state.
    """

    codes: np.ndarray
    outliers: np.ndarray
    side_info: dict[str, bytes] = field(default_factory=dict)


@dataclass(frozen=True)
class Bitstream:
    data: bytes
    side_info: dict[str, bytes] = field(default_factory=dict)


@dataclass(frozen=True)
class Wave:
    """A batch of points predicted only from points in earlier waves.

    ``idx`` is a tuple of coordinate arrays (one per dimension), usable directly
    as a NumPy fancy index. ``level`` lets bound policies vary by level
    (e.g. interpolation level); traversals without levels use 0.
    """

    idx: tuple[np.ndarray, ...]
    level: int = 0

    @property
    def size(self) -> int:
        return int(self.idx[0].size) if self.idx else 0


@dataclass(frozen=True)
class Bound:
    """Allowed error interval per point: ``x - lo <= recon <= x + hi``.

    ``lo`` and ``hi`` are non-negative scalars or arrays matching the wave.
    ``lo != hi`` gives asymmetric intervals (TopoSZ-style).
    """

    lo: np.ndarray | float
    hi: np.ndarray | float


In = TypeVar("In")
Out = TypeVar("Out")


class Stage(Generic[In, Out]):
    """A reversible pipeline stage. ``inverse(forward(x)) `` must reproduce what the
    next stage needs, bit-exactly for everything downstream of quantization."""

    def forward(self, x: In, ctx: StageContext) -> Out:  # pragma: no cover - interface
        raise NotImplementedError

    def inverse(self, y: Out, ctx: StageContext) -> In:  # pragma: no cover - interface
        raise NotImplementedError
