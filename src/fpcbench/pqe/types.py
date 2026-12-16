"""Typed intermediates passed between PQE stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Generic, Mapping, TypeVar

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

    Two index forms:

    * point list (default): ``idx`` is a tuple of equally long coordinate
      arrays (one per dimension), a NumPy fancy index;
    * lattice (``lattice=True``): each entry of ``idx`` is a ``slice`` with
      explicit start/stop/step or a 1-D coordinate array, at most one array;
      the wave is their outer product (a strided sub-grid, as in
      interpolation traversals). ``x[idx]`` is then an N-d array of the
      lattice's shape, and NumPy indexing (with one array among slices) has
      exactly these outer-product semantics. Values, predictions and codes of
      such a wave are N-d arrays; every consumer must treat them elementwise.

    ``level`` lets bound policies vary by level (e.g. interpolation level);
    traversals without levels use 0. ``meta`` carries traversal geometry that
    a matching predictor needs (e.g. interpolation axis and stride).
    """

    idx: tuple[Any, ...]
    level: int = 0
    lattice: bool = False
    meta: Mapping[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, ...]:
        if not self.lattice:
            return (int(self.idx[0].size) if self.idx else 0,)
        return tuple(len(range(i.start, i.stop, i.step)) if isinstance(i, slice) else len(i) for i in self.idx)

    @property
    def size(self) -> int:
        if not self.lattice:
            return int(self.idx[0].size) if self.idx else 0
        n = 1
        for k in self.shape:
            n *= k
        return n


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
