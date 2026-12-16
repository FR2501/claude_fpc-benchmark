"""Traversals split the index space into waves (one NumPy batch each)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator

import numpy as np

from fpcbench.pqe.types import Wave
from fpcbench.registry import Component, register


class Traversal(Component, ABC):
    @abstractmethod
    def waves(self, shape: tuple[int, ...]) -> Iterator[Wave]:
        """Yield waves covering every index exactly once."""

    def stream_order(self, shape: tuple[int, ...]) -> np.ndarray | None:
        """Order in which the codes go to the entropy coder, as flat raster
        indices, or ``None`` for raster order (the default). Order-0 coders do
        not care; context coders (zstd, BWT) do."""
        return None

    def visit_order(self, shape: tuple[int, ...]) -> np.ndarray:
        """Flat raster indices of all points in wave order (C order inside a wave)."""
        parts = []
        for w in self.waves(shape):
            if w.lattice:
                grids = np.meshgrid(*[np.arange(i.start, i.stop, i.step) if isinstance(i, slice) else np.asarray(i)
                                      for i in w.idx], indexing="ij", sparse=True)
                parts.append(np.ravel_multi_index(tuple(grids), shape).ravel())
            else:
                parts.append(np.ravel_multi_index(w.idx, shape))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)

    def probe_extent(self, ndim: int) -> int:
        """Per-dimension extent of the small shape PQLoop validates reads on
        (once per ndim). Traversals whose schedule changes with size (e.g.
        anchors past a stride) return enough to cover every case."""
        return 6

    def wave_order(self, shape: tuple[int, ...]) -> np.ndarray:
        """Wave number of every point (for stencil validation)."""
        order = np.full(shape, -1, dtype=np.int64)
        for i, w in enumerate(self.waves(shape)):
            if np.any(order[w.idx] >= 0):
                raise ValueError(f"{type(self).__name__} visits a point twice")
            order[w.idx] = i
        if np.any(order < 0):
            raise ValueError(f"{type(self).__name__} misses points")
        return order


@register("traversal", "hyperplane")
class Hyperplane(Traversal):
    """Anti-diagonal hyperplanes ``sum(i) = k``, k = 0, 1, ...

    Valid for any stencil whose offsets are all non-positive (e.g. Lorenzo of
    any order): each neighbor has a strictly smaller coordinate sum.
    """

    def waves(self, shape: tuple[int, ...]) -> Iterator[Wave]:
        if any(n == 0 for n in shape):
            return
        s = np.indices(shape, dtype=np.int64).sum(axis=0).ravel()
        order = np.argsort(s, kind="stable")
        counts = np.bincount(s)
        start = 0
        for c in counts:
            flat = order[start : start + c]
            start += c
            yield Wave(idx=np.unravel_index(flat, shape))


@register("traversal", "raster")
class Raster(Traversal):
    """One point per wave in C order. Valid for any causal stencil, but slow in
    NumPy; meant as the general fallback and as a correctness oracle."""

    def waves(self, shape: tuple[int, ...]) -> Iterator[Wave]:
        n = int(np.prod(shape)) if shape else 0
        for flat in range(n):
            coords = np.unravel_index(np.array([flat]), shape)
            yield Wave(idx=coords)
