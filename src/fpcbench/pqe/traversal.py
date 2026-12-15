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
