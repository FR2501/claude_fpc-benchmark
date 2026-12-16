"""Predictors. They read *reconstructed* values only (closed loop)."""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from pydantic import Field as PydField

from fpcbench.pqe.types import Wave
from fpcbench.registry import Component, ComponentConfig, register

#: Opaque per-field predictor state (coefficients, weights, ...). ``None`` if stateless.
PredictorState = Any


class PaddedBuffer:
    """Reconstruction buffer with a zero margin, so stencils can read across the
    border without bounds checks. Out-of-domain reads return 0, the usual SZ
    convention for Lorenzo at the boundary."""

    def __init__(self, shape: tuple[int, ...], dtype: np.dtype, pad_lo: tuple[int, ...], pad_hi: tuple[int, ...]):
        self.shape = tuple(shape)
        self.origin = tuple(pad_lo)
        full = tuple(n + a + b for n, a, b in zip(shape, pad_lo, pad_hi))
        self.data = np.zeros(full, dtype=dtype)

    @classmethod
    def for_stencil(cls, shape, dtype, stencil) -> "PaddedBuffer":
        nd = len(shape)
        lo = [0] * nd
        hi = [0] * nd
        for off in stencil:
            for d, o in enumerate(off):
                lo[d] = max(lo[d], -o)
                hi[d] = max(hi[d], o)
        return cls(shape, dtype, tuple(lo), tuple(hi))

    @property
    def interior(self) -> np.ndarray:
        sl = tuple(slice(o, o + n) for o, n in zip(self.origin, self.shape))
        return self.data[sl]

    @staticmethod
    def _shift(idx, shifts) -> tuple:
        # Point lists (arrays) and lattice waves (slices, at most one array) alike.
        out = []
        for i, sh in zip(idx, shifts):
            if isinstance(i, slice):
                out.append(slice(i.start + sh, i.stop + sh, i.step))
            else:
                out.append(i + sh)
        return tuple(out)

    def gather(self, idx: tuple, offset: tuple[int, ...] = ()) -> np.ndarray:
        if not offset:
            offset = (0,) * len(idx)
        return self.data[self._shift(idx, tuple(o + org for o, org in zip(offset, self.origin)))]

    def scatter(self, idx: tuple, values: np.ndarray) -> None:
        self.data[self._shift(idx, self.origin)] = values


class Predictor(Component, ABC):
    #: Neighbor offsets the predictor reads. Checked against the traversal.
    def stencil(self, ndim: int) -> tuple[tuple[int, ...], ...]:
        raise NotImplementedError

    def fit(self, x: np.ndarray, eb_abs: float) -> PredictorState:
        """Optional: estimate state (coefficients, weights) from the original field."""
        return None

    @abstractmethod
    def predict(self, recon: PaddedBuffer, wave: Wave, state: PredictorState) -> np.ndarray:
        """Predictions for the wave's points, in float64, from reconstructed values."""


class LorenzoConfig(ComponentConfig):
    order: int = PydField(1, ge=1, le=2, description="Lorenzo order (1 = classic, 2 = second order)")


def _lorenzo_coeffs(ndim: int, order: int) -> list[tuple[tuple[int, ...], int]]:
    """Offsets and integer weights of the N-d Lorenzo predictor of a given order.

    The predictor is ``x - prod_d (1 - S_d)^order x`` with S_d the backward shift,
    so its weights are the negated non-constant terms of that product.
    """
    one_d = [(-k, (-1) ** k * _binom(order, k)) for k in range(order + 1)]
    out = []
    for combo in itertools.product(one_d, repeat=ndim):
        off = tuple(o for o, _ in combo)
        w = 1
        for _, c in combo:
            w *= c
        if any(off):
            out.append((off, -w))
    return out


def _binom(n: int, k: int) -> int:
    from math import comb

    return comb(n, k)


@register("predictor", "lorenzo")
class Lorenzo(Predictor):
    Config = LorenzoConfig
    cfg: LorenzoConfig

    def __init__(self, cfg: LorenzoConfig | None = None):
        super().__init__(cfg)
        self._cache: dict[int, list[tuple[tuple[int, ...], int]]] = {}

    def _coeffs(self, ndim: int):
        if ndim not in self._cache:
            self._cache[ndim] = _lorenzo_coeffs(ndim, self.cfg.order)
        return self._cache[ndim]

    def stencil(self, ndim: int) -> tuple[tuple[int, ...], ...]:
        return tuple(off for off, _ in self._coeffs(ndim))

    def predict(self, recon: PaddedBuffer, wave: Wave, state: PredictorState) -> np.ndarray:
        pred = np.zeros(wave.shape, dtype=np.float64)
        # Fixed summation order -> identical floating-point result on encode and decode.
        for off, w in self._coeffs(len(wave.idx)):
            pred += w * recon.gather(wave.idx, off).astype(np.float64)
        return pred


@register("predictor", "zero")
class ZeroPredictor(Predictor):
    """Predicts 0 everywhere: the quantizer sees the values themselves
    (direct quantization, no decorrelation). An ablation baseline."""

    def stencil(self, ndim: int) -> tuple[tuple[int, ...], ...]:
        return ()

    def predict(self, recon: PaddedBuffer, wave: Wave, state: PredictorState) -> np.ndarray:
        return np.zeros(wave.shape, dtype=np.float64)
