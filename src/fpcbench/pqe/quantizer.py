"""Quantizers. A quantizer owns the error guarantee: it verifies every
reconstructed value in the field's dtype and turns failures into outliers."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from pydantic import Field as PydField

from fpcbench.pqe.types import OUTLIER, Bound, StageContext
from fpcbench.registry import Component, ComponentConfig, register


class Quantizer(Component, ABC):
    def begin(self, ctx: StageContext) -> None:
        """Called by the encoder loop before the first wave of each field.
        Encoder-side state (e.g. an adaptive rate model) is reset here; the
        decoder never calls it, so such state must not affect decoding."""

    @abstractmethod
    def quantize(
        self, value: np.ndarray, pred: np.ndarray, bound: Bound
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(codes, recon)``: uint32 codes, and reconstructed values in
        ``value.dtype``. Points that cannot be represented within ``bound`` get
        ``OUTLIER`` and ``recon == value`` (stored exactly by the loop)."""

    @abstractmethod
    def dequantize(self, codes: np.ndarray, pred: np.ndarray, bound: Bound, dtype: np.dtype) -> np.ndarray:
        """Reconstruct non-outlier points. Entries where ``codes == OUTLIER`` are
        unspecified; the loop fills them from the stored outliers."""


class LinearConfig(ComponentConfig):
    bins: int = PydField(
        65536, ge=2, le=2**31, description="number of quantization bins (SZ: quant_bin_size); code 0 is the outlier code"
    )


@register("quantizer", "linear")
class LinearQuantizer(Quantizer):
    """Uniform scalar quantizer of the prediction error, SZ style.

    With ``w = lo + hi``: ``code = round((x - pred) / w)`` and
    ``recon = pred + code * w + (hi - lo) / 2``, which keeps
    ``recon - x`` in ``[-lo, hi]``. Codes are stored as ``code + radius``;
    ``|code| >= radius`` and any point whose reconstruction (after rounding to
    the field dtype) violates the bound become outliers.
    """

    Config = LinearConfig
    cfg: LinearConfig

    @property
    def radius(self) -> int:
        return self.cfg.bins // 2

    def _recon(self, q: np.ndarray, pred: np.ndarray, lo, hi) -> np.ndarray:
        w = np.asarray(lo, dtype=np.float64) + np.asarray(hi, dtype=np.float64)
        shift = (np.asarray(hi, dtype=np.float64) - np.asarray(lo, dtype=np.float64)) * 0.5
        return pred + q * w + shift

    def quantize(self, value, pred, bound):
        lo = np.asarray(bound.lo, dtype=np.float64)
        hi = np.asarray(bound.hi, dtype=np.float64)
        v = value.astype(np.float64)
        w = lo + hi
        r = self.radius
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            q = np.rint((v - pred) / w)
            ok = np.isfinite(q) & (np.abs(q) < r) & (w > 0)
            q = np.where(ok, q, 0.0)
            recon64 = self._recon(q, pred, lo, hi)
            recon = recon64.astype(value.dtype)
            err = recon.astype(np.float64) - v
            ok &= (err >= -lo) & (err <= hi)
        codes = np.where(ok, q.astype(np.int64) + r, OUTLIER).astype(np.uint32)
        recon = np.where(ok, recon, value)
        return codes, recon

    def dequantize(self, codes, pred, bound, dtype):
        q = codes.astype(np.int64) - self.radius
        with np.errstate(over="ignore", invalid="ignore"):
            return self._recon(q.astype(np.float64), pred, bound.lo, bound.hi).astype(dtype)
