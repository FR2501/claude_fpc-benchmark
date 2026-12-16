"""Quantization for global L2 / MSE / PSNR targets (research prototype).

Every PQE compressor we know of handles an L2-type target by converting it
into a point-wise absolute bound for the usual uniform quantizer (SZ3:
``eb = sqrt(3 / N) * l2`` or the PSNR equivalent) and then guaranteeing that
bound at every point. An L2 target does not need a point-wise guarantee, so
the quantizer is free to trade error for rate point by point.

This module provides:

* :class:`RDOQuantizer` (``quantizer/rdoq``): rate-distortion optimized
  quantization inside the closed prediction loop. For each point it picks,
  among the nearest code and the codes next to it toward zero, the one that
  minimizes ``err**2 + lambda * bits``, with ``bits`` from an adaptive
  encoder-side model of the code histogram. Decoding is *unchanged*: the
  decoder is the SZ-style linear dequantizer, so the payload format is the
  same as :class:`~fpcbench.pqe.quantizer.LinearQuantizer`.
* :class:`ErrorStats`: a loop hook measuring achieved MSE / L2 / PSNR.
* Target conversion as done by SZ3 (the baseline), and
  :func:`calibrate`, a bisection on the step size that hits an MSE target
  (FRaZ/OptZConfig-style search; the strong baseline).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from pydantic import Field as PydField

from fpcbench.pqe.quantizer import LinearConfig, LinearQuantizer
from fpcbench.pqe.types import OUTLIER, StageContext
from fpcbench.registry import register

#: High-rate slope of the uniform quantizer's D(R): dD/dR = -2 ln2 * D with D = w^2/12.
HIGH_RATE_LAMBDA = 2.0 * math.log(2.0) / 12.0


class RDOQConfig(LinearConfig):
    lambda_scale: float = PydField(
        HIGH_RATE_LAMBDA,
        ge=0.0,
        description="Lagrange multiplier in units of step**2 (squared error per bit); 0 = plain rounding",
    )
    linf_cap: float | None = PydField(
        None,
        gt=0.0,
        description="optional point-wise cap on |error| in units of the step; 0.5 reproduces the linear quantizer",
    )
    prior_weight: float = PydField(
        1.0, gt=0.0, description="pseudo-count of the adaptive Laplacian prior mixed into the code histogram"
    )


@register("quantizer", "rdoq")
class RDOQuantizer(LinearQuantizer):
    """Rate-distortion optimized quantization of the prediction error.

    Step ``w = lo + hi`` as in :class:`LinearQuantizer` (``eb_abs`` is half the
    step, not an error guarantee). Candidates per point: the nearest code
    ``q0``, ``q0 - sign(q0)`` and ``0``. The rate of code ``c`` is
    ``-log2 p(c)`` under an adaptive histogram of the codes chosen so far in
    this field, mixed with a fitted discrete Laplacian (see :meth:`_bits`). The model lives only
    in the encoder, so the decoder needs nothing new.

    Because the loop is closed, a larger error at one point changes later
    predictions; that effect is included automatically (the encoder sees
    the same reconstruction as the decoder) but not optimized for.
    """

    Config = RDOQConfig
    cfg: RDOQConfig

    def __init__(self, cfg: RDOQConfig | None = None):
        super().__init__(cfg)
        self._counts: np.ndarray | None = None
        self._total = 0.0
        self._sum_abs = 0.0

    def begin(self, ctx: StageContext) -> None:
        self._counts = np.zeros(self.cfg.bins, dtype=np.float64)
        self._total = 0.0
        self._sum_abs = 0.0

    def _bits(self, codes: np.ndarray) -> np.ndarray:
        """``-log2 p(c)`` with ``p = (count(c) + a * g(c)) / (total + a)``, where ``g`` is a
        two-sided geometric (discrete Laplacian) fitted to the mean ``|q|`` so far. The
        prior keeps rates of not-yet-seen codes finite and plausible."""
        assert self._counts is not None
        a = self.cfg.prior_weight
        m = (self._sum_abs + 1.0) / (self._total + 1.0)  # mean |q|, seeded with 1
        theta = m / (1.0 + m)
        absq = np.abs(codes.astype(np.float64) - self.radius)
        g = (1.0 - theta) / (1.0 + theta) * theta**absq
        p = (self._counts[codes] + a * g) / (self._total + a)
        return -np.log2(np.maximum(p, 1e-300))

    def quantize(self, value, pred, bound):
        if self._counts is None:
            raise RuntimeError("RDOQuantizer.begin() was not called (needs a PQLoop that calls it)")
        lo = np.asarray(bound.lo, dtype=np.float64)
        hi = np.asarray(bound.hi, dtype=np.float64)
        w = lo + hi
        v = value.astype(np.float64)
        r = self.radius
        lam = self.cfg.lambda_scale * w * w
        cap = None if self.cfg.linf_cap is None else self.cfg.linf_cap * w
        n = v.size
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            q0 = np.rint((v - pred) / w)
            valid = np.isfinite(q0) & (np.abs(q0) < r) & (w > 0)
            q0 = np.where(valid, q0, 0.0)
            cands = np.stack([q0, q0 - np.sign(q0), np.zeros_like(q0)])  # (3, n)
            recon = self._recon(cands, pred, lo, hi).astype(value.dtype)
            err = recon.astype(np.float64) - v
            codes = (cands.astype(np.int64) + r).astype(np.intp)
            cost = err * err + lam * self._bits(codes)
            ok = np.isfinite(cost)
            if cap is not None:
                ok &= np.abs(err) <= cap
            cost = np.where(ok, cost, np.inf)
            best = np.argmin(cost, axis=0)
            pick = np.arange(n)
            good = valid & ok[best, pick]
        out_codes = np.where(good, codes[best, pick], OUTLIER).astype(np.uint32)
        out_recon = np.where(good, recon[best, pick], value)
        sel = out_codes[out_codes != OUTLIER]
        if sel.size:
            np.add.at(self._counts, sel.astype(np.intp), 1.0)
            self._total += float(sel.size)
            self._sum_abs += float(np.abs(sel.astype(np.float64) - r).sum())
        return out_codes, out_recon


class ErrorStats:
    """Loop hook: achieved squared error over finite points (encoder recon == decoder recon)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.sse = 0.0
        self.max_abs = 0.0
        self.vmin = math.inf
        self.vmax = -math.inf

    def on_start(self, ctx: StageContext) -> None:
        self.reset()

    def on_wave(self, wave, value, pred, bound, codes, recon) -> None:
        v = value.astype(np.float64)
        fin = np.isfinite(v)
        if not fin.any():
            return
        e = recon.astype(np.float64)[fin] - v[fin]
        self.n += int(fin.sum())
        self.sse += float(e @ e)
        self.max_abs = max(self.max_abs, float(np.abs(e).max()))
        self.vmin = min(self.vmin, float(v[fin].min()))
        self.vmax = max(self.vmax, float(v[fin].max()))

    def on_end(self) -> None:
        pass

    @property
    def mse(self) -> float:
        return self.sse / max(self.n, 1)

    @property
    def psnr(self) -> float:
        return psnr(self.mse, self.vmax - self.vmin)


def psnr(mse: float, value_range: float) -> float:
    if mse <= 0:
        return math.inf
    return 20.0 * math.log10(value_range) - 10.0 * math.log10(mse)


def mse_from_psnr(target_psnr: float, value_range: float) -> float:
    return value_range**2 * 10.0 ** (-target_psnr / 10.0)


# -- SZ3's target conversion (baseline) ------------------------------------
def sz3_abs_from_psnr(target_psnr: float, value_range: float, threshold: float = 0.99) -> float:
    """SZ3 ``computeABSErrBoundFromPSNR`` (include/SZ3/utils/Statistic.hpp)."""
    return value_range * 10.0 ** (-(target_psnr + 10.0 * math.log10(1.0 - 2.0 / 3.0 * threshold)) / 20.0)


def sz3_abs_from_l2(l2: float, n: int) -> float:
    """SZ3 ``EB_L2NORM``: ``eb = sqrt(3 / N) * l2`` (uniform-error assumption, MSE = eb^2 / 3)."""
    return math.sqrt(3.0 / n) * l2


def calibrate(
    run: Callable[[float], tuple[float, float]],
    target_mse: float,
    w0: float,
    rtol: float = 0.01,
    max_iter: int = 30,
) -> tuple[float, float, float, int]:
    """Largest step ``w`` whose achieved MSE is <= ``target_mse`` (within ``rtol``).

    ``run(w) -> (mse, bits)``. MSE is not strictly monotone in ``w`` under a closed
    loop, so this is a bracketing bisection on ``log w`` that keeps the best
    feasible point seen. Returns ``(w, mse, bits, evaluations)``.
    """
    evals = 0
    cache: dict[float, tuple[float, float]] = {}

    def f(w: float) -> tuple[float, float]:
        nonlocal evals
        if w not in cache:
            cache[w] = run(w)
            evals += 1
        return cache[w]

    lo = hi = w0
    m, _ = f(w0)
    if m <= target_mse:
        while True:
            hi = hi * 2.0
            if f(hi)[0] > target_mse or evals >= max_iter:
                break
            lo = hi
    else:
        while True:
            lo = lo / 2.0
            if f(lo)[0] <= target_mse or evals >= max_iter:
                break
            hi = lo
    while evals < max_iter and hi / lo > 1.0 + 1e-6:
        mid = math.sqrt(lo * hi)
        mm, _ = f(mid)
        if mm <= target_mse:
            lo = mid
            if mm >= target_mse * (1.0 - rtol):
                break
        else:
            hi = mid
    feasible = [(w, mb) for w, mb in cache.items() if mb[0] <= target_mse]
    if not feasible:
        w = min(cache)
        return w, cache[w][0], cache[w][1], evals
    w, (mse, bits) = min(feasible, key=lambda t: t[1][1])
    return w, mse, bits, evals
