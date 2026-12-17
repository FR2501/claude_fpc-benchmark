"""The closed prediction-quantization loop (Field -> QuantCodes).

Prediction reads reconstructed values, which only exist after earlier points
were quantized, so predictor and quantizer cannot be separate pipeline stages.
They stay separate *components*; PQLoop couples them, and encoder and decoder
share one traversal and one predict call so they cannot drift.
"""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from fpcbench.pqe.bounds import BoundPolicy, UniformBound
from fpcbench.pqe.predictor import PaddedBuffer, Predictor
from fpcbench.pqe.quantizer import Quantizer
from fpcbench.pqe.state import NullStateCodec, StateCodec
from fpcbench.pqe.traversal import Traversal
from fpcbench.pqe.types import OUTLIER, Bound, Field, QuantCodes, Stage, StageContext, Wave


class LoopHook(Protocol):
    """Observes the encoder loop under real closed-loop conditions (substage benchmarking)."""

    def on_start(self, ctx: StageContext) -> None: ...

    def on_wave(
        self, wave: Wave, value: np.ndarray, pred: np.ndarray, bound: Bound, codes: np.ndarray, recon: np.ndarray
    ) -> None: ...

    def on_end(self) -> None: ...


class PQLoop(Stage[Field, QuantCodes]):
    def __init__(
        self,
        predictor: Predictor,
        quantizer: Quantizer,
        traversal: Traversal,
        bound_policy: BoundPolicy | None = None,
        state_codec: StateCodec | None = None,
        hooks: Sequence[LoopHook] = (),
        debug: bool = False,
    ):
        self.predictor = predictor
        self.quantizer = quantizer
        self.traversal = traversal
        self.bound_policy = bound_policy or UniformBound()
        self.state_codec = state_codec or NullStateCodec()
        self.hooks = list(hooks)
        self.debug = debug
        self._validated_ndims: set[int] = set()

    # -- validation -------------------------------------------------------
    def validate_stencil(self, shape: tuple[int, ...]) -> None:
        """Every stencil offset must land outside the domain or in an earlier wave.
        A violation would silently read unwritten (zero) values."""
        stencil = self.predictor.stencil(len(shape))
        order = self.traversal.wave_order(shape)
        coords = np.indices(shape).reshape(len(shape), -1)
        own = order.ravel()
        for off in stencil:
            nb = coords + np.asarray(off, dtype=np.int64)[:, None]
            inside = np.all((nb >= 0) & (nb < np.asarray(shape)[:, None]), axis=0)
            nb_order = order[tuple(nb[:, inside])]
            if np.any(nb_order >= own[inside]):
                raise ValueError(
                    f"predictor {type(self.predictor).__name__} reads offset {off}, which "
                    f"traversal {type(self.traversal).__name__} has not reconstructed yet"
                )
        self._probe_reads(shape)

    def _probe_reads(self, shape: tuple[int, ...]) -> None:
        """Run predictor and traversal on a field whose not yet reconstructed
        points are NaN: a NaN prediction means a read ahead of the traversal.
        Covers predictors whose reads depend on the wave (no fixed stencil)."""
        stencil = self.predictor.stencil(len(shape))
        recon = PaddedBuffer.for_stencil(shape, np.dtype(np.float64), stencil)
        recon.interior[...] = np.nan
        state = self.predictor.fit(np.zeros(shape), 1.0)
        for i, wave in enumerate(self.traversal.waves(shape)):
            pred = self.predictor.predict(recon, wave, state)
            if np.any(np.isnan(pred)):
                raise ValueError(
                    f"predictor {type(self.predictor).__name__} reads points that traversal "
                    f"{type(self.traversal).__name__} has not reconstructed yet (wave {i}, level {wave.level})"
                )
            recon.scatter(wave.idx, 0.0)

    def _check(self, shape: tuple[int, ...]) -> None:
        nd = len(shape)
        if self.debug:
            self.validate_stencil(shape)
        elif nd not in self._validated_ndims:
            ext = self.traversal.probe_extent(nd)
            self.validate_stencil(tuple(min(n, ext) for n in shape))
            self._validated_ndims.add(nd)

    @staticmethod
    def _check_bound(b: Bound, eb_abs: float) -> None:
        lo = np.asarray(b.lo)
        hi = np.asarray(b.hi)
        if np.any(lo < 0) or np.any(hi < 0) or np.any(lo > eb_abs) or np.any(hi > eb_abs):
            raise ValueError("bound policy returned a bound outside [0, eb_abs]")

    # -- encode / decode --------------------------------------------------
    def forward(self, x: Field, ctx: StageContext) -> QuantCodes:
        data = x.data
        shape = data.shape
        self._check(shape)
        recon = PaddedBuffer.for_stencil(shape, data.dtype, self.predictor.stencil(len(shape)))
        state = self.predictor.fit(data, ctx.eb_abs)
        state_bytes = self.state_codec.encode(state)
        state = self.state_codec.decode(state_bytes)  # decoder sees the same lossy state
        codes = np.empty(shape, dtype=np.uint32)
        self.quantizer.begin(ctx)
        for h in self.hooks:
            h.on_start(ctx)
        for wave in self.traversal.waves(shape):
            pred = self.predictor.predict(recon, wave, state)
            b = self.bound_policy.bound(wave, recon, state, ctx.eb_abs)
            self._check_bound(b, ctx.eb_abs)
            value = data[wave.idx]
            c, r = self.quantizer.quantize(value, pred, b)
            if self.debug:
                with np.errstate(invalid="ignore"):
                    err = r.astype(np.float64) - value.astype(np.float64)
                    same = (r == value) | (np.isnan(r) & np.isnan(value))
                    ok = ((err >= -np.asarray(b.lo)) & (err <= np.asarray(b.hi))) | same
                if not np.all(ok):
                    raise AssertionError("quantizer violated its bound")
            codes[wave.idx] = c
            recon.scatter(wave.idx, r)
            for h in self.hooks:
                h.on_wave(wave, value, pred, b, c, r)
        for h in self.hooks:
            h.on_end()
        #: Encoder-side reconstruction (what the decoder will produce), for fast probing.
        self.last_reconstruction = recon.interior.copy()
        outliers = np.ascontiguousarray(data[codes == OUTLIER])
        order = self.traversal.stream_order(shape)
        if order is not None:
            codes = codes.ravel()[order].reshape(shape)
        side = dict(x.side_info)
        side["predictor_state"] = state_bytes
        return QuantCodes(codes=codes, outliers=outliers, side_info=side)

    def inverse(self, q: QuantCodes, ctx: StageContext) -> Field:
        shape = ctx.shape
        dtype = np.dtype(ctx.dtype)
        recon = PaddedBuffer.for_stencil(shape, dtype, self.predictor.stencil(len(shape)))
        state = self.state_codec.decode(q.side_info.get("predictor_state", b""))
        order = self.traversal.stream_order(shape)
        if order is not None:
            raster = np.empty(q.codes.size, dtype=q.codes.dtype)
            raster[order] = q.codes.ravel()
            q = QuantCodes(codes=raster.reshape(shape), outliers=q.outliers, side_info=q.side_info)
        is_out = q.codes == OUTLIER
        # Outliers are known up front: fill them before the traversal.
        full = np.zeros(shape, dtype=dtype)
        full[is_out] = q.outliers
        recon.interior[...] = full
        for wave in self.traversal.waves(shape):
            pred = self.predictor.predict(recon, wave, state)
            b = self.bound_policy.bound(wave, recon, state, ctx.eb_abs)
            c = q.codes[wave.idx]
            r = self.quantizer.dequantize(c, pred, b, dtype)
            out = is_out[wave.idx]
            r = np.where(out, recon.gather(wave.idx), r)
            recon.scatter(wave.idx, r)
        side = {k: v for k, v in q.side_info.items() if k != "predictor_state"}
        return Field(data=recon.interior.copy(), side_info=side)
