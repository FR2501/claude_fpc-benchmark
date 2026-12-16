"""Scan orders for the code stream: the same quantization codes, serialized in
a different order before the entropy coder (E7, scan-order ablation).

The PQ loop always works in its own traversal and emits codes in raster (C)
order; ``coder: {type: scan, order: ..., inner: {...}}`` permutes them before
handing them to ``inner`` and undoes the permutation on decode. Order-0
statistics (entropy, static Huffman) are invariant under any permutation;
context-modelling coders (LZ77, BWT) are not, which is the point.

Orders (the first listed axis varies slowest):

``c``        raster order of the array as stored (identity);
``axes``     raster order of ``codes.transpose(axes)``, e.g. ``axes: [2, 0, 1]``;
``morton``   Z-order: bit-interleaved coordinates (axis 0 most significant);
``hilbert``  N-d Hilbert curve (Skilling's transpose algorithm);
``shuffle``  a fixed pseudo-random permutation (``seed``), the no-context control.

Morton and Hilbert are defined on the smallest power-of-two cube that holds
the array; points outside the array are skipped, so for non-power-of-two
shapes the curve jumps where it leaves the array.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

import numpy as np
from pydantic import Field as PydField
from pydantic import field_validator, model_validator

from fpcbench import registry
from fpcbench.pqe.coders import EntropyCoder
from fpcbench.pqe.types import Bitstream, QuantCodes, StageContext
from fpcbench.registry import ComponentConfig, register

ORDERS = ("c", "axes", "morton", "hilbert", "shuffle")


class ScanConfig(ComponentConfig):
    order: Literal["c", "axes", "morton", "hilbert", "shuffle"] = "c"
    axes: tuple[int, ...] | None = PydField(None, description="axis permutation for order 'axes' (slowest first)")
    seed: int = PydField(0, ge=0, description="permutation seed for order 'shuffle'")
    inner: dict[str, Any] = PydField(default_factory=lambda: {"type": "fixed"},
                                     description="entropy coder that receives the reordered codes")

    @field_validator("inner", mode="before")
    @classmethod
    def _resolve_inner(cls, v):
        spec = {"type": v} if isinstance(v, str) else dict(v)
        if spec.get("type") == "scan":
            raise ValueError("scan coders cannot be nested")
        return registry.resolve("coder", spec)  # full defaults, so equal specs hash equally

    @model_validator(mode="after")
    def _check(self):
        if self.order == "axes":
            if self.axes is None:
                raise ValueError("order 'axes' needs 'axes'")
            if sorted(self.axes) != list(range(len(self.axes))):
                raise ValueError(f"axes {self.axes} is not a permutation")
        elif self.axes is not None:
            raise ValueError("'axes' is only used with order 'axes'")
        return self


def _bits(n: int) -> int:
    return max(1, int(n - 1).bit_length())


def _coords(shape: tuple[int, ...]) -> list[np.ndarray]:
    return [c.ravel().astype(np.uint64) for c in np.indices(shape, dtype=np.int64)]


def _interleave(xs: list[np.ndarray], b: int) -> np.ndarray:
    """Key with bit ``b-1`` of every coordinate first (axis 0 most significant)."""
    key = np.zeros_like(xs[0])
    one = np.uint64(1)
    for bit in range(b - 1, -1, -1):
        sb = np.uint64(bit)
        for x in xs:
            key = (key << one) | ((x >> sb) & one)
    return key


def morton_key(shape: tuple[int, ...]) -> np.ndarray:
    return _interleave(_coords(shape), max(_bits(n) for n in shape))


def hilbert_key(shape: tuple[int, ...]) -> np.ndarray:
    """Hilbert index of every point (C order) on the enclosing 2^b cube.

    J. Skilling, "Programming the Hilbert curve", AIP Conf. Proc. 707 (2004):
    axes -> transpose, then bit interleaving of the transpose gives the index.
    """
    nd = len(shape)
    b = max(_bits(n) for n in shape)
    if nd * b > 64:
        raise ValueError(f"Hilbert key needs {nd * b} bits for shape {shape}")
    x = _coords(shape)
    m = np.uint64(1 << (b - 1))
    q = m
    one = np.uint64(1)
    while q > one:
        p = q - one
        for i in range(nd):
            hit = (x[i] & q) != 0
            if i == 0:
                x[0] = np.where(hit, x[0] ^ p, x[0])
            else:
                t = (x[0] ^ x[i]) & p
                x[0] = np.where(hit, x[0] ^ p, x[0] ^ t)
                x[i] = np.where(hit, x[i], x[i] ^ t)
        q >>= one
    for i in range(1, nd):
        x[i] = x[i] ^ x[i - 1]
    t = np.zeros_like(x[0])
    q = m
    while q > one:
        t = np.where((x[nd - 1] & q) != 0, t ^ (q - one), t)
        q >>= one
    for i in range(nd):
        x[i] = x[i] ^ t
    return _interleave(x, b)


@lru_cache(maxsize=8)
def _cached_perm(shape: tuple[int, ...], order: str, axes: tuple[int, ...] | None, seed: int) -> np.ndarray:
    n = int(np.prod(shape)) if shape else 0
    if order == "c" or len(shape) <= 1 and order in ("morton", "hilbert"):
        perm = np.arange(n, dtype=np.int64)
    elif order == "axes":
        if len(axes) != len(shape):
            raise ValueError(f"axes {axes} do not match a {len(shape)}-d field")
        perm = np.arange(n, dtype=np.int64).reshape(shape).transpose(axes).ravel()
    elif order == "morton":
        perm = np.argsort(morton_key(shape), kind="stable")
    elif order == "hilbert":
        perm = np.argsort(hilbert_key(shape), kind="stable")
    elif order == "shuffle":
        perm = np.random.default_rng(seed).permutation(n)
    else:  # pragma: no cover - guarded by the config
        raise ValueError(order)
    perm = np.ascontiguousarray(perm, dtype=np.int64)
    perm.flags.writeable = False
    return perm


def scan_permutation(shape: tuple[int, ...], order: str = "c", axes: tuple[int, ...] | None = None,
                     seed: int = 0) -> np.ndarray:
    """Flat C-order indices in visiting order: ``codes.ravel()[perm]`` is the scanned stream."""
    return _cached_perm(tuple(int(s) for s in shape), order, tuple(axes) if axes is not None else None, seed)


@register("coder", "scan")
class ScanCoder(EntropyCoder):
    """Serializes the codes in another scan order, then codes them with ``inner``."""

    Config = ScanConfig
    cfg: ScanConfig

    def __init__(self, cfg: ScanConfig | None = None):
        super().__init__(cfg)
        self.inner: EntropyCoder = registry.build("coder", self.cfg.inner)

    def _perm(self, shape) -> np.ndarray:
        return scan_permutation(shape, self.cfg.order, self.cfg.axes, self.cfg.seed)

    def encode_symbols(self, symbols):  # pragma: no cover - forward() is overridden
        return self.inner.encode_symbols(symbols)

    def decode_symbols(self, data, n):  # pragma: no cover - inverse() is overridden
        return self.inner.decode_symbols(data, n)

    def forward(self, q: QuantCodes, ctx: StageContext) -> Bitstream:
        flat = q.codes.ravel()[self._perm(q.codes.shape)]
        n = flat.size
        return self.inner.forward(QuantCodes(codes=flat, outliers=q.outliers, side_info=q.side_info),
                                  StageContext(shape=(n,), dtype=ctx.dtype, eb_abs=ctx.eb_abs))

    def inverse(self, b: Bitstream, ctx: StageContext) -> QuantCodes:
        n = int(np.prod(ctx.shape)) if ctx.shape else 0
        q = self.inner.inverse(b, StageContext(shape=(n,), dtype=ctx.dtype, eb_abs=ctx.eb_abs))
        codes = np.empty(n, dtype=q.codes.dtype)
        codes[self._perm(ctx.shape)] = q.codes
        return QuantCodes(codes=codes.reshape(ctx.shape), outliers=q.outliers, side_info=q.side_info)
