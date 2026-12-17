"""Multilevel interpolation prediction (SZ3 / QoZ style), NumPy reference.

Three components that work together, each replaceable on its own:

* traversal ``interpolation``: the level / axis schedule of SZ3's
  ``InterpolationDecomposition`` (anchor grid or origin point, levels from
  coarse to fine, per level one pass per axis in a configurable dimension
  order), emitted as lattice waves (strided sub-grids, no index arrays);
* predictor ``interp``: SZ3's 1-D linear / cubic interpolation formulas with
  its boundary rules, applied along the wave's axis on reconstructed values;
* bound policy ``interp_levelwise``: SZ3's level-wise error bound
  ``eb / min(alpha^(level-1), beta)`` (QoZ's scheme, SZ3 default since 3.2),
  anchors stored exactly.

Reference: SZ3 v3.4.0, ``include/SZ3/decomposition/InterpolationDecomposition.hpp``
and ``api/impl/SZAlgoInterp.hpp`` (algorithm unchanged on master @28387be).
Differences from SZ3, all intentional:

* predictions are computed in float64 by default (SZ3: in the field's dtype,
  except linear extrapolation, which C++ promotes to double); with
  ``precision: field`` the predictor does what SZ3 does and the codes are
  SZ3's (checked against SZ3 v3.4.0 by ``scripts/compare-interp-sz3.py``);
* SZ3 walks blocks of ``32 * stride`` points and, inside each block, the axis
  passes; this traversal runs each axis pass over the whole field at once.
  Predictions only read coarser-level or earlier-pass points, so the
  reconstruction is the same; the block boundaries survive where they matter,
  in the 1-D boundary rules (a block line has ``n`` points, and the cubic
  stencil falls back to quadratic / linear at both ends of it);
* the code stream is in raster order per wave rather than SZ3's block order.
  Order-0 coders (Huffman) do not care; context coders (zstd, BSC) see a
  different, also locality-preserving order.
"""

from __future__ import annotations

from typing import Iterator, Literal

import numpy as np
from pydantic import Field as PydField

from fpcbench.pqe.bounds import BoundPolicy
from fpcbench.pqe.predictor import PaddedBuffer, Predictor, PredictorState
from fpcbench.pqe.traversal import Traversal
from fpcbench.pqe.types import Bound, Wave
from fpcbench.registry import ComponentConfig, register

#: SZ3's default anchor stride by dimensionality (``SZAlgoInterp.hpp``).
SZ3_ANCHOR_STRIDE = {1: 4096, 2: 128, 3: 32, 4: 16}

#: Waves larger than this are split (points of one wave are independent, so
#: the split changes nothing but peak memory).
MAX_WAVE_POINTS = 1 << 22


# ---------------------------------------------------------------------------
# traversal
# ---------------------------------------------------------------------------
class InterpolationTraversalConfig(ComponentConfig):
    anchor_stride: int = PydField(
        -1,
        ge=-1,
        description="anchor grid stride (power of two); anchors are visited first and, with the "
        "interp_levelwise bound policy, stored exactly. -1 = SZ3 default by ndim (4096, 128, 32, 16 "
        "for 1-4 D), 0 = no anchors (the origin is predicted as 0, as SZ3 does without anchors)",
    )
    direction: int = PydField(
        0, ge=0, description="dimension order: index into the permutations of the axes in lexicographic "
        "order (SZ3 interp_direction; 0 = axis 0 first, ndim!-1 = reversed)"
    )
    block_size: int = PydField(
        32, ge=0, multiple_of=2, description="SZ3 interpolation block (points per block line are "
        "block_size * stride + 1); 0 = one line per axis"
    )
    code_order: Literal["raster", "traversal"] = PydField(
        "raster",
        description="order of the codes sent to the entropy coder: raster (C order of the field) or "
        "traversal (anchors, then level by level and pass by pass, C order inside a pass; close to "
        "SZ3, which writes codes in visiting order, block by block within a level)",
    )


def _permutation(ndim: int, k: int) -> tuple[int, ...]:
    """k-th permutation of range(ndim) in lexicographic order (std::next_permutation order)."""
    import itertools

    perms = list(itertools.permutations(range(ndim)))
    if k >= len(perms):
        raise ValueError(f"direction {k} out of range for {ndim}-D data (0..{len(perms) - 1})")
    return perms[k]


def _ceil_log2(n: int) -> int:
    return (int(n) - 1).bit_length() if n > 1 else 0


def interpolation_plan(shape: tuple[int, ...], anchor_stride: int) -> tuple[int, int]:
    """``(anchor_stride, levels)`` as SZ3 computes them (``init()``)."""
    nd = len(shape)
    levels = max(_ceil_log2(n) for n in shape) if shape else 0
    a = SZ3_ANCHOR_STRIDE.get(nd, 16) if anchor_stride < 0 else anchor_stride
    if a > 0 and not any(n > a for n in shape):
        a = 0
    if a > 0:
        if a & (a - 1):
            raise ValueError(f"anchor_stride must be a power of two, got {a}")
        levels = min(levels, a.bit_length()) - 1  # log2(a) + 1, then one level fewer
    return a, levels


def _split(wave: Wave, max_points: int, done: frozenset[int] = frozenset()) -> Iterator[Wave]:
    """Split a lattice wave into pieces of at most ``max_points``, cutting the
    longest dimensions first (the interpolation axis last)."""
    if wave.size <= max_points:
        yield wave
        return
    shape = wave.shape
    axis = wave.meta.get("axis", -1)
    cands = [d for d in range(len(shape)) if d not in done and shape[d] > 1]
    if not cands:
        yield wave
        return
    d = max(cands, key=lambda k: (k != axis, shape[k]))
    per = max(1, max_points // (wave.size // shape[d]))
    sl = wave.idx[d]
    for j in range(0, shape[d], per):
        start = sl.start + j * sl.step
        stop = min(sl.stop, sl.start + (j + per) * sl.step)
        idx = wave.idx[:d] + (slice(start, stop, sl.step),) + wave.idx[d + 1 :]
        yield from _split(Wave(idx=idx, level=wave.level, lattice=True, meta=wave.meta), max_points, done | {d})


@register("traversal", "interpolation")
class InterpolationTraversal(Traversal):
    """SZ3's interpolation schedule as lattice waves.

    Waves: the anchor grid (``meta.kind == "anchor"``) or the origin point
    (``"origin"``), both at ``level = levels + 1``; then for level
    ``l = levels .. 1`` (stride ``s = 2^(l-1)``) and each axis ``a`` in the
    configured order, the points that are odd multiples of ``s`` along ``a``,
    multiples of ``s`` along the axes already done at this level and multiples
    of ``2s`` along the others (``"interp"``). The last point of a block line
    with an even number of points gets its own wave right after its pass,
    because SZ3's 3-D/4-D linear rule predicts it from a point of the same pass.
    """

    Config = InterpolationTraversalConfig
    cfg: InterpolationTraversalConfig

    def stream_order(self, shape: tuple[int, ...]) -> np.ndarray | None:
        return self.visit_order(shape) if self.cfg.code_order == "traversal" else None

    def probe_extent(self, ndim: int) -> int:
        a = self.cfg.anchor_stride
        a = SZ3_ANCHOR_STRIDE.get(ndim, 16) if a < 0 else (a or 32)
        return int(min(a + 9, 300_000 ** (1.0 / ndim)))

    def waves(self, shape: tuple[int, ...]) -> Iterator[Wave]:
        if not shape or any(n == 0 for n in shape):
            return
        nd = len(shape)
        perm = _permutation(nd, self.cfg.direction)
        anchor, levels = interpolation_plan(shape, self.cfg.anchor_stride)
        if anchor:
            first = Wave(tuple(slice(0, n, anchor) for n in shape), level=levels + 1, lattice=True,
                         meta={"kind": "anchor", "anchor_stride": anchor})
        else:
            first = Wave(tuple(slice(0, 1, 1) for _ in shape), level=levels + 1, lattice=True, meta={"kind": "origin"})
        yield from _split(first, MAX_WAVE_POINTS)
        bs = self.cfg.block_size
        for level in range(levels, 0, -1):
            s = 1 << (level - 1)
            blk = bs * s
            for k, ax in enumerate(perm):
                n = shape[ax]
                if s >= n:
                    continue
                idx = [None] * nd
                for j, d in enumerate(perm):
                    if d != ax:
                        idx[d] = slice(0, shape[d], s if j < k else 2 * s)
                last = s + ((n - 1 - s) // (2 * s)) * 2 * s  # largest odd multiple of s below n
                # Number of points in the block line that holds the last target.
                b0 = (last // blk) * blk if blk else 0
                e0 = min(b0 + blk, n - 1) if blk else n - 1
                nl = (e0 - b0) // s + 1
                tail = nl % 2 == 0 and (last - b0) // s == nl - 1
                meta = {"kind": "interp", "axis": ax, "stride": s, "block": blk}
                stop_main = last if tail else last + 1
                if stop_main > s:
                    idx[ax] = slice(s, stop_main, 2 * s)
                    w = Wave(tuple(idx), level=level, lattice=True, meta=meta)
                    if w.size:
                        yield from _split(w, MAX_WAVE_POINTS)
                if tail:
                    idx[ax] = slice(last, last + 1, 1)
                    w = Wave(tuple(idx), level=level, lattice=True, meta={**meta, "tail": True})
                    if w.size:
                        yield from _split(w, MAX_WAVE_POINTS)


# ---------------------------------------------------------------------------
# predictor
# ---------------------------------------------------------------------------
# Formulas: neighbour offsets in units of the stride along the axis, and the
# expression in SZ3's operation order (Interpolators.hpp), evaluated in float64.
_FORMULAS = {
    "copy": ((-1,), lambda b: b),
    "linear": ((-1, 1), lambda a, b: (a + b) / 2),
    "linear1": ((-3, -1), lambda a, b: -0.5 * a + 1.5 * b),
    "linear1_adj": ((-2, -1), lambda a, b: -0.5 * a + 1.5 * b),  # SZ3 3-D/4-D linear tail
    "quad_1": ((-1, 1, 3), lambda a, b, c: (3 * a + 6 * b - c) / 8),
    "quad_2": ((-3, -1, 1), lambda a, b, c: (-a + 6 * b + 3 * c) / 8),
    "quad_3": ((-5, -3, -1), lambda a, b, c: (3 * a - 10 * b + 15 * c) / 8),
    "cubic": ((-3, -1, 1, 3), lambda a, b, c, d: (-a + 9 * b + 9 * c - d) / 16),
}
_NAMES = list(_FORMULAS)
_DOUBLE_IN_SZ3 = {_FORMULAS["linear1"][0], _FORMULAS["linear1_adj"][0]}


def _rule_1d2d(method: str, i: np.ndarray, n: np.ndarray) -> np.ndarray:
    """SZ3 ``interpolation_1d`` (1-D and 2-D data). Returns formula ids."""
    f = np.full(i.shape, _NAMES.index("linear"))
    lin = (method == "linear") | (n < 5)
    tail = (n % 2 == 0) & (i == n - 1)
    lt = lin & tail
    f[lt & (n < 4)] = _NAMES.index("copy")
    f[lt & (n >= 4)] = _NAMES.index("linear1")
    cub = ~lin
    f[cub & (i + 3 < n)] = _NAMES.index("cubic")
    f[cub & (i + 3 >= n) & (i + 1 < n)] = _NAMES.index("quad_2")
    f[cub & tail] = _NAMES.index("quad_3")
    f[cub & (i == 1)] = _NAMES.index("quad_1")
    return f


def _rule_3d4d(method: str, i: np.ndarray, n: np.ndarray) -> np.ndarray:
    """SZ3 ``interpolation_1d_fastest_dim_first`` (3-D and 4-D data)."""
    if method == "linear":
        f = np.full(i.shape, _NAMES.index("linear"))
        tail = (n % 2 == 0) & (i == n - 1)
        f[tail & (n < 3)] = _NAMES.index("copy")
        f[tail & (n >= 3)] = _NAMES.index("linear1_adj")
        return f
    f = np.empty(i.shape, dtype=np.int64)
    hi = i >= 3
    f[hi & (i + 3 < n)] = _NAMES.index("cubic")
    f[hi & (i + 3 >= n) & (i + 1 < n)] = _NAMES.index("quad_2")
    f[hi & (i + 1 >= n)] = _NAMES.index("linear1")
    lo = ~hi
    f[lo & (i + 3 < n)] = _NAMES.index("quad_1")
    f[lo & (i + 3 >= n) & (i + 1 < n)] = _NAMES.index("linear")
    f[lo & (i + 1 >= n)] = _NAMES.index("copy")
    return f


class InterpolationConfig(ComponentConfig):
    method: Literal["linear", "cubic"] = PydField("cubic", description="SZ3 interp_algo")
    boundary: Literal["auto", "sz3_1d2d", "sz3_3d4d"] = PydField(
        "auto",
        description="boundary rules: SZ3 uses its original 1-D rule set for 1-D/2-D data and the "
        "'fastest dim first' rule set for 3-D/4-D data; auto picks as SZ3 does",
    )
    precision: Literal["float64", "field"] = PydField(
        "float64",
        description="arithmetic of the interpolation formulas: float64 (reference), or the field's dtype "
        "as SZ3 does (for code-level comparison with SZ3)",
    )


@register("predictor", "interp")
class InterpolationPredictor(Predictor):
    """SZ3's 1-D interpolation along the wave's axis, closed loop.

    Needs the ``interpolation`` traversal (reads its wave geometry). Anchor and
    origin waves are predicted as 0.
    """

    Config = InterpolationConfig
    cfg: InterpolationConfig

    def stencil(self, ndim: int) -> tuple[tuple[int, ...], ...]:
        return ()  # reads depend on the wave; PQLoop checks them with a probe run

    def formula_ids(self, ndim: int, i: np.ndarray, n: np.ndarray) -> np.ndarray:
        rule = self.cfg.boundary
        if rule == "auto":
            rule = "sz3_1d2d" if ndim <= 2 else "sz3_3d4d"
        return (_rule_1d2d if rule == "sz3_1d2d" else _rule_3d4d)(self.cfg.method, i, n)

    def predict(self, recon: PaddedBuffer, wave: Wave, state: PredictorState) -> np.ndarray:
        kind = wave.meta.get("kind")
        if kind in ("anchor", "origin"):
            return np.zeros(wave.shape, dtype=np.float64)
        if kind != "interp":
            raise ValueError("predictor 'interp' needs the 'interpolation' traversal")
        ax, s, blk = wave.meta["axis"], wave.meta["stride"], wave.meta["block"]
        n_ax = recon.shape[ax]
        sl = wave.idx[ax]
        c = np.arange(sl.start, sl.stop, sl.step, dtype=np.int64)
        b = (c // blk) * blk if blk else np.zeros_like(c)
        e = np.minimum(b + blk, n_ax - 1) if blk else np.full_like(c, n_ax - 1)
        nl = (e - b) // s + 1
        pos = (c - b) // s
        fid = self.formula_ids(len(wave.idx), pos, nl)
        pred = np.empty(wave.shape, dtype=np.float64)
        work = np.float64 if self.cfg.precision == "float64" else recon.data.dtype
        lead = (slice(None),) * ax
        for k in np.unique(fid):  # fixed order (formula id), same on encode and decode
            sel = np.flatnonzero(fid == k)
            offs, fn = _FORMULAS[_NAMES[k]]
            vals = []
            for o in offs:
                idx = wave.idx[:ax] + (c[sel] + o * s,) + wave.idx[ax + 1 :]
                vals.append(recon.gather(idx).astype(work, copy=False))
            if work is not np.float64 and offs in _DOUBLE_IN_SZ3:
                # SZ3's linear1 multiplies by double literals (-0.5 * a), so C++ evaluates it in
                # double and rounds the result to T.
                pred[lead + (sel,)] = fn(*(v.astype(np.float64) for v in vals)).astype(work)
            else:
                pred[lead + (sel,)] = fn(*vals)
        return pred


# ---------------------------------------------------------------------------
# bound policy
# ---------------------------------------------------------------------------
class InterpLevelwiseConfig(ComponentConfig):
    alpha: float = PydField(1.25, ge=1.0, description="level-wise bound eb / min(alpha^(level-1), beta) (SZ3 interpAlpha)")
    beta: float = PydField(2.0, ge=1.0, description="cap of the level-wise bound reduction (SZ3 interpBeta)")
    exact_anchors: bool = PydField(True, description="store anchor points exactly (bound 0), as SZ3 does")


@register("bound_policy", "interp_levelwise")
class InterpLevelwise(BoundPolicy):
    """QoZ / SZ3 level-wise bounds for interpolation waves: coarse levels, whose
    reconstructions feed many later predictions, get a tighter bound.
    ``alpha = beta = 1`` is the uniform bound. Waves of other traversals get
    the full bound."""

    Config = InterpLevelwiseConfig
    cfg: InterpLevelwiseConfig

    def bound(self, wave, recon, state, eb_abs):
        kind = wave.meta.get("kind")
        if kind == "anchor" and self.cfg.exact_anchors:
            return Bound(lo=0.0, hi=0.0)
        if kind == "interp":
            ratio = min(self.cfg.alpha ** (wave.level - 1), self.cfg.beta)
            b = eb_abs / ratio
            return Bound(lo=b, hi=b)
        return Bound(lo=eb_abs, hi=eb_abs)
