"""SZ3-style interpolation: traversal, predictor, level-wise bounds."""

from __future__ import annotations

import numpy as np
import pytest
from sz3_interp_oracle import sz3_interp

from fpcbench.errorbound import ErrorBound
from fpcbench.pqe import PQEPipeline, PQLoop, interpolation
from fpcbench.pqe.interpolation import InterpolationTraversal, interpolation_plan
from fpcbench.pqe.types import Field, StageContext, Wave


def _field(shape, seed=0):
    rng = np.random.default_rng(seed)
    g = np.meshgrid(*[np.linspace(0, 3, n) for n in shape], indexing="ij")
    return sum(np.sin((k + 1.3) * gi) for k, gi in enumerate(g)) + 0.05 * rng.standard_normal(shape)


def _cfg(method="cubic", alpha=1.25, beta=2.0, coder="huffman", lossless="zstd", precision="float64", **trav):
    return {
        "predictor": {"type": "interp", "method": method, "precision": precision},
        "traversal": {"type": "interpolation", **trav},
        "bound_policy": {"type": "interp_levelwise", "alpha": alpha, "beta": beta},
        "quantizer": {"type": "linear", "bins": 65536},
        "coder": {"type": coder},
        "lossless": {"type": lossless},
    }


def _codes(p: PQEPipeline, x: np.ndarray, eb: float) -> np.ndarray:
    return p.loop.forward(Field(x), StageContext(x.shape, x.dtype, eb)).codes


@pytest.mark.parametrize(
    "shape,trav",
    [
        ((5000,), {}),                      # 1-D: anchors at 4096, old boundary rules
        ((70, 150), {}),                    # 2-D: anchors at 128
        ((70, 150), {"direction": 1}),
        ((19, 40, 37), {}),                 # 3-D: anchors at 32, blocks of 32
        ((19, 40, 37), {"direction": 5}),
        ((19, 40, 37), {"anchor_stride": 8}),
        ((33, 34, 35), {"anchor_stride": 0}),  # no anchors: origin predicted as 0
        ((9, 10, 11, 18), {}),              # 4-D
        ((1, 17, 1), {}),                   # degenerate axes
    ],
)
@pytest.mark.parametrize("method", ["linear", "cubic"])
@pytest.mark.parametrize("ab", [(1.25, 2.0), (1.0, 1.0)])
def test_codes_match_scalar_sz3_port(shape, trav, method, ab):
    """Same codes as a literal port of SZ3's loops (blocks, boundary branches, eb per level)."""
    x = _field(shape)
    eb = 1e-3 * float(x.max() - x.min())
    want, want_rec = sz3_interp(x, eb, method=method, alpha=ab[0], beta=ab[1], **trav)
    p = PQEPipeline(_cfg(method, *ab, **trav), debug=True)
    np.testing.assert_array_equal(_codes(p, x, eb), want)
    np.testing.assert_array_equal(p.loop.last_reconstruction, want_rec)


@pytest.mark.parametrize("order", ["raster", "traversal"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("precision", ["float64", "field"])
def test_roundtrip_and_bound(order, dtype, precision):
    x = _field((23, 41, 66), seed=3).astype(dtype)
    eb = 1e-4 * float(x.max() - x.min())
    p = PQEPipeline(_cfg(code_order=order, precision=precision), debug=True)
    enc, rec = p.compress_with_reconstruction(x, ErrorBound("abs", eb))
    out = p.decompress(enc)
    np.testing.assert_array_equal(out, rec)
    assert np.abs(out.astype(np.float64) - x).max() <= eb


def test_bsc_backend_roundtrip():
    from fpcbench.backends import libbsc

    if not libbsc.available():
        pytest.skip("libbsc not built (scripts/build-libbsc.sh)")
    x = _field((20, 30, 40)).astype(np.float32)
    p = PQEPipeline(_cfg(coder="fixed", lossless="bsc", code_order="traversal"))
    enc = p.compress(x, ErrorBound("rel", 1e-3))
    assert np.abs(p.decompress(enc) - x).max() <= 1e-3 * float(x.max() - x.min())


def test_traversal_order_changes_only_the_stream():
    x = _field((30, 50)).astype(np.float32)
    eb = 1e-3
    a = PQEPipeline(_cfg(coder="fixed", lossless="none"))
    b = PQEPipeline(_cfg(coder="fixed", lossless="none", code_order="traversal"))
    ca, cb = _codes(a, x, eb), _codes(b, x, eb)
    assert not np.array_equal(ca, cb)
    assert np.array_equal(np.sort(ca.ravel()), np.sort(cb.ravel()))
    np.testing.assert_array_equal(a.loop.last_reconstruction, b.loop.last_reconstruction)


def test_uniform_bound_policy_quantizes_anchors():
    x = _field((10, 40, 40)).astype(np.float32)
    cfg = _cfg()
    cfg["bound_policy"] = {"type": "uniform"}
    p = PQEPipeline(cfg, debug=True)
    enc = p.compress(x, ErrorBound("rel", 1e-2))
    assert np.abs(p.decompress(enc) - x).max() <= 1e-2 * float(x.max() - x.min())


@pytest.mark.parametrize("shape", [(1,), (2,), (7,), (5000,), (3, 1), (70, 150), (2, 3, 4), (19, 40, 37), (33, 65, 17), (5, 6, 7, 18)])
@pytest.mark.parametrize("trav", [{}, {"anchor_stride": 0}, {"block_size": 0}, {"direction": 1}])
def test_traversal_visits_every_point_once(shape, trav):
    if trav.get("direction", 0) >= np.prod(range(1, len(shape) + 1)):
        with pytest.raises(ValueError, match="direction"):
            list(InterpolationTraversal(InterpolationTraversal.Config(**trav)).waves(shape))
        return
    t = InterpolationTraversal(InterpolationTraversal.Config(**trav))
    t.wave_order(shape)  # raises on double visits or misses
    assert np.array_equal(np.sort(t.visit_order(shape)), np.arange(int(np.prod(shape))))


def test_wave_splitting_changes_nothing(monkeypatch):
    x = _field((40, 50, 60))
    eb = 1e-3
    want = _codes(PQEPipeline(_cfg()), x, eb)
    monkeypatch.setattr(interpolation, "MAX_WAVE_POINTS", 97)
    t = InterpolationTraversal()
    assert max(w.size for w in t.waves(x.shape)) <= 97
    np.testing.assert_array_equal(_codes(PQEPipeline(_cfg()), x, eb), want)


def test_plan_matches_sz3():
    assert interpolation_plan((100, 500, 500), -1) == (32, 5)   # ceil(log2 500)=9 -> log2(32)+1=6 -> 5
    assert interpolation_plan((1800, 3600), -1) == (128, 7)
    assert interpolation_plan((20, 30, 32), -1) == (0, 5)       # no dim > 32: no anchors
    assert interpolation_plan((20, 30, 32), 0) == (0, 5)
    with pytest.raises(ValueError):
        interpolation_plan((100,), 24)


def test_lattice_wave_shape():
    w = Wave((slice(0, 10, 4), slice(1, 2, 1), np.array([3, 5, 9])), lattice=True)
    assert w.shape == (3, 1, 3) and w.size == 9


def test_mismatched_predictor_and_traversal_are_refused():
    from fpcbench import registry

    lor_on_interp = PQLoop(
        registry.build("predictor", {"type": "lorenzo"}),
        registry.build("quantizer", {"type": "linear"}),
        InterpolationTraversal(),
    )
    with pytest.raises(ValueError, match="not reconstructed yet"):
        lor_on_interp.validate_stencil((9, 9, 9))
    interp_on_hyper = PQLoop(
        registry.build("predictor", {"type": "interp"}),
        registry.build("quantizer", {"type": "linear"}),
        registry.build("traversal", {"type": "hyperplane"}),
    )
    with pytest.raises(ValueError, match="interpolation"):
        interp_on_hyper.validate_stencil((5, 5))
