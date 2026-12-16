import numpy as np
import pytest

from fpcbench import ErrorBound
from fpcbench.data import synthetic
from fpcbench.pqe import OUTLIER, Bound, PQEPipeline, PQLoop, PQStats
from fpcbench.pqe.bounds import BoundPolicy
from fpcbench.pqe.predictor import Lorenzo, LorenzoConfig, PaddedBuffer
from fpcbench.pqe.quantizer import LinearConfig, LinearQuantizer
from fpcbench.pqe.traversal import Hyperplane, Raster, Traversal
from fpcbench.pqe.types import Field, StageContext, Wave


def _check(x, y, eb_abs):
    assert y.shape == x.shape and y.dtype == x.dtype
    fin = np.isfinite(x)
    err = np.abs(y[fin].astype(np.float64) - x[fin].astype(np.float64))
    assert err.max(initial=0.0) <= eb_abs
    np.testing.assert_array_equal(y[~fin], x[~fin])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(1000,), (40, 50), (12, 13, 14), (5, 6, 7, 8)])
@pytest.mark.parametrize("kind", ["smooth", "noise", "step"])
def test_bound_holds(dtype, shape, kind):
    x = synthetic(kind, shape, seed=3, dtype=dtype)
    p = PQEPipeline(debug=True)
    for rel in (1e-1, 1e-3, 1e-6):
        eb = ErrorBound("rel", rel)
        enc = p.compress(x, eb)
        _check(x, p.decompress(enc), eb.to_abs(x))


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("coder", ["huffman", "fixed"])
@pytest.mark.parametrize("lossless", ["none", "zstd", "zlib"])
def test_component_combinations(order, coder, lossless):
    x = synthetic("smooth", (30, 31, 32), seed=0)
    p = PQEPipeline({"predictor": {"type": "lorenzo", "order": order}, "coder": {"type": coder},
                     "lossless": {"type": lossless}})
    enc = p.compress(x, ErrorBound("abs", 1e-3))
    _check(x, p.decompress(enc), 1e-3)


def test_smooth_data_compresses():
    x = synthetic("smooth", (64, 64, 64), seed=0)
    enc = PQEPipeline().compress(x, ErrorBound("rel", 1e-3))
    assert x.nbytes / enc.nbytes > 5


def test_lorenzo_weights():
    # 2D order 1: a + b - c ; 1D order 2: 2 x[i-1] - x[i-2]
    assert dict(Lorenzo()._coeffs(2)) == {(-1, 0): 1, (0, -1): 1, (-1, -1): -1}
    assert dict(Lorenzo(LorenzoConfig(order=2))._coeffs(1)) == {(-1,): 2, (-2,): -1}


def test_lorenzo_exact_on_linear_field():
    # Order-2 Lorenzo predicts linear ramps exactly (away from the border)
    x = np.add.outer(np.arange(20.0), 2 * np.arange(20.0))
    st = PQStats()
    loop = PQLoop(Lorenzo(LorenzoConfig(order=2)), LinearQuantizer(), Hyperplane(), hooks=[st])
    q = loop.forward(Field(x), StageContext(x.shape, x.dtype, 1e-6))
    assert np.count_nonzero(q.codes[2:, 2:] != LinearQuantizer().radius) == 0


def test_raster_and_hyperplane_agree():
    """Wave batching must not change the result: one point per wave is the oracle."""
    x = synthetic("noise", (7, 9, 5), seed=4)
    ctx = StageContext(x.shape, x.dtype, 0.05)
    a = PQLoop(Lorenzo(), LinearQuantizer(), Hyperplane()).forward(Field(x), ctx)
    b = PQLoop(Lorenzo(), LinearQuantizer(), Raster()).forward(Field(x), ctx)
    np.testing.assert_array_equal(a.codes, b.codes)
    np.testing.assert_array_equal(a.outliers, b.outliers)


def test_nonfinite_values_are_outliers():
    x = synthetic("smooth", (20, 20), seed=1).astype(np.float64)
    x[3, 4] = np.nan
    x[5, 5] = np.inf
    x[7, 1] = -np.inf
    p = PQEPipeline(debug=True)
    y = p.decompress(p.compress(x, ErrorBound("abs", 1e-2)))
    _check(x, y, 1e-2)


def test_zero_bound_is_lossless():
    x = synthetic("noise", (500,), seed=2)
    p = PQEPipeline()
    y = p.decompress(p.compress(x, ErrorBound("abs", 0.0)))
    np.testing.assert_array_equal(x, y)


def test_constant_field():
    x = np.full((16, 16), 3.25, dtype=np.float32)
    p = PQEPipeline()
    enc = p.compress(x, ErrorBound("rel", 1e-3))  # value range 0 -> eb 0
    np.testing.assert_array_equal(p.decompress(enc), x)


def test_small_bins_create_outliers_but_keep_bound():
    x = synthetic("noise", (2000,), seed=5)
    p = PQEPipeline({"quantizer": {"type": "linear", "bins": 4}})
    _check(x, p.decompress(p.compress(x, ErrorBound("abs", 1e-3))), 1e-3)


def test_float32_rounding_is_caught():
    # Huge magnitude, tiny bound: float32 rounding of the reconstruction would
    # break the bound; the quantizer must turn those points into outliers.
    x = (1e6 + synthetic("noise", (3000,), seed=6)).astype(np.float32)
    p = PQEPipeline(debug=True)
    _check(x, p.decompress(p.compress(x, ErrorBound("abs", 0.04))), 0.04)


def test_payload_from_other_config_rejected():
    x = synthetic("smooth", (100,))
    enc = PQEPipeline().compress(x, ErrorBound("abs", 1e-3))
    with pytest.raises(ValueError):
        PQEPipeline({"quantizer": {"type": "linear", "bins": 1024}}).decompress(enc)


def test_compression_is_deterministic():
    x = synthetic("smooth", (32, 32, 32), seed=8)
    a = PQEPipeline().compress(x, ErrorBound("rel", 1e-4)).payload
    b = PQEPipeline().compress(x, ErrorBound("rel", 1e-4)).payload
    assert a == b


def test_side_info_is_counted():
    x = synthetic("noise", (1000,), seed=9)
    enc = PQEPipeline({"lossless": {"type": "none"}, "quantizer": {"type": "linear", "bins": 16}}).compress(
        x, ErrorBound("abs", 1e-3)
    )
    sizes = enc.sections
    # header + section container overhead + sections == payload
    assert sizes["bytes:outliers"] > 0
    assert enc.nbytes >= sum(sizes.values())


def test_pw_rel_not_supported_yet():
    with pytest.raises(NotImplementedError):
        PQEPipeline().compress(np.ones(10, np.float32), ErrorBound("pw_rel", 1e-2))


class _ReverseRaster(Traversal):
    registry_name = "reverse-test"

    def waves(self, shape):
        n = int(np.prod(shape))
        for flat in reversed(range(n)):
            yield Wave(idx=np.unravel_index(np.array([flat]), shape))


def test_stencil_traversal_mismatch_detected():
    loop = PQLoop(Lorenzo(), LinearQuantizer(), _ReverseRaster())
    x = np.zeros((4, 4))
    with pytest.raises(ValueError, match="not reconstructed yet"):
        loop.forward(Field(x), StageContext(x.shape, x.dtype, 0.1))


class _Asymmetric(BoundPolicy):
    registry_name = "asym-test"

    def bound(self, wave, recon, state, eb_abs):
        return Bound(lo=0.0, hi=eb_abs)  # reconstruction may only be >= x


def test_asymmetric_bound():
    x = synthetic("noise", (40, 40), seed=10).astype(np.float64)
    ctx = StageContext(x.shape, x.dtype, 0.01)
    loop = PQLoop(Lorenzo(), LinearQuantizer(), Hyperplane(), bound_policy=_Asymmetric(), debug=True)
    q = loop.forward(Field(x), ctx)
    y = loop.inverse(q, ctx).data
    d = y - x
    assert d.min() >= 0.0 and d.max() <= 0.01


class _TooLoose(BoundPolicy):
    registry_name = "loose-test"

    def bound(self, wave, recon, state, eb_abs):
        return Bound(lo=2 * eb_abs, hi=2 * eb_abs)


def test_policy_cannot_exceed_global_bound():
    x = np.zeros((5, 5))
    loop = PQLoop(Lorenzo(), LinearQuantizer(), Hyperplane(), bound_policy=_TooLoose())
    with pytest.raises(ValueError, match="outside"):
        loop.forward(Field(x), StageContext(x.shape, x.dtype, 0.1))


def test_pqstats_hook():
    x = synthetic("smooth", (32, 32), seed=11)
    st = PQStats()
    PQEPipeline(hooks=[st]).compress(x, ErrorBound("rel", 1e-3))
    m = st.metrics()
    assert m["stage:points"] == x.size
    assert 0 <= m["stage:outlier_fraction"] < 0.01
    assert 0 < m["stage:code_entropy_bits"] < 16
    assert m["stage:max_error_over_bound"] <= 1.0


def test_padded_buffer_reads_zero_outside():
    b = PaddedBuffer.for_stencil((3, 3), np.float64, [(-1, 0), (0, -1)])
    b.interior[...] = 1.0
    idx = (np.array([0]), np.array([0]))
    assert b.gather(idx, (-1, 0))[0] == 0.0
    assert b.gather(idx)[0] == 1.0


def test_zero_predictor_is_direct_quantization():
    from fpcbench import ErrorBound
    from fpcbench.factory import make_compressor

    x = np.random.default_rng(5).standard_normal((9, 10, 11)).astype(np.float32)
    c = make_compressor({"pqe": {"predictor": {"type": "zero"}, "quantizer": {"type": "linear", "bins": 2**24}}})
    enc = c.compress(x, ErrorBound("abs", 1e-2))
    y = c.decompress(enc)
    assert np.abs(y.astype(np.float64) - x).max() <= 1e-2
    # codes are round(x / 2eb), i.e. the values themselves on the quantization grid
    q = np.rint(x.astype(np.float64) / 2e-2)
    assert np.allclose(y, q * 2e-2, atol=1e-6)
