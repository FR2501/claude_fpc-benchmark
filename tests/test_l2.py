import math

import numpy as np
import pytest

from fpcbench import ErrorBound
from fpcbench.data import synthetic
from fpcbench.pqe import PQEPipeline
from fpcbench.pqe.l2 import (
    ErrorStats,
    RDOQuantizer,
    calibrate,
    mse_from_psnr,
    psnr,
    sz3_abs_from_l2,
    sz3_abs_from_psnr,
)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cap", [None, 1.0])
def test_rdoq_roundtrip_matches_encoder_stats(dtype, cap):
    x = synthetic("smooth", (20, 21, 22), seed=5, dtype=dtype)
    x[3, 4, 5] = np.nan
    st = ErrorStats()
    p = PQEPipeline({"quantizer": {"type": "rdoq", "linf_cap": cap}}, hooks=[st])
    w = 0.02
    enc = p.compress(x, ErrorBound("abs", w / 2))
    y = p.decompress(enc)
    fin = np.isfinite(x)
    e = y[fin].astype(np.float64) - x[fin].astype(np.float64)
    assert np.isnan(y[3, 4, 5])
    assert math.isclose(float(e @ e) / e.size, st.mse, rel_tol=1e-9)
    if cap is not None:
        assert np.abs(e).max() <= cap * w * (1 + 1e-6)


def test_rdoq_cap_half_step_equals_linear():
    x = synthetic("noise", (30, 30), seed=1)
    a = PQEPipeline({"quantizer": {"type": "linear"}}).loop
    b = PQEPipeline({"quantizer": {"type": "rdoq", "linf_cap": 0.5}}).loop
    from fpcbench.pqe.types import Field, StageContext

    ctx = StageContext(x.shape, x.dtype, 0.05)
    np.testing.assert_array_equal(a.forward(Field(x), ctx).codes, b.forward(Field(x), ctx).codes)


def test_rdoq_lambda_zero_is_rounding():
    x = synthetic("smooth", (16, 16, 16), seed=2)
    from fpcbench.pqe.types import Field, StageContext

    ctx = StageContext(x.shape, x.dtype, 1e-3)
    a = PQEPipeline().loop.forward(Field(x), ctx)
    b = PQEPipeline({"quantizer": {"type": "rdoq", "lambda_scale": 0.0}}).loop.forward(Field(x), ctx)
    np.testing.assert_array_equal(a.codes, b.codes)


def test_rdoq_saves_bits_at_low_rate():
    x = synthetic("smooth", (48, 48, 48), seed=0)
    w = 0.02
    bits = {}
    for q in ("linear", "rdoq"):
        bits[q] = PQEPipeline({"quantizer": {"type": q}}).compress(x, ErrorBound("abs", w / 2)).nbytes
    assert bits["rdoq"] < 0.9 * bits["linear"]


def test_rdoq_requires_begin():
    from fpcbench.pqe.types import Bound

    with pytest.raises(RuntimeError):
        RDOQuantizer().quantize(np.zeros(3), np.zeros(3), Bound(0.1, 0.1))


def test_sz3_conversions():
    # MSE = eb^2/3 for uniform errors: the L2 form is exact under that model
    n, l2 = 1000, 2.0
    eb = sz3_abs_from_l2(l2, n)
    assert math.isclose(math.sqrt(n * eb * eb / 3), l2)
    # PSNR form with threshold 0.99 -> MSE = eb^2 * (1 - 0.66) roughly
    eb = sz3_abs_from_psnr(60.0, 1.0)
    assert math.isclose(psnr(eb * eb * (1 - 2 / 3 * 0.99), 1.0), 60.0)
    assert math.isclose(psnr(mse_from_psnr(42.0, 3.0), 3.0), 42.0)


def test_calibrate_hits_target_on_monotone_curve():
    run = lambda w: (w * w / 12.0, -math.log2(w))
    target = 1e-4
    _, mse, _, ev = calibrate(run, target, w0=1.0, rtol=1e-3)
    assert mse <= target and mse >= target * (1 - 1e-3)
    assert ev < 30


def test_zero_predictor_roundtrip():
    x = synthetic("smooth", (12, 13, 14), seed=3)
    for q in ("linear", "rdoq"):
        p = PQEPipeline({"predictor": {"type": "zero"}, "quantizer": {"type": q}})
        y = p.decompress(p.compress(x, ErrorBound("abs", 1e-3)))
        e = y.astype(np.float64) - x
        if q == "linear":
            assert np.abs(e).max() <= 1e-3
        assert float((e * e).mean()) <= (2e-3) ** 2 / 3
