"""E6: PQE with a grid-aligned predictor equals direct quantization + an
integer transform (Theorem 1), and the checker attributes every exception."""

import numpy as np
import pytest

from fpcbench import ErrorBound
from fpcbench.data import synthetic
from fpcbench.equivalence import arms_from_experiment, check_field, lorenzo_difference

ARMS = {"lorenzo": {"type": "lorenzo", "order": 1}, "lorenzo2": {"type": "lorenzo", "order": 2}}


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("shape", [(50,), (9, 11), (5, 6, 7)])
def test_lorenzo_difference_is_the_predictor_residual(order, shape):
    from fpcbench.pqe.predictor import _lorenzo_coeffs

    k = np.random.default_rng(0).integers(-50, 50, size=shape)
    pad = np.pad(k, [(2, 0)] * len(shape))
    pred = np.zeros(shape, dtype=np.int64)
    for off, w in _lorenzo_coeffs(len(shape), order):
        sl = tuple(slice(2 + o, 2 + o + n) for o, n in zip(off, shape))
        pred += w * pad[sl]
    np.testing.assert_array_equal(lorenzo_difference(k, order), k - pred)


@pytest.mark.parametrize("shape", [(400,), (30, 40), (10, 12, 14)])
def test_exact_when_arithmetic_is_exact(shape):
    """Dyadic bin width and dyadic values away from ties: every float operation
    in the loop is exact, so the theorem must hold bit for bit."""
    rng = np.random.default_rng(1)
    delta = 2.0**-3
    k = np.cumsum(rng.integers(-3, 4, size=shape), axis=-1)
    u = rng.choice([-3, -2, -1, 0, 1, 2, 3], size=shape) / 8.0  # never a tie
    x = (delta * (k + u)).astype(np.float64)
    for r in check_field(x, ErrorBound("abs", delta / 2), ARMS):
        assert r.outliers_zero == r.outliers_arm == 0
        assert r.recon_bit_identical == r.points, r
        assert r.codes_ne_Dk == 0 and r.grid_flips == 0 and r.max_drift == 0.0
        assert r.bound_violations == 0


def test_float64_lorenzo1_codes_match_at_moderate_bounds():
    x = synthetic("smooth", (60, 70), seed=2, dtype=np.float64) * 100 + 300
    for rel in (1e-2, 1e-4):
        (r,) = check_field(x, ErrorBound("rel", rel), {"lorenzo": ARMS["lorenzo"]})
        assert r.codes_ne_Dk == 0 and r.grid_flips == 0
        assert r.max_drift < 1e-6  # ulp-level only
        assert r.bound_violations == 0


def test_bin_limit_outliers_are_attributed():
    x = synthetic("smooth", (20, 20), seed=4, dtype=np.float64) + 1000.0
    (r,) = check_field(x, ErrorBound("abs", 1e-3), {"lorenzo": ARMS["lorenzo"]}, bins=2**12)
    assert r.outliers_zero == r.outliers_zero_bin_limit == r.points  # |k| ~ 5e5 > 2^11
    assert r.outliers_arm < r.points  # Lorenzo residuals fit (but its first point does not)
    assert r.bound_violations == 0


def test_float32_drift_is_reported_and_bound_holds():
    x = synthetic("smooth", (30, 40, 50), seed=1, dtype=np.float32) * 100 + 300
    res = check_field(x, ErrorBound("rel", 1e-4), ARMS)
    assert all(r.bound_violations == 0 for r in res)
    # the float32 lattice drift is what breaks code identity here
    assert any(r.grid_flips > 0 and r.codes_ne_Dk > 0 for r in res)


def test_arms_from_experiment():
    comps = [
        {"name": "zero | fixed", "pqe": {"predictor": {"type": "zero"}}},
        {"name": "lorenzo | fixed", "pqe": {"predictor": {"type": "lorenzo", "order": 1}}},
        {"name": "lorenzo | fixed+bsc", "pqe": {"predictor": {"type": "lorenzo", "order": 1}}},
        {"name": "lorenzo2 | fixed", "pqe": {"predictor": {"type": "lorenzo", "order": 2}}},
    ]
    assert arms_from_experiment(comps) == {"lorenzo": {"type": "lorenzo", "order": 1},
                                           "lorenzo2": {"type": "lorenzo", "order": 2}}
