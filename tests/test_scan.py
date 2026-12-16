"""E7: scan-order coder (same codes, different serialization)."""

import numpy as np
import pytest

from fpcbench import ErrorBound, registry
from fpcbench.data import synthetic
from fpcbench.pqe import PQEPipeline
from fpcbench.pqe.scan import scan_permutation

SHAPES = [(37,), (8, 8), (13, 7), (4, 4, 4), (5, 9, 3)]
ORDERS = [dict(order="c"), dict(order="morton"), dict(order="hilbert"), dict(order="shuffle", seed=7)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("o", ORDERS)
def test_is_permutation(shape, o):
    p = scan_permutation(shape, **o)
    assert np.array_equal(np.sort(p), np.arange(int(np.prod(shape))))


@pytest.mark.parametrize("shape", [(8, 8), (16, 16), (4, 4, 4), (8, 8, 8), (4, 4, 4, 4)])
def test_hilbert_steps_to_a_neighbour_on_full_cubes(shape):
    c = np.array(np.unravel_index(scan_permutation(shape, "hilbert"), shape))
    assert np.abs(np.diff(c, axis=1)).sum(axis=0).max() == 1


def test_axes_order_is_transpose():
    shape = (3, 4, 5)
    a = np.arange(60).reshape(shape)
    p = scan_permutation(shape, "axes", axes=(2, 0, 1))
    np.testing.assert_array_equal(a.ravel()[p], a.transpose(2, 0, 1).ravel())
    np.testing.assert_array_equal(scan_permutation(shape, "axes", axes=(0, 1, 2)), np.arange(60))


def test_morton_2x2_blocks():
    np.testing.assert_array_equal(scan_permutation((4, 4), "morton")[:8], [0, 1, 4, 5, 2, 3, 6, 7])


@pytest.mark.parametrize("o", ORDERS + [dict(order="axes", axes=[2, 0, 1])])
@pytest.mark.parametrize("inner", ["fixed", "huffman"])
def test_roundtrip(o, inner):
    x = synthetic("smooth", (12, 17, 9), seed=5)
    p = PQEPipeline({"predictor": {"type": "lorenzo"}, "coder": {"type": "scan", "inner": {"type": inner}, **o},
                     "lossless": {"type": "zstd"}})
    eb = ErrorBound("rel", 1e-3)
    enc = p.compress(x, eb)
    ref = PQEPipeline({"predictor": {"type": "lorenzo"}, "coder": {"type": inner}, "lossless": {"type": "zstd"}})
    np.testing.assert_array_equal(p.decompress(enc), ref.decompress(ref.compress(x, eb)))


def test_order0_coder_is_order_invariant():
    x = synthetic("smooth", (20, 30, 10), seed=6)
    sizes = set()
    for o in ORDERS:
        p = PQEPipeline({"predictor": {"type": "lorenzo"}, "coder": {"type": "scan", "inner": "huffman", **o},
                         "lossless": {"type": "none"}})
        sizes.add(p.compress(x, ErrorBound("rel", 1e-3)).sections["bytes:codes"])
    assert len(sizes) == 1


def test_config_resolves_inner_and_validates():
    a = registry.resolve("coder", {"type": "scan", "order": "hilbert", "inner": "fixed"})
    b = registry.resolve("coder", {"type": "scan", "order": "hilbert", "inner": {"type": "fixed"}})
    assert a == b and a["inner"]["schema_version"] == 1
    with pytest.raises(ValueError):
        registry.resolve("coder", {"type": "scan", "order": "axes"})
    with pytest.raises(ValueError):
        registry.resolve("coder", {"type": "scan", "order": "axes", "axes": [0, 0]})
    with pytest.raises(ValueError):
        registry.resolve("coder", {"type": "scan", "inner": {"type": "scan"}})
