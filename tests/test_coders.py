import numpy as np
import pytest

from fpcbench.pqe.coders import FixedWidthCoder, HuffmanCoder, HuffmanConfig


@pytest.mark.parametrize("coder", [HuffmanCoder(), HuffmanCoder(HuffmanConfig(table_bits=3)), FixedWidthCoder()])
@pytest.mark.parametrize(
    "symbols",
    [
        np.array([], dtype=np.uint32),
        np.array([7], dtype=np.uint32),
        np.full(1000, 32768, dtype=np.uint32),
        np.random.default_rng(0).integers(0, 70000, 5000).astype(np.uint32),
        # geometric: long codes, exercises the slow path beyond the lookup table
        (np.random.default_rng(1).geometric(0.5, 20000) + 32760).astype(np.uint32),
    ],
)
def test_roundtrip(coder, symbols):
    data = coder.encode_symbols(symbols)
    out = coder.decode_symbols(data, symbols.size)
    np.testing.assert_array_equal(out, symbols)


def test_huffman_beats_fixed_on_skewed_codes():
    s = (np.random.default_rng(2).geometric(0.7, 50000) + 32767).astype(np.uint32)
    assert len(HuffmanCoder().encode_symbols(s)) < 0.5 * len(FixedWidthCoder().encode_symbols(s))
