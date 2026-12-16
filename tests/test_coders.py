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


@pytest.mark.parametrize("spec", [{"type": "gzip"}, {"type": "bzip2"}, {"type": "bzip2", "level": 1},
                                  {"type": "bsc"}, {"type": "bsc", "block_mb": 1, "coder": "qlfc_adaptive"},
                                  {"type": "bsc", "lzp_hash_bits": 0, "lzp_min_len": 0, "sorter": "st4"}])
def test_lossless_roundtrip_and_determinism(spec):
    from fpcbench import registry

    if spec["type"] == "bsc":
        from fpcbench.backends import libbsc

        if not libbsc.available():
            pytest.skip("libbsc not built (scripts/build-libbsc.sh)")
    c = registry.build("lossless", spec)
    rng = np.random.default_rng(0)
    for data in (b"", b"x", rng.integers(0, 3, 1_500_000).astype(np.uint8).tobytes(), bytes(2_200_000)):
        enc = c.compress(data)
        assert c.decompress(enc) == data
        assert registry.build("lossless", spec).compress(data) == enc
    if spec["type"] == "bsc":
        v = c.versions()
        assert v["libbsc"] and len(v["libbsc_sha256"]) == 64


def test_bsc_config_validated():
    from pydantic import ValidationError

    from fpcbench import registry

    with pytest.raises(ValidationError):
        registry.resolve("lossless", {"type": "bsc", "lzp_hash_bits": 5})
