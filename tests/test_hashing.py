import numpy as np
import pytest

from fpcbench.hashing import canonical_json, config_hash, sha256_array


def test_key_order_and_float_spelling_do_not_matter():
    assert config_hash({"a": 1e-3, "b": [1, 2]}) == config_hash({"b": [1, 2], "a": 0.001})


def test_float_int_and_string_are_distinct():
    hashes = {config_hash({"v": v}) for v in (1, 1.0, "1", "0x1.0000000000000p+0", True)}
    assert len(hashes) == 5


def test_canonical_json_is_compact_and_sorted():
    assert canonical_json({"b": 1, "a": None}) == '{"a":null,"b":1}'


def test_non_string_keys_rejected():
    with pytest.raises(TypeError):
        canonical_json({1: 2})


def test_array_hash_ignores_byte_order_and_layout():
    x = np.arange(12, dtype="<f4").reshape(3, 4)
    assert sha256_array(x) == sha256_array(x.astype(">f4"))
    assert sha256_array(x) == sha256_array(np.asfortranarray(x))


def test_array_hash_sees_shape_and_dtype():
    x = np.arange(12, dtype="<f4")
    assert sha256_array(x) != sha256_array(x.reshape(3, 4))
    assert sha256_array(x) != sha256_array(x.astype("<f8"))
