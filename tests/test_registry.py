import pytest
from pydantic import ValidationError

from fpcbench import registry
from fpcbench.factory import apply_overrides, make_compressor, resolve_compressor_spec
from fpcbench.pqe import PQEPipeline


def test_resolve_fills_defaults():
    assert registry.resolve("quantizer", {"type": "linear"}) == {
        "type": "linear", "schema_version": 1, "bins": 65536,
    }
    assert registry.resolve("quantizer", "linear") == registry.resolve("quantizer", {"type": "linear", "bins": 65536})


def test_unknown_parameter_rejected():
    with pytest.raises(ValidationError):
        registry.resolve("quantizer", {"type": "linear", "binz": 3})


def test_unknown_component_rejected():
    with pytest.raises(KeyError):
        registry.resolve("predictor", {"type": "nope"})


def test_schema_version_mismatch_rejected():
    with pytest.raises(ValueError):
        registry.resolve("quantizer", {"type": "linear", "schema_version": 99})


def test_missing_backend_falls_back_to_reference():
    p = registry.build("predictor", {"type": "lorenzo"}, backend="numba")
    assert p.backend == "reference"


def test_preset_plus_override_hashes_like_explicit_config():
    a = make_compressor({"preset": "pqe/lorenzo-linear-huffman-zstd", "override": {"quantizer.bins": 1024}})
    b = PQEPipeline({"quantizer": {"type": "linear", "bins": 1024}})
    assert a.config_hash() == b.config_hash()
    assert resolve_compressor_spec({"pqe": {"quantizer": {"type": "linear", "bins": 1024}}}) == a.config()


def test_type_override_drops_old_params():
    out = apply_overrides({"coder": {"type": "huffman", "table_bits": 10}}, {"coder.type": "fixed"})
    assert out["coder"] == {"type": "fixed"}


def test_list_components():
    assert "lorenzo" in registry.names("predictor")
    assert registry.backends("predictor", "lorenzo") == ["reference"]
