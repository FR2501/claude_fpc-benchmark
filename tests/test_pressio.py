import numpy as np
import pytest

from fpcbench import ErrorBound
from fpcbench.backends import pressio


def test_bound_keys_rejected_in_config():
    with pytest.raises(ValueError, match="belong to the experiment"):
        pressio.resolve_spec({"compressor_id": "sz3", "compressor_config": {"pressio:abs": 1e-3}})


def test_spec_resolution_needs_no_libpressio():
    r = pressio.resolve_spec({"compressor_id": "zfp"})
    assert r == {"component": "pressio", "schema_version": 1, "compressor_id": "zfp",
                 "early_config": {}, "compressor_config": {}}


@pytest.mark.skipif(not pressio.available(), reason="LibPressio Python bindings not installed")
@pytest.mark.parametrize("cid", ["sz3", "zfp"])
def test_roundtrip(cid):
    if cid not in pressio.supported_compressors():
        pytest.skip(f"{cid} not in this LibPressio build")
    x = np.random.default_rng(0).standard_normal((32, 32, 32)).cumsum(0).astype(np.float32)
    c = pressio.PressioCompressor({"compressor_id": cid})
    enc = c.compress(x, ErrorBound("abs", 1e-2))
    y = c.decompress(enc)
    assert np.abs(y - x).max() <= 1e-2
    assert c.versions()["pressio_versions"]


@pytest.mark.skipif(not pressio.available(), reason="LibPressio Python bindings not installed")
def test_shipped_experiment_configs_construct():
    """Every LibPressio compressor in experiments/*.yaml builds with this LibPressio
    (catches renamed or missing options before a long run)."""
    from pathlib import Path

    import yaml

    for p in sorted((Path(__file__).resolve().parents[1] / "experiments").glob("*.yaml")):
        for c in yaml.safe_load(p.read_text())["compressors"]:
            if "pressio" in c and c["pressio"]["compressor_id"] in pressio.supported_compressors():
                comp = pressio.PressioCompressor(c["pressio"])
                assert comp.supports("abs"), (p.name, c)
