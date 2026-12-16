"""LibPressio adapter logic, against a fake ``libpressio`` module."""

import numpy as np
import pytest

from fpcbench import ErrorBound
from fpcbench.backends import pressio
from fpcbench.provenance import ProvenanceStore, build_for
from fpcbench.runner import Experiment, run_experiment

import fake_libpressio


@pytest.fixture
def fake(monkeypatch):
    return fake_libpressio.install(monkeypatch)


def test_roundtrip_respects_bound(fake):
    c = pressio.PressioCompressor({"compressor_id": "fakesz"}, name="f")
    x = np.random.default_rng(0).standard_normal((20, 30))
    enc = c.compress(x, ErrorBound("abs", 1e-2))
    assert isinstance(enc.payload, bytes) and enc.nbytes > 0
    y = c.decompress(enc)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert np.abs(y - x).max() <= 1e-2 * (1 + 1e-12)
    assert c._c.calls[-1] == {"pressio:abs": 1e-2}


def test_unknown_option_rejected(fake):
    with pytest.raises(ValueError, match="unknown options"):
        pressio.PressioCompressor({"compressor_id": "fakesz", "compressor_config": {"fakesz:nope": 1}})
    pressio.PressioCompressor({"compressor_id": "fakesz", "compressor_config": {"fakesz:mode": 1}})


def test_compressor_without_abs_bound_refuses(fake):
    c = pressio.PressioCompressor({"compressor_id": "fakeprec"})
    assert not c.supports("abs")
    with pytest.raises(ValueError, match="does not take pressio:abs"):
        c.compress(np.zeros((4, 4)), ErrorBound("abs", 1e-3))


def test_versions_come_from_compile_config(fake):
    c = pressio.PressioCompressor({"compressor_id": "fakesz"})
    v = c.versions()
    assert v["pressio_versions"]["pressio:version"] == "1.2.3"
    assert v["libpressio"] == "1.0.6"
    b = build_for(c)
    assert b.backend == "libpressio" and b.version == "1.2.3" and b.version_tuple == [0, 1, 2, 3]
    assert b.libpressio_ver == "1.0.6"


def test_metrics_pass_bytes(fake):
    x = np.ones((4, 4))
    m = pressio.pressio_metrics(x, b"abc", x + 0.5)
    assert m["error_stat:max_error"] == 0.5 and m["size:compressed_size"] == 3


def test_runner_with_pressio_bounds_and_targets(fake, tmp_path, git_repo):
    exp = Experiment.model_validate({
        "name": "fake",
        "datasets": [{"name": "s", "synthetic": "smooth", "shape": [24, 24], "dtype": "float64"}],
        "error_bounds": [{"mode": "rel", "value": [1e-2, 1e-3]}],
        "targets": [{"value": 50, "strategy": "convert"}, {"value": 50, "strategy": "search"}],
        "compressors": [{"name": "fz", "pressio": {"compressor_id": "fakesz"}},
                        {"name": "fp", "pressio": {"compressor_id": "fakeprec"}}],
    })
    with ProvenanceStore(tmp_path / "p.sqlite") as store:
        run_experiment(exp, store, repo=git_repo, pip_freeze=False, log=lambda *_: None)
        rows = store.query("SELECT r.status, r.eb_mode, m.value_json FROM run r JOIN metric m "
                           "ON m.run_id = r.run_id AND m.name = 'info:compressor'")
    by = {}
    for r in rows:
        by.setdefault(r["value_json"], []).append((r["eb_mode"], r["status"]))
    assert {s for _, s in by['"fz"']} == {"ok"}
    assert {m for m, _ in by['"fz"']} == {"rel", "psnr/convert", "psnr/search"}
    assert {s for _, s in by['"fp"']} == {"error"}  # no abs bound: refused, recorded
