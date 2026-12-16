import io
import tarfile
from pathlib import Path

import numpy as np
import pytest
import yaml

from fpcbench.catalog import Catalog, ChecksumMismatch, catalog_dir, extract_members, read_checksums
from fpcbench.cli import main, refs_in_experiments
from fpcbench.data import DatasetSpec, load
from fpcbench.provenance import ProvenanceStore
from fpcbench.runner import Experiment, run_experiment

REPO = Path(__file__).resolve().parents[1]


def _arrays():
    rng = np.random.default_rng(0)
    return {"a.f32": rng.standard_normal((4, 6)).astype("<f4"), "b.f32": rng.standard_normal((4, 6)).astype("<f4")}


@pytest.fixture
def cat(tmp_path, monkeypatch):
    """A one-dataset catalog whose archive is a local tar.gz with a parent directory."""
    arch = tmp_path / "src" / "demo.tar.gz"
    arch.parent.mkdir()
    with tarfile.open(arch, "w:gz") as tf:
        for name, x in _arrays().items():
            data = x.tobytes()
            ti = tarfile.TarInfo(f"DEMO-4x6/{name}")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    cdir = tmp_path / "catalogs"
    cdir.mkdir()
    (cdir / "demo.yaml").write_text(yaml.safe_dump({
        "catalog": "demo", "schema_version": 1,
        "datasets": {"D": {"archive": arch.as_uri(), "dtype": "float32", "shape": [4, 6],
                           "fields": {"a": "a.f32", "b": "b.f32"}}},
    }))
    monkeypatch.setenv("FPCBENCH_CATALOGS", str(cdir))
    monkeypatch.setenv("FPCBENCH_DATA", str(tmp_path / "data"))
    return Catalog.load("demo")


def test_fetch_records_then_verifies(cat, tmp_path):
    paths = cat.fetch("D", log=lambda *_: None)
    assert [p.name for p in paths] == ["a.f32", "b.f32"]
    assert np.array_equal(np.fromfile(paths[0], "<f4").reshape(4, 6), _arrays()["a.f32"])
    sums = read_checksums(cat.checksum_path)
    assert set(sums) == {"archives/demo.tar.gz", "D/a.f32", "D/b.f32"}
    assert not (tmp_path / "data/demo/archives/demo.tar.gz").exists()  # removed after extraction
    # second fetch: files present, checksums verified
    log = []
    Catalog.load("demo").fetch("D", log=log.append)
    assert all("verified" in line for line in log)
    assert set(Catalog.load("demo").verify(log=lambda *_: None).values()) == {"verified"}


def test_tampered_file_detected(cat):
    p = cat.fetch("D", ["a"], log=lambda *_: None)[0]
    data = bytearray(p.read_bytes())
    data[0] ^= 1
    p.write_bytes(bytes(data))
    c2 = Catalog.load("demo")
    assert c2.verify(log=lambda *_: None)["demo:D/a"] == "MISMATCH"
    with pytest.raises(ChecksumMismatch):
        c2.fetch("D", ["a"], log=lambda *_: None)


def test_changed_archive_detected(cat, tmp_path):
    cat.fetch("D", ["a"], log=lambda *_: None)
    # pretend upstream replaced the archive: same name, different bytes
    sums = read_checksums(cat.checksum_path)
    sums["archives/demo.tar.gz"] = "0" * 64
    cat.checksum_path.write_text("".join(f"{v}  {k}\n" for k, v in sums.items()))
    with pytest.raises(ChecksumMismatch, match="archives/demo.tar.gz"):
        Catalog.load("demo").fetch("D", ["b"], log=lambda *_: None)


def test_missing_member_lists_archive_contents(tmp_path):
    arch = tmp_path / "x.tar"
    with tarfile.open(arch, "w") as tf:
        ti = tarfile.TarInfo("dir/other.f32")
        tf.addfile(ti, io.BytesIO(b""))
    with pytest.raises(FileNotFoundError, match="dir/other.f32"):
        extract_members(arch, {"want.f32": tmp_path / "w"}, log=lambda *_: None)


def test_member_paths_cannot_escape(tmp_path):
    arch = tmp_path / "evil.tar"
    with tarfile.open(arch, "w") as tf:
        ti = tarfile.TarInfo("../../etc/a.f32")
        ti.size = 3
        tf.addfile(ti, io.BytesIO(b"abc"))
    dest = tmp_path / "out" / "a.f32"
    extract_members(arch, {"a.f32": dest}, log=lambda *_: None)
    assert dest.read_bytes() == b"abc"
    assert not (tmp_path.parent.parent / "etc" / "a.f32").exists()


def test_ref_spec_and_subset(cat):
    cat.fetch("D", log=lambda *_: None)
    spec = DatasetSpec.model_validate({"ref": "demo:D/b", "subset": [[1, 3], [0, 6]]})
    assert spec.name == "b" and spec.dataset == "D" and spec.shape == (4, 6)
    assert spec.locator == "ref:demo:D/b:subset=1:3,0:6"
    assert spec.expected_sha256 == read_checksums(cat.checksum_path)["D/b.f32"]
    assert np.array_equal(load(spec), _arrays()["b.f32"][1:3])
    with pytest.raises(ValueError, match="come from the catalog"):
        DatasetSpec.model_validate({"ref": "demo:D/b", "shape": [4, 6]})
    with pytest.raises(ValueError, match="out of range"):
        DatasetSpec.model_validate({"ref": "demo:D/b", "subset": [[0, 5], [0, 6]]})


def _exp():
    return Experiment.model_validate({
        "name": "c",
        "datasets": [{"ref": "demo:D/a"}],
        "error_bounds": [{"mode": "rel", "value": 1e-2}],
        "compressors": [{"preset": "pqe/lorenzo-linear-zstd"}],
    })


def test_runner_verifies_catalog_checksum(cat, tmp_path, git_repo):
    p = cat.fetch("D", ["a"], log=lambda *_: None)[0]
    with ProvenanceStore(tmp_path / "ok.sqlite") as store:
        run_experiment(_exp(), store, repo=git_repo, pip_freeze=False, log=lambda *_: None)
        assert store.query("SELECT status FROM run")[0]["status"] == "ok"
        src = store.query("SELECT * FROM source_file")[0]
        assert src["dataset"] == "D" and src["origin_url"].startswith("file:")
    # spec hash does not depend on where the data lives
    h1 = _exp().resolved()
    p.write_bytes(p.read_bytes()[:-4] + b"\0\0\0\0")
    with ProvenanceStore(tmp_path / "bad.sqlite") as store:
        with pytest.raises(ChecksumMismatch):
            run_experiment(_exp(), store, repo=git_repo, pip_freeze=False, log=lambda *_: None)
    assert "path" not in h1["datasets"][0]


def test_cli_fetch_for_experiment(cat, tmp_path, capsys):
    e = tmp_path / "e.yaml"
    e.write_text(yaml.safe_dump({"name": "x", "datasets": [{"ref": "demo:D/b"}, {"name": "s", "synthetic": "noise",
                                                                                 "shape": [2]}]}))
    assert refs_in_experiments([e], "demo") == {"D": ["b"]}
    assert main(["data", "fetch", "--catalog", "demo", "--for", str(e)]) == 0
    assert (tmp_path / "data/demo/D/b.f32").exists() and not (tmp_path / "data/demo/D/a.f32").exists()
    assert main(["data", "verify", "--catalog", "demo"]) == 0
    main(["data", "list", "--catalog", "demo"])
    out = capsys.readouterr().out
    assert "demo:D/b" in out and "sha256 recorded" in out


def test_real_sdrbench_manifest_is_consistent(monkeypatch):
    monkeypatch.delenv("FPCBENCH_CATALOGS", raising=False)
    assert catalog_dir() == REPO / "datasets"
    c = Catalog.load("sdrbench")
    assert {"Hurricane-ISABEL", "Miranda", "CESM-ATM", "NYX"} <= set(c.datasets)
    assert c.field("Hurricane-ISABEL/Pf48").nbytes == 100_000_000
    assert c.field("Miranda/density").nbytes == 301_989_888
    assert c.field("CESM-ATM/CLDHGH").nbytes == 25_920_000
    for ds, d in c.datasets.items():
        assert d["archive"].startswith("https://")
        files = list(d["fields"].values())
        assert len(files) == len(set(files)), ds
    # every field the shipped experiments reference exists in the manifest
    for e in (REPO / "experiments").glob("*.yaml"):
        for ds, fields in refs_in_experiments([e], "sdrbench").items():
            for f in fields:
                c.field(f"{ds}/{f}")


def test_netcdf_catalog(tmp_path, monkeypatch):
    netcdf = pytest.importorskip("scipy.io")
    nc = tmp_path / "src" / "f.nc"
    nc.parent.mkdir()
    packed = np.arange(2 * 3 * 4 * 5, dtype=">i2").reshape(2, 3, 4, 5)
    with netcdf.netcdf_file(nc, "w") as f:
        for d, n in zip("abcd", packed.shape):
            f.createDimension(d, n)
        v = f.createVariable("u", ">i2", tuple("abcd"))
        v[:] = packed
        v.scale_factor = 0.5
        v.add_offset = 10.0
    cdir = tmp_path / "catalogs"
    cdir.mkdir()
    (cdir / "nc.yaml").write_text(yaml.safe_dump({
        "catalog": "nc", "datasets": {"N": {
            "archive": nc.as_uri(), "format": "netcdf3", "dtype": "float32", "shape": [6, 4, 5],
            "fields": {"u": {"variable": "u"},
                       "u0": {"variable": "u", "index": [[0, 1], [0, 3], [0, 4], [0, 5]], "shape": [3, 4, 5]}}}},
    }))
    monkeypatch.setenv("FPCBENCH_CATALOGS", str(cdir))
    monkeypatch.setenv("FPCBENCH_DATA", str(tmp_path / "data"))
    c = Catalog.load("nc")
    p_u, p_u0 = c.fetch("N", log=lambda *_: None)
    want = (packed.astype(np.float64) * 0.5 + 10).astype(np.float32)
    assert np.array_equal(np.fromfile(p_u, "<f4").reshape(6, 4, 5), want.reshape(6, 4, 5))
    assert np.array_equal(np.fromfile(p_u0, "<f4").reshape(3, 4, 5), want[0])
    assert set(read_checksums(c.checksum_path)) == {"archives/f.nc", "N/u.f32", "N/u0.f32"}
    spec = DatasetSpec.model_validate({"ref": "nc:N/u0"})
    assert spec.shape == (3, 4, 5) and np.array_equal(load(spec), want[0])


def test_xarray_catalog_pins_archives(monkeypatch):
    monkeypatch.delenv("FPCBENCH_CATALOGS", raising=False)
    c = Catalog.load("xarray")
    assert c.expected("archives/air_temperature.nc").startswith("c606b89c")
    assert c.field("era-interim/u").shape == (6, 241, 480)
    for e in c.fields.values():
        assert c.expected(e.relpath), f"{e.ref} has no recorded checksum"
