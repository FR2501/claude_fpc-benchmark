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
        files = [e.file for e in c.dataset_fields(ds)]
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


def test_full_sdrbench_catalog(monkeypatch):
    """The generated part: every SDRBench dataset, pinned checksums, kinds for filtering."""
    monkeypatch.delenv("FPCBENCH_CATALOGS", raising=False)
    c = Catalog.load("sdrbench")
    for ds in ("SCALE-LETKF", "QMCPACK", "S3D", "EXAALT", "HACC-medium", "NWChem", "EXAFEL", "XGC",
               "Miranda-big", "Basilisk-1024", "CESM-ATM-3D", "Hurricane-ISABEL-P", "NYX-log", "Brown"):
        assert ds in c.datasets, ds
    # the four hand-written datasets keep exactly their fields (E1-full/E4-full count them)
    assert [len(c.datasets[d]["fields"]) for d in ("Hurricane-ISABEL", "Miranda", "CESM-ATM", "NYX")] == [20, 7, 18, 6]
    assert len(c.datasets["CESM-ATM"]["fields"]) + len(c.datasets["CESM-ATM-extra"]["fields"]) == 79
    for e in c.fields.values():
        pinned = c.expected(e.source_relpath) if e.source and e.source_relpath and c.expected(e.source_relpath) \
            else c.expected(e.relpath)
        if e.dataset == "Brown" or e.ref == "sdrbench:QMCPACK/einspline_pre":
            continue  # not mirrored / derived by a transpose: trust on first use
        assert pinned, f"{e.ref} has no pinned checksum"
    assert c.field("S3D/T_1.1000E-03").component == 6
    assert c.field("S3D/T_1.1000E-03").shape == (500, 500, 500)
    assert c.field("QMCPACK/einspline_pre").shape == (288, 115, 69, 69)
    assert c.field("HACC-medium/xx").kind == "particle"
    assert c.field("EXAALT-copper-1/x").kind == "trajectory"
    assert c.field("XGC/mesh_rz").kind == "aux"
    assert c.field("EXAFEL-raw/raw").dtype == "uint16"
    grid = c.fields_of_kind("grid")
    assert grid and all(e.kind == "grid" and e.dtype in ("float32", "float64") for e in grid)
    assert not any(e.dataset.startswith(("HACC", "EXAALT", "XGC")) for e in grid)
    for d in c.datasets.values():
        if "hf" in d:
            assert len(d["hf"]["revision"]) == 40 and len(d["archive_md5"]) == 32


def test_generated_section_is_up_to_date(tmp_path):
    """Re-running the generator on the shipped manifest's own head reproduces it (when the
    sdrbench catalog.json is at hand; it is not vendored)."""
    import os

    src = os.environ.get("SDRBENCH_CATALOG_JSON")
    if not src:
        pytest.skip("set SDRBENCH_CATALOG_JSON to the sdrbench package's catalog.json")
    import shutil
    import subprocess
    import sys

    m = tmp_path / "sdrbench.yaml"
    shutil.copy(REPO / "datasets/sdrbench.yaml", m)
    shutil.copy(REPO / "datasets/sdrbench.sha256", tmp_path / "sdrbench.sha256")
    subprocess.run([sys.executable, str(REPO / "scripts/gen-sdrbench-catalog.py"), src, "--manifest", str(m)],
                   check=True)
    assert m.read_text() == (REPO / "datasets/sdrbench.yaml").read_text()
    assert (tmp_path / "sdrbench.sha256").read_text() == (REPO / "datasets/sdrbench.sha256").read_text()


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    """A catalog with a fake Hugging Face mirror (file:// URLs), a stacked file split
    into components, a transposed field and pinned checksums."""
    import hashlib

    rng = np.random.default_rng(1)
    stack = rng.standard_normal((3, 4, 5)).astype("<f8")
    orig = rng.standard_normal((2, 3, 4)).astype("<f4")
    hf = tmp_path / "hf"
    (hf / "org/demo/resolve/abc/fold").mkdir(parents=True)
    (hf / "org/demo/resolve/abc/fold/stack.d64").write_bytes(stack.tobytes())
    (hf / "org/demo/resolve/abc/fold/orig.f32").write_bytes(orig.tobytes())
    monkeypatch.setattr("fpcbench.catalog.HF_BASE", hf.as_uri())
    cdir = tmp_path / "catalogs"
    cdir.mkdir()
    (cdir / "m.yaml").write_text(yaml.safe_dump({"catalog": "m", "datasets": {"D": {
        "archive": "https://example.invalid/none.tar.gz", "hf": {"repo": "org/demo", "revision": "abc", "folder": "fold"},
        "dtype": "float64", "shape": [4, 5],
        "fields": {
            "s0": {"file": "stack.d64", "file_shape": [3, 4, 5], "component": 0},
            "s2": {"file": "stack.d64", "file_shape": [3, 4, 5], "component": 2},
            "o": {"file": "orig.f32", "dtype": "float32", "shape": [2, 3, 4]},
            "ot": {"file": "orig.f32", "dtype": "float32", "file_shape": [2, 3, 4], "shape": [4, 2, 3],
                   "transpose": [2, 0, 1]},
        }}}}, sort_keys=False))
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    (cdir / "m.sha256").write_text(f"{sha(stack.tobytes())}  sources/D/stack.d64\n{sha(orig.tobytes())}  D/orig.f32\n")
    monkeypatch.setenv("FPCBENCH_CATALOGS", str(cdir))
    monkeypatch.setenv("FPCBENCH_DATA", str(tmp_path / "data"))
    return Catalog.load("m"), stack, orig


def test_fetch_from_mirror_derives_fields(mirror, tmp_path):
    cat, stack, orig = mirror
    log = []
    p_s0, p_s2, p_o, p_ot = cat.fetch("D", log=log.append)
    assert np.array_equal(np.fromfile(p_s0, "<f8").reshape(4, 5), stack[0])
    assert np.array_equal(np.fromfile(p_s2, "<f8").reshape(4, 5), stack[2])
    assert np.array_equal(np.fromfile(p_o, "<f4").reshape(2, 3, 4), orig)
    assert np.array_equal(np.fromfile(p_ot, "<f4").reshape(4, 2, 3), orig.transpose(2, 0, 1))
    assert sum("downloading" in line for line in log) == 2  # stack once for both components, orig once
    assert any("sources/D/stack.d64: sha256" in line and "verified" in line for line in log)
    assert not (tmp_path / "data/m/sources/D/stack.d64").exists()  # stored source removed
    assert p_o.exists()  # a field that is also a source stays
    sums = read_checksums(cat.checksum_path)
    assert {"D/s0.f64", "D/s2.f64", "D/ot.f32"} <= set(sums)
    spec = DatasetSpec.model_validate({"ref": "m:D/ot"})
    assert spec.shape == (4, 2, 3) and np.array_equal(load(spec), orig.transpose(2, 0, 1))


def test_mirror_file_with_wrong_checksum_refused(mirror, tmp_path):
    cat, stack, _ = mirror
    bad = stack.copy()
    bad[0, 0, 0] += 1
    (tmp_path / "hf/org/demo/resolve/abc/fold/stack.d64").write_bytes(bad.tobytes())
    with pytest.raises(ChecksumMismatch, match="sources/D/stack.d64"):
        cat.fetch("D", ["s0"], log=lambda *_: None)
    assert not (tmp_path / "data/m/D/s0.f64").exists()


def test_bad_derivation_rejected(tmp_path, monkeypatch):
    cdir = tmp_path / "c"
    cdir.mkdir()
    (cdir / "x.yaml").write_text(yaml.safe_dump({"catalog": "x", "datasets": {"D": {
        "archive": "file:///none", "dtype": "float32", "shape": [4, 5],
        "fields": {"a": {"file": "s.f32", "file_shape": [3, 4, 6], "component": 0}}}}}))
    with pytest.raises(ValueError, match="does not follow"):
        Catalog(cdir / "x.yaml")
    (cdir / "x.yaml").write_text(yaml.safe_dump({"catalog": "x", "datasets": {"D": {
        "archive": "file:///none", "dtype": "float32", "shape": [4], "kind": "blob", "fields": {"a": "a.f32"}}}}))
    with pytest.raises(ValueError, match="unknown kind"):
        Catalog(cdir / "x.yaml")


def test_zip_archive_and_md5(tmp_path, monkeypatch):
    import hashlib
    import zipfile

    x = np.arange(6, dtype="<f8")
    arch = tmp_path / "src" / "d.zip"
    arch.parent.mkdir()
    with zipfile.ZipFile(arch, "w") as zf:
        zf.writestr("top/x.d64", x.tobytes())
        zf.writestr("top/n.i32", np.arange(3, dtype="<i4").tobytes())
    cdir = tmp_path / "c"
    cdir.mkdir()
    doc = {"catalog": "z", "datasets": {"D": {
        "archive": arch.as_uri(), "format": "zip", "archive_md5": hashlib.md5(arch.read_bytes()).hexdigest(),
        "dtype": "float64", "shape": [6], "kind": "series",
        "fields": {"x": "x.d64", "n": {"file": "n.i32", "dtype": "int32", "shape": [3], "kind": "aux"}}}}}
    (cdir / "z.yaml").write_text(yaml.safe_dump(doc))
    monkeypatch.setenv("FPCBENCH_CATALOGS", str(cdir))
    monkeypatch.setenv("FPCBENCH_DATA", str(tmp_path / "data"))
    c = Catalog.load("z")
    assert [e.name for e in c.fields_of_kind()] == ["x"]  # int32 aux dropped
    p = c.fetch("D", ["x"], log=lambda *_: None)[0]
    assert np.array_equal(np.fromfile(p, "<f8"), x)
    with pytest.raises(ValueError, match="only float32/float64"):
        DatasetSpec.model_validate({"ref": "z:D/n"})
    # a published md5 that does not match refuses the download
    doc["datasets"]["D"]["archive_md5"] = "0" * 32
    (cdir / "z.yaml").write_text(yaml.safe_dump(doc))
    with pytest.raises(ChecksumMismatch, match="md5"):
        Catalog.load("z").fetch("D", ["n"], log=lambda *_: None)
    assert not list((tmp_path / "data/z/archives").glob("*"))


def test_raw_and_npy_formats(tmp_path, monkeypatch):
    import hashlib

    x = np.linspace(0, 1, 12, dtype="<f4")
    src = tmp_path / "src"
    src.mkdir()
    (src / "x.raw").write_bytes(x.tobytes())
    np.save(src / "y.npy", x[::-1].copy())
    cdir = tmp_path / "c"
    cdir.mkdir()
    doc = {"catalog": "r", "datasets": {
        "R": {"archive": (src / "x.raw").as_uri(), "format": "raw", "dtype": "float32", "shape": [3, 4],
              "archive_sha512": hashlib.sha512(x.tobytes()).hexdigest(), "fields": {"x": "x.raw"}},
        "N": {"base_url": src.as_uri(), "format": "npy", "kind": "series", "dtype": "float32",
              "fields": {"y": {"file": "y.npy", "shape": [12]}}}}}
    (cdir / "r.yaml").write_text(yaml.safe_dump(doc))
    monkeypatch.setenv("FPCBENCH_CATALOGS", str(cdir))
    monkeypatch.setenv("FPCBENCH_DATA", str(tmp_path / "data"))
    c = Catalog.load("r")
    (p,) = c.fetch("R", log=lambda *_: None)
    assert np.array_equal(np.fromfile(p, "<f4"), x)
    (q,) = c.fetch("N", log=lambda *_: None)
    assert q.name == "y.f32" and np.array_equal(np.fromfile(q, "<f4"), x[::-1])
    assert {"R/x.raw", "N/y.f32", "sources/N/y.npy"} <= set(read_checksums(c.checksum_path))
    # wrong published sha512 -> refused, nothing left behind
    doc["datasets"]["R"]["archive_sha512"] = "0" * 128
    (cdir / "r.yaml").write_text(yaml.safe_dump(doc))
    p.unlink()
    with pytest.raises(ChecksumMismatch, match="sha512"):
        Catalog.load("r").fetch("R", log=lambda *_: None)
    assert not p.exists()
    # npy whose content does not match the manifest is refused
    np.save(src / "y.npy", np.zeros(5, "<f4"))
    q.unlink()
    (tmp_path / "data/r/sources/N").mkdir(parents=True, exist_ok=True)
    for f in (tmp_path / "data/r/sources/N").glob("*"):
        f.unlink()
    with pytest.raises(ChecksumMismatch):  # pinned on first fetch: the source changed
        Catalog.load("r").fetch("N", log=lambda *_: None)


def test_shipped_catalogs_load():
    for name in ("sdrbench", "xarray", "lfzip", "fcbench", "openscivis"):
        c = Catalog.load(name)
        assert c.fields, name
    lf = Catalog.load("lfzip")
    assert all(lf.expected(e.relpath) and lf.expected(e.source_relpath) for e in lf.fields.values())
    assert len(Catalog.load("fcbench").fields) == 33
