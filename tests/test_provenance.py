import sqlite3

import numpy as np
import pytest

from fpcbench.provenance import DirtyWorkingTree, ProvenanceStore, capture_code_version, capture_environment
from fpcbench.runner import Experiment, run_experiment

EXP = """
name: test
datasets:
  - {name: s, synthetic: smooth, shape: [16, 16, 16], seed: 1}
error_bounds:
  - {mode: rel, value: [1.0e-2, 1.0e-3]}
  - {mode: abs, value: 1.0e-4}
repeats: 2
compressors:
  - preset: pqe/lorenzo-linear-huffman-zstd
  - preset: pqe/lorenzo-linear-zstd
    override: {quantizer.bins: 256}
"""


def test_dirty_tree_refused_by_default(git_repo):
    capture_code_version(git_repo)  # clean: fine
    (git_repo / "a.txt").write_text("changed\n")
    with pytest.raises(DirtyWorkingTree):
        capture_code_version(git_repo)
    cv = capture_code_version(git_repo, allow_dirty=True)
    assert cv.is_dirty and "changed" in cv.diff


def test_untracked_files_make_tree_dirty(git_repo):
    (git_repo / "new.py").write_text("x = 1\n")
    with pytest.raises(DirtyWorkingTree):
        capture_code_version(git_repo)
    assert capture_code_version(git_repo, allow_dirty=True).untracked == ["new.py"]


def test_environment_id_is_stable():
    a = capture_environment(pip_freeze=False)
    b = capture_environment(pip_freeze=False)
    assert a.env_id == b.env_id


def _run(tmp_path, git_repo, db="r.sqlite", **kw):
    store = ProvenanceStore(tmp_path / db)
    exp = Experiment.from_yaml(EXP)
    eid = run_experiment(exp, store, spec_yaml=EXP, repo=git_repo, pip_freeze=False, log=lambda *_: None, **kw)
    return store, eid


def test_experiment_records_everything(tmp_path, git_repo):
    store, eid = _run(tmp_path, git_repo)
    runs = store.query("SELECT * FROM run WHERE experiment_id=?", (eid,))
    assert len(runs) == 1 * 2 * 3 * 2  # fields x compressors x bounds x repeats
    assert {r["status"] for r in runs} == {"ok"}
    # repeats are bit-identical
    for r in runs:
        other = [o for o in runs if o["config_hash"] == r["config_hash"] and o["eb_value"] == r["eb_value"]]
        assert len({o["compressed_sha256"] for o in other}) == 1
    # pipeline stages are linked
    n_stage = store.query("SELECT COUNT(*) AS n FROM pipeline_stage")[0]["n"]
    assert n_stage == 2 * 7
    # timings: warm-up + 1 iteration per phase
    assert store.query("SELECT COUNT(*) AS n FROM timing")[0]["n"] == len(runs) * 2 * 2
    m = {r["name"]: r["value"] for r in store.query("SELECT name, value FROM metric WHERE run_id=?", (runs[0]["run_id"],))}
    for key in ("size:compression_ratio", "error:psnr", "error:max_abs", "stage:code_entropy_bits", "size:bytes:codes"):
        assert key in m
    assert m["error:bound_violations"] == 0
    # rel bound was converted to abs from the field's value range
    f = store.query("SELECT value_min, value_max FROM field")[0]
    r = [r for r in runs if r["eb_mode"] == "rel" and r["eb_value"] == 1e-2][0]
    assert r["eb_abs"] == pytest.approx(1e-2 * (f["value_max"] - f["value_min"]))


def test_resume_skips_finished_runs(tmp_path, git_repo):
    store, eid = _run(tmp_path, git_repo)
    before = store.query("SELECT run_id FROM run")
    store2 = store
    eid2 = run_experiment(Experiment.from_yaml(EXP), store2, repo=git_repo, pip_freeze=False,
                          resume=eid, log=lambda *_: None)
    assert eid2 == eid
    assert store.query("SELECT run_id FROM run") == before


def test_resume_refused_after_code_change(tmp_path, git_repo):
    store, eid = _run(tmp_path, git_repo)
    (git_repo / "a.txt").write_text("changed\n")
    with pytest.raises(RuntimeError, match="differs"):
        run_experiment(Experiment.from_yaml(EXP), store, repo=git_repo, pip_freeze=False, allow_dirty=True,
                       resume=eid, log=lambda *_: None)


def test_merge_is_idempotent(tmp_path, git_repo):
    a, _ = _run(tmp_path, git_repo, db="a.sqlite")
    b, _ = _run(tmp_path, git_repo, db="b.sqlite")
    a.close(); b.close()
    with ProvenanceStore(tmp_path / "all.sqlite") as m:
        m.merge(tmp_path / "a.sqlite")
        m.merge(tmp_path / "b.sqlite")
        m.merge(tmp_path / "b.sqlite")
        assert m.query("SELECT COUNT(*) AS n FROM run")[0]["n"] == 2 * 12
        assert m.query("SELECT COUNT(*) AS n FROM experiment")[0]["n"] == 2
        # content-addressed rows are shared
        assert m.query("SELECT COUNT(*) AS n FROM code_version")[0]["n"] == 1
        assert m.query("SELECT COUNT(*) AS n FROM field")[0]["n"] == 1


def test_errors_are_recorded_not_raised(tmp_path, git_repo):
    exp = Experiment.from_yaml(EXP.replace("{mode: abs, value: 1.0e-4}", "{mode: pw_rel, value: 1.0e-2}"))
    store = ProvenanceStore(tmp_path / "e.sqlite")
    run_experiment(exp, store, repo=git_repo, pip_freeze=False, log=lambda *_: None)
    errs = store.query("SELECT error FROM run WHERE status='error'")
    assert len(errs) == 2 * 2 and "pw_rel" in errs[0]["error"]


def test_foreign_keys_enforced(tmp_path):
    store = ProvenanceStore(tmp_path / "fk.sqlite")
    with pytest.raises(sqlite3.IntegrityError):
        store.add_run(experiment_id="nope", field_sha256="x", config_hash="y", build_id="z",
                      eb_mode="abs", eb_value=1.0, eb_abs=1.0, repeat=0, status="ok")


def test_raw_file_input(tmp_path, git_repo):
    x = np.random.default_rng(0).standard_normal((8, 9)).astype("<f4")
    x.tofile(tmp_path / "f.bin")
    exp = Experiment.model_validate({
        "name": "raw",
        "datasets": [{"name": "f", "dataset": "demo", "path": str(tmp_path / "f.bin"), "shape": [8, 9]}],
        "error_bounds": [{"mode": "abs", "value": 0.1}],
        "compressors": [{"preset": "pqe/lorenzo-linear-zstd"}],
    })
    store = ProvenanceStore(tmp_path / "raw.sqlite")
    run_experiment(exp, store, repo=git_repo, pip_freeze=False, log=lambda *_: None)
    src = store.query("SELECT * FROM source_file")
    assert len(src) == 1 and src[0]["dataset"] == "demo"
    assert store.query("SELECT source_sha256 FROM field")[0][0] == src[0]["sha256"]


def test_spack_lock_recorded(tmp_path, monkeypatch):
    (tmp_path / "spack.lock").write_text('{"_meta": {"lockfile-version": 6}}')
    monkeypatch.delenv("SPACK_ENV", raising=False)
    monkeypatch.setenv("FPCBENCH_SPACK_ENV", str(tmp_path))
    env = capture_environment(pip_freeze=False)
    assert env.spack_lock_sha256 is not None
    assert "lockfile-version" in env.details["spack_lock"]
