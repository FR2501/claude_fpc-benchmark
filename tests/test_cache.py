import shutil
import sqlite3
from pathlib import Path

import fpcbench
from fpcbench.cli import main as cli_main
from fpcbench.factory import make_compressor
from fpcbench.parallel import Execution
from fpcbench.provenance import ProvenanceStore
from fpcbench.provenance.cache import code_fingerprint
from fpcbench.runner import Experiment, run_experiment

EXP = """
name: cached
datasets:
  - {name: a, synthetic: smooth, shape: [10, 12, 8], seed: 1}
  - {name: b, synthetic: smooth, shape: [16, 20], seed: 2}
error_bounds:
  - {mode: rel, value: [1.0e-2, 1.0e-3]}
targets:
  - {value: 40, strategy: search, max_probes: 8}
repeats: 2
compressors:
  - preset: pqe/lorenzo-linear-huffman-zstd
  - preset: pqe/lorenzo-linear-zstd
"""
N_RUNS = 2 * 2 * 3 * 2


def _run(store, git_repo, text=EXP, **kw):
    return run_experiment(Experiment.from_yaml(text), store, repo=git_repo, pip_freeze=False,
                          log=lambda *_: None, **kw)


def _results(store, eid):
    out = {}
    for r in store.query("SELECT * FROM run WHERE experiment_id=?", (eid,)):
        k = (r["field_sha256"], r["config_hash"], r["build_id"], r["eb_mode"], r["eb_value"], r["repeat"])
        metrics = {m["name"]: (m["value"], m["value_json"])
                   for m in store.query("SELECT name, value, value_json FROM metric WHERE run_id=?", (r["run_id"],))}
        timings = [tuple(t) for t in store.query(
            "SELECT phase, iteration, ns FROM timing WHERE run_id=? ORDER BY phase, iteration", (r["run_id"],))]
        out[k] = (r["status"], r["eb_abs"], r["compressed_bytes"], r["compressed_sha256"], r["output_sha256"],
                  metrics, timings)
    return out


def _cache_rows(store, eid):
    return store.query("SELECT rc.* FROM run_cache rc JOIN run r ON r.run_id = rc.run_id WHERE r.experiment_id=?",
                       (eid,))


def test_second_run_reuses_everything(tmp_path, git_repo):
    with ProvenanceStore(tmp_path / "db.sqlite") as s:
        e1 = _run(s, git_repo)
        e2 = _run(s, git_repo)
        assert e1 != e2
        r1, r2 = _results(s, e1), _results(s, e2)
        assert len(r1) == N_RUNS and r1 == r2  # identical, timings included
        computed = {r["run_id"] for r in _cache_rows(s, e1)}
        assert all(r["source_run_id"] is None for r in _cache_rows(s, e1)) and len(computed) == N_RUNS
        reused = _cache_rows(s, e2)
        assert len(reused) == N_RUNS
        assert {r["source_run_id"] for r in reused} == computed
        assert all(r["timings_reused"] == 1 and r["reused_at"] for r in reused)
        # a third experiment points to the computing runs, not to the copies
        e3 = _run(s, git_repo)
        assert {r["source_run_id"] for r in _cache_rows(s, e3)} == computed
        # the keys that were compared are stored
        n = s.query("SELECT COUNT(*) FROM cache_key WHERE kind='result'")[0][0]
        assert n == N_RUNS


def test_no_cache_recomputes(tmp_path, git_repo):
    with ProvenanceStore(tmp_path / "db.sqlite") as s:
        _run(s, git_repo)
        e2 = _run(s, git_repo, cache="off")
        assert not _cache_rows(s, e2)
        e3 = _run(s, git_repo)  # still finds the first experiment's runs
        assert len(_cache_rows(s, e3)) == N_RUNS


def test_only_new_runs_are_computed(tmp_path, git_repo):
    more = EXP.replace("[1.0e-2, 1.0e-3]", "[1.0e-2, 1.0e-3, 1.0e-4]")
    with ProvenanceStore(tmp_path / "db.sqlite") as s:
        _run(s, git_repo)
        e2 = _run(s, git_repo, text=more)
        rows = _cache_rows(s, e2)
        reused = [r for r in rows if r["source_run_id"]]
        assert len(reused) == N_RUNS
        assert len(rows) - len(reused) == 2 * 2 * 2  # the new bound, computed here
        new = s.query("SELECT eb_value FROM run r JOIN run_cache rc ON rc.run_id = r.run_id "
                      "WHERE r.experiment_id=? AND rc.source_run_id IS NULL", (e2,))
        assert {r[0] for r in new} == {1e-4}


def test_target_search_settings_are_part_of_the_key(tmp_path, git_repo):
    with ProvenanceStore(tmp_path / "db.sqlite") as s:
        _run(s, git_repo)
        e2 = _run(s, git_repo, text=EXP.replace("max_probes: 8", "max_probes: 9"))
        modes = {r[0] for r in s.query(
            "SELECT r.eb_mode FROM run r JOIN run_cache rc ON rc.run_id = r.run_id "
            "WHERE r.experiment_id=? AND rc.source_run_id IS NULL", (e2,))}
        assert modes == {"psnr/search"}


def test_other_execution_settings(tmp_path, git_repo):
    with ProvenanceStore(tmp_path / "db.sqlite") as s:
        e1 = _run(s, git_repo)
        par = Execution(workers=2, threads_per_worker=1)
        # full: timings not comparable -> recomputed
        e2 = _run(s, git_repo, execution=par)
        assert all(r["source_run_id"] is None for r in _cache_rows(s, e2))
        # results: reused without timings, from a run with matching timing key if any (e2), else e1
        e3 = _run(s, git_repo, execution=Execution(workers=3, threads_per_worker=1), cache="results")
        rows = _cache_rows(s, e3)
        assert len(rows) == N_RUNS and all(r["timings_reused"] == 0 for r in rows)
        assert s.query("SELECT COUNT(*) FROM timing t JOIN run r ON r.run_id = t.run_id WHERE r.experiment_id=?",
                       (e3,))[0][0] == 0
        r1, r3 = _results(s, e1), _results(s, e3)
        assert {k: v[:5] for k, v in r1.items()} == {k: v[:5] for k, v in r3.items()}
        # the same parallel setting again: timings comparable with e2
        e4 = _run(s, git_repo, execution=par)
        rows = _cache_rows(s, e4)
        e2_ids = {r[0] for r in s.query("SELECT run_id FROM run WHERE experiment_id=?", (e2,))}
        assert {r["source_run_id"] for r in rows} == e2_ids
        assert all(r["timings_reused"] == 1 for r in rows)


def _copy_package(tmp_path) -> Path:
    root = tmp_path / "pkg"
    shutil.copytree(Path(fpcbench.__file__).parent, root, ignore=shutil.ignore_patterns("__pycache__"))
    return root


class _FakePressio:
    def config(self):
        return {"component": "pressio", "compressor_id": "sz3"}


class _Unknown:
    def config(self):
        return {"component": "something_else"}


def test_code_fingerprint_scope(tmp_path):
    root = _copy_package(tmp_path)
    pqe = make_compressor({"preset": "pqe/lorenzo-linear-huffman-zstd"})

    def fps():
        from fpcbench.provenance import cache

        cache._package_files.cache_clear()
        return [code_fingerprint(c, root) for c in (pqe, _FakePressio(), _Unknown())]

    base = fps()
    assert [f["scope"] for f in base] == ["pqe", "pressio", "package"]
    assert "pqe/predictor.py" in base[0]["files"] and "pqe/predictor.py" not in base[1]["files"]
    assert "backends/pressio.py" in base[1]["files"] and "backends/pressio.py" not in base[0]["files"]
    assert "report.py" not in base[0]["files"] and "report.py" in base[2]["files"]

    def touched(rel):
        (root / rel).write_text((root / rel).read_text() + "\n# edit\n")
        new = fps()
        return [a != b for a, b in zip(base, new)], new

    changed, base2 = touched("report.py")
    assert changed == [False, False, True]
    base = base2
    changed, base2 = touched("pqe/predictor.py")
    assert changed == [True, False, True]
    base = base2
    changed, base2 = touched("backends/pressio.py")
    assert changed == [False, True, True]
    base = base2
    changed, _ = touched("metrics.py")
    assert changed == [True, True, True]


def test_external_component_source_is_fingerprinted(tmp_path):
    pqe = make_compressor({"preset": "pqe/lorenzo-linear-huffman-zstd"})
    mod = tmp_path / "my_predictor.py"
    mod.write_text("class MyPredictor:\n    pass\n")
    import importlib.util

    spec = importlib.util.spec_from_file_location("my_predictor", mod)
    m = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["my_predictor"] = m
    spec.loader.exec_module(m)
    try:
        pqe.loop.predictor = m.MyPredictor()
        fp = code_fingerprint(pqe)
        assert "external:my_predictor" in fp["files"]
        m.MyPredictor.__module__ = "not_importable_anywhere"
        assert code_fingerprint(pqe) is None
    finally:
        del sys.modules["my_predictor"]


def test_report_mentions_reuse(tmp_path, git_repo):
    from fpcbench.report import report

    db = tmp_path / "db.sqlite"
    with ProvenanceStore(db) as s:
        _run(s, git_repo)
        _run(s, git_repo)
    files = report(db, "cached", tmp_path / "out")
    md = next(Path(f) for f in files if str(f).endswith(".md"))
    assert f"Cache: {N_RUNS} of {N_RUNS} runs reused" in md.read_text()


def test_merge_old_shard_without_cache_tables(tmp_path, git_repo):
    shard = tmp_path / "shard.sqlite"
    with ProvenanceStore(shard) as s:
        _run(s, git_repo)
    con = sqlite3.connect(shard)
    for t in ("run_cache", "cache_key", "code_fingerprint"):
        con.execute(f"DROP TABLE {t}")
    con.commit()
    con.close()
    with ProvenanceStore(tmp_path / "main.sqlite") as m:
        m.merge(shard)
        assert m.query("SELECT COUNT(*) FROM run")[0][0] == N_RUNS


def test_cli_no_cache(tmp_path, git_repo, monkeypatch):
    exp = tmp_path / "e.yaml"
    exp.write_text(EXP)
    db = tmp_path / "db.sqlite"
    monkeypatch.setattr("fpcbench.provenance.capture.default_repo_root", lambda: git_repo)
    for extra in ([], ["--no-cache"], []):
        assert cli_main(["run", str(exp), "--db", str(db), "-j", "1", "--no-pip-freeze", *extra]) == 0
    with ProvenanceStore(db) as s:
        ids = [r[0] for r in s.query("SELECT experiment_id FROM experiment ORDER BY started_at")]
        assert [sum(1 for r in _cache_rows(s, e) if r["source_run_id"]) for e in ids] == [0, 0, N_RUNS]
