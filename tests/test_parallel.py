import os

import pytest

from fpcbench.cli import main as cli_main
from fpcbench.parallel import (
    Execution,
    parse_jobs,
    parse_mem,
    patched_environ,
    physical_core_cpus,
    worker_env,
)
from fpcbench.provenance import ProvenanceStore
from fpcbench.runner import Experiment, run_experiment

EXP = """
name: par
datasets:
  - {name: a, synthetic: smooth, shape: [12, 12, 12], seed: 1}
  - {name: b, synthetic: smooth, shape: [20, 24], seed: 2}
error_bounds:
  - {mode: rel, value: [1.0e-2, 1.0e-3]}
targets:
  - {value: 40, strategy: search, max_probes: 8}
repeats: 2
compressors:
  - preset: pqe/lorenzo-linear-huffman-zstd
  - preset: pqe/lorenzo-linear-zstd
    override: {quantizer.bins: 256}
"""


def _run(path, git_repo, execution=None, text=EXP, **kw):
    store = ProvenanceStore(path)
    eid = run_experiment(Experiment.from_yaml(text), store, repo=git_repo, pip_freeze=False,
                         execution=execution, log=lambda *_: None, **kw)
    return store, eid


def _results(store, eid):
    """Everything about the runs except ids, timestamps, timings and exec:* labels."""
    out = {}
    for r in store.query("SELECT * FROM run WHERE experiment_id=?", (eid,)):
        k = (r["field_sha256"], r["config_hash"], r["build_id"], r["eb_mode"], r["eb_value"], r["repeat"])
        metrics = {
            m["name"]: (m["value"], m["value_json"])
            for m in store.query("SELECT name, value, value_json FROM metric WHERE run_id=?", (r["run_id"],))
            if not m["name"].startswith(("exec:", "mem:"))
        }
        out[k] = (r["status"], r["eb_abs"], r["compressed_bytes"], r["compressed_sha256"], r["output_sha256"],
                  metrics)
    return out


def test_parallel_results_match_serial(tmp_path, git_repo):
    s, es = _run(tmp_path / "s.sqlite", git_repo)
    p, ep = _run(tmp_path / "p.sqlite", git_repo, Execution(workers=3, threads_per_worker=1))
    rs, rp = _results(s, es), _results(p, ep)
    assert len(rs) == 2 * 2 * 3 * 2 and rs == rp
    assert {v[0] for v in rp.values()} == {"ok"}
    # content-addressed provenance is identical
    for table, col in (("field", "sha256"), ("config", "config_hash"), ("build", "build_id"),
                       ("code_version", "code_id"), ("environment", "env_id")):
        q = f"SELECT {col} FROM {table} ORDER BY {col}"
        assert [tuple(r) for r in s.query(q)] == [tuple(r) for r in p.query(q)], table
    spec = "SELECT spec_hash, code_id, env_id FROM experiment"
    assert [tuple(r) for r in s.query(spec)] == [tuple(r) for r in p.query(spec)]
    # timings are still recorded per run (warm-up + 1)
    n = p.query("SELECT COUNT(*) FROM timing")[0][0]
    assert n == len(rp) * 2 * 2
    # the scratch copies of the fields are gone
    assert not [f for f in os.listdir(tmp_path) if f.startswith(".fpcbench-fields-")]


def test_execution_is_labelled_per_run(tmp_path, git_repo):
    s, _ = _run(tmp_path / "s.sqlite", git_repo)
    p, _ = _run(tmp_path / "p.sqlite", git_repo, Execution(workers=2, threads_per_worker=1, pin=True))

    def labels(store):
        return {(r["name"], r["value"]) for r in store.query("SELECT name, value FROM metric WHERE name LIKE 'exec:%'")}

    assert labels(s) == {("exec:workers", 1), ("exec:threads_per_worker", 0), ("exec:cpu", -1),
                         ("exec:concurrent", 1)}
    lp = labels(p)
    assert ("exec:workers", 2) in lp and ("exec:threads_per_worker", 1) in lp
    cpus = {v for k, v in lp if k == "exec:cpu"}
    assert cpus and all(c >= 0 for c in cpus)


def test_parallel_resume_skips_finished_runs(tmp_path, git_repo):
    store, eid = _run(tmp_path / "r.sqlite", git_repo, Execution(workers=2))
    before = store.query("SELECT run_id FROM run ORDER BY run_id")
    run_experiment(Experiment.from_yaml(EXP), store, repo=git_repo, pip_freeze=False, resume=eid,
                   execution=Execution(workers=2), log=lambda *_: None)
    assert store.query("SELECT run_id FROM run ORDER BY run_id") == before


def test_max_workers_caps_the_pool(tmp_path, git_repo):
    msgs = []
    store = ProvenanceStore(tmp_path / "c.sqlite")
    run_experiment(Experiment.from_yaml(EXP + "max_workers: 1\n"), store, repo=git_repo, pip_freeze=False,
                   execution=Execution(workers=4), log=msgs.append)
    assert any("caps workers at 1" in m for m in msgs)
    assert {r[0] for r in store.query("SELECT value FROM metric WHERE name='exec:workers'")} == {1}
    # not part of the experiment's identity
    a, b = Experiment.from_yaml(EXP), Experiment.from_yaml(EXP + "max_workers: 1\n")
    assert a.resolved() == b.resolved()


def test_worker_errors_are_recorded(tmp_path, git_repo):
    text = EXP.replace("{mode: rel, value: [1.0e-2, 1.0e-3]}", "{mode: pw_rel, value: 1.0e-2}")
    store2, _ = _run(tmp_path / "e2.sqlite", git_repo, Execution(workers=2), text=text)
    errs = store2.query("SELECT error FROM run WHERE status='error'")
    assert len(errs) == 2 * 2 * 2 and "pw_rel" in errs[0]["error"]


def test_parse_jobs_and_env():
    assert parse_jobs("3") == 3
    assert parse_jobs("auto") == len(physical_core_cpus()) >= 1
    assert parse_jobs("all") >= parse_jobs("auto")
    with pytest.raises(ValueError):
        parse_jobs("-1")
    assert worker_env(None) == {}
    assert worker_env(2)["OMP_NUM_THREADS"] == "2"
    os.environ.pop("FPCBENCH_TEST_VAR", None)
    with patched_environ({"FPCBENCH_TEST_VAR": "x"}):
        assert os.environ["FPCBENCH_TEST_VAR"] == "x"
    assert "FPCBENCH_TEST_VAR" not in os.environ


def test_cli_jobs_flag(tmp_path, git_repo, monkeypatch):
    exp = tmp_path / "e.yaml"
    exp.write_text(EXP.replace("repeats: 2", "repeats: 1"))
    monkeypatch.chdir(git_repo)
    # the code version is captured from the fpcbench checkout; allow it to be dirty in tests
    assert cli_main(["run", str(exp), "--db", str(tmp_path / "cli.sqlite"), "--no-pip-freeze",
                     "--allow-dirty", "-j", "2"]) == 0
    with ProvenanceStore(tmp_path / "cli.sqlite") as s:
        assert {r[0] for r in s.query("SELECT value FROM metric WHERE name='exec:workers'")} == {2}
        assert {r[0] for r in s.query("SELECT status FROM run")} == {"ok"}


def test_progress_total_is_fixed_and_counts_skipped_runs(tmp_path, git_repo):
    import re

    store = ProvenanceStore(tmp_path / "g.sqlite")
    lines = []
    eid = run_experiment(Experiment.from_yaml(EXP), store, repo=git_repo, pip_freeze=False,
                         execution=Execution(workers=2), cache="off", log=lines.append)
    counters = [tuple(map(int, m.groups())) for m in (re.match(r"\[(\d+)/(\d+)\]", ln) for ln in lines) if m]
    total = 2 * 2 * 3 * 2
    assert {t for _, t in counters} == {total}
    assert [d for d, _ in counters] == list(range(1, total + 1))
    assert lines[-1].startswith(f"{total} runs: {total} computed")
    # resume: everything is already done, nothing is logged per run
    lines.clear()
    run_experiment(Experiment.from_yaml(EXP), store, repo=git_repo, pip_freeze=False, resume=eid,
                   execution=Execution(workers=2), cache="off", log=lines.append)
    assert lines[-1] == f"{total} runs: {total} already done"


def test_memory_budget_limits_concurrency(tmp_path, git_repo):
    """A budget that fits one run at a time serialises the runs; results are unchanged."""
    s, es = _run(tmp_path / "s.sqlite", git_repo)
    p, ep = _run(tmp_path / "m.sqlite", git_repo, Execution(workers=3, mem_limit="70M"))
    assert _results(s, es) == _results(p, ep)
    conc = {r[0] for r in p.query("SELECT value FROM metric WHERE name='exec:concurrent'")}
    assert conc == {1}
    peaks = [r[0] for r in p.query("SELECT value FROM metric WHERE name='mem:peak_rss_bytes'")]
    assert peaks and all(v >= 0 for v in peaks)


def test_run_over_its_memory_cap_fails_cleanly(tmp_path, git_repo):
    """A run that needs more than the budget gets a MemoryError in its worker,
    is retried once, then recorded as an error; the experiment continues."""
    text = EXP.replace("shape: [12, 12, 12]", "shape: [128, 256, 256]").replace(
        "targets:\n  - {value: 40, strategy: search, max_probes: 8}\n", "").replace("repeats: 2", "repeats: 1")
    store, eid = _run(tmp_path / "o.sqlite", git_repo, Execution(workers=2, mem_limit="200M"), text=text)
    runs = store.query("SELECT status, error, field_sha256 FROM run WHERE experiment_id=?", (eid,))
    big = [r for r in runs if "memory cap" in (r["error"] or "")]
    assert big and all(r["status"] == "error" and "MemoryError" in r["error"] for r in big)
    assert any(r["status"] == "ok" for r in runs)  # the small field still ran


def test_parse_mem():
    assert parse_mem("24G") == 24 * 2**30
    assert parse_mem("1.5GiB") == int(1.5 * 2**30)
    assert parse_mem("512M") == 512 * 2**20
    assert parse_mem("80%", 1000) == 800
    assert parse_mem("0.5", 1000) == 500
    assert parse_mem(4096) == 4096
    with pytest.raises(ValueError):
        parse_mem("lots")


def test_workers_are_recycled_and_memory_is_recorded(tmp_path, git_repo):
    s, es = _run(tmp_path / "s.sqlite", git_repo)
    p, ep = _run(tmp_path / "w.sqlite", git_repo, Execution(workers=2, max_runs_per_worker=3))
    assert _results(s, es) == _results(p, ep)
    names = {r[0] for r in p.query("SELECT DISTINCT name FROM metric WHERE name LIKE 'mem:%'")}
    assert {"mem:reserved_bytes", "mem:peak_rss_bytes", "mem:worker_anon_bytes", "mem:retained_bytes"} <= names
