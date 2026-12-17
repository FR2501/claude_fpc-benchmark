import csv
from pathlib import Path

import pytest

from fpcbench.cli import main
from fpcbench.provenance import ProvenanceStore
from fpcbench.runner import Experiment, run_experiment

REPO = Path(__file__).resolve().parents[1]

EXP = """
name: rep
datasets:
  - {name: s3, synthetic: smooth, shape: [16, 16, 16], seed: 1}
  - {name: s2, synthetic: step, shape: [40, 40], seed: 2}
error_bounds:
  - {mode: rel, value: [1.0e-2, 1.0e-3]}
targets:
  - {value: [50, 60], strategy: convert}
  - {value: [50, 60], strategy: search}
compressors:
  - {name: base, preset: pqe/lorenzo-linear-zstd}
  - {name: cand, preset: pqe/lorenzo-linear-huffman-zstd}
report: {baseline: base, candidate: cand}
"""


def test_report_outputs(tmp_path, git_repo):
    db = tmp_path / "r.sqlite"
    with ProvenanceStore(db) as store:
        run_experiment(Experiment.from_yaml(EXP), store, spec_yaml=EXP, repo=git_repo, pip_freeze=False,
                       log=lambda *_: None)
    out = tmp_path / "out"
    assert main(["report", str(db), "-e", "rep", "-o", str(out)]) == 0
    rows = list(csv.DictReader(open(out / "runs.csv")))
    assert len(rows) == 2 * 2 * (2 + 4)
    assert {r["compressor"] for r in rows} == {"base", "cand"}
    # the uniform-error conversion may miss a target (that is what E3 measures); search never does
    assert all(r["status"] == "ok" for r in rows if r["eb_mode"] != "psnr/convert")
    assert {r["status"] for r in rows} <= {"ok", "target_missed"}
    assert float(rows[0]["time:compress_median_s"]) > 0
    md = (out / "summary.md").read_text()
    assert "## Bits per value by compressor" in md and "| field | bound | base | cand | best |" in md
    assert "## Rate-distortion" in md and "## cand vs. base" in md and "## Fixed-PSNR targets" in md
    pytest.importorskip("matplotlib")
    for png in ("rate_distortion.png", "candidate_vs_baseline.png", "fixed_psnr.png"):
        assert (out / png).stat().st_size > 10_000


@pytest.mark.parametrize("path", sorted((REPO / "experiments").glob("*.yaml")), ids=lambda p: p.name)
def test_shipped_experiments_validate(path):
    exp, _ = Experiment.from_file(path)
    exp.resolved()  # resolves every compressor spec (LibPressio ones without LibPressio)
    names = [c.get("name") for c in exp.compressors]
    assert all(names) and len(set(names)) == len(names)
    if not (exp.report.get("series_sep") or exp.report.get("scan_order")):  # one colour per series in the RD plot
        from fpcbench.report import SERIES_COLORS

        assert len(names) <= len(SERIES_COLORS)
    for key in ("baseline", "candidate"):
        if key in exp.report:
            assert exp.report[key] in names


def test_prediction_report(tmp_path, git_repo):
    exp = Experiment.model_validate({
        "name": "pred",
        "datasets": [{"name": "s", "synthetic": "smooth", "shape": [12, 12, 12]}],
        "error_bounds": [{"mode": "rel", "value": [1e-1, 1e-3]}],
        "compressors": [
            {"name": f"{p} | {b}", "pqe": {"predictor": {"type": p}, "coder": {"type": c}, "lossless": {"type": "zstd"}}}
            for p in ("zero", "lorenzo") for b, c in (("huffman+zstd", "huffman"), ("fixed+zstd", "fixed"))
        ],
        "report": {"series_sep": " | "},
    })
    db = tmp_path / "p.sqlite"
    with ProvenanceStore(db) as store:
        run_experiment(exp, store, repo=git_repo, pip_freeze=False, log=lambda *_: None)
    out = tmp_path / "o"
    assert main(["report", str(db), "-e", "pred", "-o", str(out)]) == 0
    md = (out / "summary.md").read_text()
    assert "## Bits per value by predictor and backend" in md and "Best arm overall" in md
    assert "| zero huffman+zstd | lorenzo huffman+zstd |" in md  # spec order, not hash order
    assert "## Rate-distortion" not in md
    pytest.importorskip("matplotlib")
    assert (out / "prediction_grid.png").stat().st_size > 10_000


def test_scan_order_report(tmp_path, git_repo):
    comps = [
        {"name": f"{p} | {b} | {o}",
         "pqe": {"predictor": {"type": p}, "coder": {"type": "scan", "order": o, "inner": {"type": "fixed"}},
                 "lossless": {"type": b}}}
        for p in ("zero", "lorenzo") for b in ("zstd", "bzip2") for o in ("c", "hilbert", "shuffle")
    ]
    exp = Experiment.model_validate({
        "name": "scan", "datasets": [{"name": "s", "synthetic": "smooth", "shape": [16, 16, 16]}],
        "error_bounds": [{"mode": "rel", "value": [1e-1, 1e-3]}], "compressors": comps,
        "report": {"scan_order": True},
    })
    db = tmp_path / "s.sqlite"
    with ProvenanceStore(db) as store:
        run_experiment(exp, store, repo=git_repo, pip_freeze=False, log=lambda *_: None)
    out = tmp_path / "o"
    assert main(["report", str(db), "-e", "scan", "-o", str(out)]) == 0
    md = (out / "summary.md").read_text()
    assert "### Rate relative to the reference order" in md and "### Share of the context gain retained" in md
    assert "| zero | zstd | 1.000 |" in md and "### lorenzo + bzip2: bits per value by order" in md
    assert "## Bits per value by compressor" not in md
    pytest.importorskip("matplotlib")
    assert (out / "scan_order.png").stat().st_size > 10_000


def test_passthrough_runs_are_flagged(tmp_path, git_repo):
    """A bit-exact run at CR ~1 (MGARD-X's raw-copy fallback) is listed, not plotted or ranked."""
    from fpcbench.metrics import passthrough_suspect

    assert passthrough_suspect(1.0, 0.0, 1e-3)
    assert not passthrough_suspect(1.0, 0.0, 0.0)      # lossless request: exact is expected
    assert not passthrough_suspect(1.0, 1e-4, 1e-3)    # lossy but incompressible: a real point
    assert not passthrough_suspect(3.0, 0.0, 1e-3)     # exact but compressed: fine

    exp = "\n".join(l for l in EXP.splitlines() if not l.startswith(("targets", "  - {value"))
                    and "report:" not in l)
    db = tmp_path / "r.sqlite"
    with ProvenanceStore(db) as store:
        run_experiment(Experiment.from_yaml(exp), store, spec_yaml=exp, repo=git_repo, pip_freeze=False,
                       log=lambda *_: None)
        # make one run look like MGARD's fallback
        rid = store.query("SELECT r.run_id FROM run r JOIN field f ON f.sha256 = r.field_sha256 JOIN config c "
                          "ON c.config_hash = r.config_hash WHERE f.name='s3' AND r.eb_value=1.0e-3 "
                          "AND c.canonical_json NOT LIKE '%huffman%'")[0]["run_id"]
        store.conn.execute("UPDATE metric SET value=1.0 WHERE run_id=? AND name='size:compression_ratio'", (rid,))
        store.conn.execute("UPDATE metric SET value=0.0 WHERE run_id=? AND name='error:max_abs'", (rid,))
    out = tmp_path / "out"
    assert main(["report", str(db), "-e", "rep", "-o", str(out)]) == 0
    md = (out / "summary.md").read_text()
    assert "## Suspicious runs (left out of tables and plots)" in md
    assert "| s3 | base | rel=0.001 | 1 | 0 |" in md
    assert "| s3 | rel=0.001 | - | **" in md   # the flagged cell is empty, not a win
    rows = list(csv.DictReader(open(out / "runs.csv")))
    assert [r["suspect"] for r in rows].count("passthrough") == 1


def test_bound_plots(tmp_path, git_repo):
    """Rate-vs-bound and size-vs-reference plots; violating runs are marked, not joined."""
    pytest.importorskip("matplotlib")
    exp = """
name: bnd
datasets:
  - {name: s3, synthetic: smooth, shape: [16, 16, 16], seed: 1}
  - {name: s2, synthetic: step, shape: [40, 40], seed: 2}
  - {name: n2, synthetic: noise, shape: [40, 40], seed: 3}
  - {name: m2, synthetic: smooth, shape: [48, 48], seed: 4}
error_bounds:
  - {mode: rel, value: [1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4]}
compressors:
  - {name: ref, preset: pqe/lorenzo-linear-zstd}
  - {name: a, preset: pqe/lorenzo-linear-huffman-zstd}
  - name: zero
    pqe: {predictor: {type: zero}, quantizer: {type: linear, bins: 16777216}, traversal: {type: hyperplane}, coder: {type: fixed}, lossless: {type: zstd, level: 3}}
report: {reference: ref}
"""
    db = tmp_path / "r.sqlite"
    with ProvenanceStore(db) as store:
        run_experiment(Experiment.from_yaml(exp), store, spec_yaml=exp, repo=git_repo, pip_freeze=False,
                       log=lambda *_: None)
        store.conn.execute("UPDATE run SET status='bound_violated' WHERE eb_value=1.0e-4 AND config_hash IN "
                           "(SELECT config_hash FROM config WHERE canonical_json LIKE '%\"zero\"%')")
    out = tmp_path / "out"
    assert main(["report", str(db), "-e", "bnd", "-o", str(out)]) == 0
    for png in ("rate_vs_bound.png", "size_vs_reference.png"):
        assert (out / png).stat().st_size > 10_000
    # the CLI flag overrides (or supplies) the hint, e.g. for experiments run before the hint existed
    out2 = tmp_path / "out2"
    assert main(["report", str(db), "-e", "bnd", "-o", str(out2), "--reference", "a"]) == 0
    assert (out2 / "size_vs_reference.png").exists()


def test_pages():
    from fpcbench.report import _pages

    assert _pages(list("abc"), 12) == [("", list("abc"))]
    pages = _pages([str(i) for i in range(44)], 12)
    assert [s for s, _ in pages] == ["_1", "_2", "_3", "_4"] and sum(len(p) for _, p in pages) == 44
