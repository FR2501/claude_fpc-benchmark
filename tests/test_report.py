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
    assert "## Rate-distortion" in md and "## cand vs. base" in md and "## Fixed-PSNR targets" in md
    pytest.importorskip("matplotlib")
    for png in ("rate_distortion.png", "candidate_vs_baseline.png", "fixed_psnr.png"):
        assert (out / png).stat().st_size > 10_000


@pytest.mark.parametrize("path", sorted((REPO / "experiments").glob("*.yaml")), ids=lambda p: p.name)
def test_shipped_experiments_validate(path):
    exp = Experiment.from_yaml(path.read_text())
    exp.resolved()  # resolves every compressor spec (LibPressio ones without LibPressio)
    names = [c.get("name") for c in exp.compressors]
    assert all(names) and len(set(names)) == len(names)
    for key in ("baseline", "candidate"):
        if key in exp.report:
            assert exp.report[key] in names
