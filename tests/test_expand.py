"""compressors_from / datasets_from expansion and the constant-field guard."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from fpcbench.cli import refs_in_experiments
from fpcbench.runner import Experiment, expand_spec

REPO = Path(__file__).resolve().parents[1]


def test_full_experiments_follow_the_selection_rule():
    e1, text = Experiment.from_file(REPO / "experiments/e1-full.yaml")
    refs = [d.ref for d in e1.datasets]
    assert len(refs) == 44 and len(set(refs)) == 44
    assert not any(r.endswith(".log10") for r in refs)
    assert {r.split(":")[1].split("/")[0] for r in refs} == {"Hurricane-ISABEL", "Miranda", "CESM-ATM", "NYX"}
    # same arms as E1, in E1's order; the expanded text is self-contained
    base, _ = Experiment.from_file(REPO / "experiments/e1-rd-baseline.yaml")
    assert [c["name"] for c in e1.compressors] == [c["name"] for c in base.compressors]
    doc = yaml.safe_load(text)
    assert "compressors_from" not in doc and "datasets_from" not in doc
    assert Experiment.from_yaml(text).resolved() == e1.resolved()
    e4, _ = Experiment.from_file(REPO / "experiments/e4-full.yaml")
    e4s, _ = Experiment.from_file(REPO / "experiments/e4-prediction-sdrbench.yaml")
    assert [c["name"] for c in e4.compressors] == [c["name"] for c in e4s.compressors]
    assert len(e4.datasets) == 44
    # `fpcbench data fetch --for` sees the generated refs
    wanted = refs_in_experiments([REPO / "experiments/e1-full.yaml"], "sdrbench")
    assert len(wanted["CESM-ATM"]) == 18 and len(wanted["NYX"]) == 6 and len(wanted["Hurricane-ISABEL"]) == 13


def test_expand_errors(tmp_path):
    (tmp_path / "a.yaml").write_text("name: a\ncompressors_from: b.yaml\n")
    (tmp_path / "b.yaml").write_text("name: b\ncompressors_from: a.yaml\n")
    with pytest.raises(ValueError, match="cycle"):
        expand_spec(tmp_path / "a.yaml")
    (tmp_path / "c.yaml").write_text("name: c\ncompressors: []\ncompressors_from: b.yaml\n")
    with pytest.raises(ValueError, match="not both"):
        expand_spec(tmp_path / "c.yaml")
    (tmp_path / "d.yaml").write_text("name: d\ndatasets_from: [{catalog: sdrbench, typo: 1}]\n")
    with pytest.raises(ValueError, match="unknown keys"):
        expand_spec(tmp_path / "d.yaml")


def test_constant_field_is_refused(tmp_path, git_repo):
    from fpcbench.provenance import ProvenanceStore
    from fpcbench.runner import run_experiment

    np.full((8, 8), 3.5, dtype="<f4").tofile(tmp_path / "c.f32")
    exp = f"""
name: const
datasets:
  - {{name: c, path: {tmp_path / 'c.f32'}, dtype: float32, shape: [8, 8]}}
error_bounds:
  - {{mode: rel, value: [1.0e-2]}}
  - {{mode: abs, value: [1.0e-2]}}
compressors:
  - {{name: p, preset: pqe/lorenzo-linear-zstd}}
"""
    with ProvenanceStore(tmp_path / "r.sqlite") as store:
        run_experiment(Experiment.from_yaml(exp), store, spec_yaml=exp, repo=git_repo, pip_freeze=False,
                       log=lambda *_: None)
        rows = {r["eb_mode"]: dict(r) for r in store.query("SELECT eb_mode, status, error FROM run")}
    assert rows["rel"]["status"] == "error" and "constant field" in rows["rel"]["error"]
    assert rows["abs"]["status"] == "ok"   # an absolute bound is still meaningful
