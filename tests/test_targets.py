import math

import numpy as np
import pytest

from fpcbench import ErrorBound
from fpcbench.factory import make_compressor
from fpcbench.provenance import ProvenanceStore
from fpcbench.runner import Experiment, psnr_to_abs_sz3, run_experiment, search_bound_for_psnr


def test_sz3_conversion_matches_uniform_error_model():
    # SZ3's formula is the uniform model (MSE = eb^2 / 3) with a ~0.04 dB margin.
    eb = psnr_to_abs_sz3(60.0, 1.0)
    uniform = math.sqrt(3) * 10 ** (-60 / 20)
    assert eb == pytest.approx(uniform, rel=0.01) and eb < uniform


def test_search_finds_loosest_feasible_bound():
    # PSNR = 100 - 20 log10(eb / 1e-5), bytes falling with eb
    probe = lambda eb: (int(1e6 / (1 + eb * 1e4)), 100 - 20 * math.log10(eb / 1e-5))  # noqa: E731
    eb, trace = search_bound_for_psnr(probe, 80.0, 1e-6, tolerance_db=0.01)
    assert probe(eb)[1] >= 80.0
    assert probe(eb)[1] - 80.0 < 0.01
    assert len(trace) < 40


def test_search_reports_infeasible():
    eb, trace = search_bound_for_psnr(lambda eb: (1, 10.0), 80.0, 1e-3, max_probes=5)
    assert eb is None and len(trace) == 5


def test_reconstruction_fast_path_equals_decoder():
    x = np.random.default_rng(3).standard_normal((12, 13, 14)).cumsum(0).astype(np.float32)
    c = make_compressor({"preset": "pqe/lorenzo-linear-huffman-zstd"})
    enc, y = c.compress_with_reconstruction(x, ErrorBound("abs", 1e-2))
    assert np.array_equal(y, c.decompress(enc))
    assert enc.payload == c.compress(x, ErrorBound("abs", 1e-2)).payload


def test_target_runs(tmp_path, git_repo):
    exp = Experiment.model_validate({
        "name": "t",
        "datasets": [{"name": "s", "synthetic": "smooth", "shape": [24, 24, 24], "seed": 2}],
        "targets": [{"value": [50, 70], "strategy": "convert"}, {"value": [50, 70], "strategy": "search"}],
        "compressors": [{"name": "pqe", "preset": "pqe/lorenzo-linear-zstd"}],
        "warmup": False,
    })
    with ProvenanceStore(tmp_path / "t.sqlite") as store:
        run_experiment(exp, store, repo=git_repo, pip_freeze=False, log=lambda *_: None)
        runs = {(r["eb_mode"], r["eb_value"]): dict(r) for r in store.query("SELECT * FROM run")}
        metric = lambda rid, n: store.query(  # noqa: E731
            "SELECT value FROM metric WHERE run_id=? AND name=?", (rid, n))[0]["value"]
        assert {r["status"] for r in runs.values()} == {"ok"}
        for t in (50, 70):
            conv, srch = runs[("psnr/convert", t)], runs[("psnr/search", t)]
            assert metric(srch["run_id"], "error:psnr") >= t
            assert srch["eb_abs"] >= conv["eb_abs"]
            assert srch["compressed_bytes"] <= conv["compressed_bytes"]
            assert metric(srch["run_id"], "search:probes") >= 2
        # without warm-up: one timing sample per phase
        assert store.query("SELECT COUNT(*) AS n FROM timing")[0]["n"] == len(runs) * 2
