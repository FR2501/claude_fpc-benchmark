"""Command line: ``fpcbench run | report | data | merge | list | equivalence``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fpcbench")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run or resume an experiment")
    r.add_argument("experiment", type=Path, help="experiment YAML file")
    r.add_argument("--db", type=Path, required=True, help="SQLite provenance store")
    r.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes (diff is stored)")
    r.add_argument("--resume", metavar="EXPERIMENT_ID", help="continue an interrupted experiment")
    r.add_argument("--no-pip-freeze", action="store_true")
    r.add_argument("--jobs", "-j", metavar="N",
                   help="worker processes: N, 'auto' (physical cores) or 'all' (logical CPUs); "
                        "default $FPCBENCH_JOBS or auto. 1 = serial, in-process (use for timing-critical runs)")
    r.add_argument("--threads-per-worker", type=int, metavar="T",
                   help="set OMP/OpenBLAS/MKL/numba thread counts to T (default: 1 when parallel, "
                        "library default when serial)")
    r.add_argument("--pin", action="store_true", help="pin each worker to one CPU (one per physical core)")
    r.add_argument("--mem-limit", metavar="SIZE",
                   help="memory budget for runs in flight when parallel: e.g. 24G, 512M, or a share of "
                        "MemAvailable such as 80%% (default $FPCBENCH_MEM_LIMIT or 80%%)")
    r.add_argument("--max-runs-per-worker", type=int, default=200, metavar="N",
                   help="replace each worker after N runs, against slow leaks in compressors (0 = never; "
                        "workers are also replaced when their memory grows by more than 1 GiB)")
    r.add_argument("--cache", choices=("full", "results", "off"), default="full",
                   help="reuse earlier runs from this store whose inputs, config, build and relevant code are "
                        "unchanged: 'full' (default) only when timings are comparable too (same machine and "
                        "execution settings), 'results' also otherwise (copies sizes/errors, not timings), "
                        "'off' recomputes everything")
    r.add_argument("--no-cache", "--force", dest="cache", action="store_const", const="off",
                   help="same as --cache off")

    m = sub.add_parser("merge", help="merge shard databases into one store")
    m.add_argument("target", type=Path)
    m.add_argument("shards", type=Path, nargs="+")

    sub.add_parser("list", help="list registered components and presets")
    ex = sub.add_parser("expand", help="print an experiment with compressors_from/datasets_from inlined")
    ex.add_argument("experiment", type=Path)

    eq = sub.add_parser("equivalence", help="E6: check PQE with Lorenzo against direct quantization")
    eq.add_argument("experiment", type=Path, help="experiment YAML (datasets, error_bounds, Lorenzo arms)")
    eq.add_argument("--out", "-o", type=Path, required=True)
    eq.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes")

    rep = sub.add_parser("report", help="CSV, Markdown summary and plots for an experiment")
    rep.add_argument("db", type=Path)
    rep.add_argument("--experiment", "-e", required=True, help="experiment name (latest run) or id")
    rep.add_argument("--out", "-o", type=Path, required=True)
    rep.add_argument("--baseline", help="compressor name to compare against")
    rep.add_argument("--candidate", help="compressor name compared to the baseline")
    rep.add_argument("--reference", help="compressor every other one is compared to by size at each bound "
                                         "(size_vs_reference.png; overrides the experiment's report hint)")

    d = sub.add_parser("data", help="dataset catalog: list, fetch, verify")
    dsub = d.add_subparsers(dest="data_cmd", required=True)
    for name, hlp in (("list", "list catalog datasets and fields"), ("fetch", "download, extract, checksum"),
                      ("verify", "check present files against recorded checksums")):
        dp = dsub.add_parser(name, help=hlp)
        dp.add_argument("--catalog", default="sdrbench")
        dp.add_argument("--data-root", type=Path, help="default: $FPCBENCH_DATA or ./data")
        if name == "fetch":
            dp.add_argument("dataset", nargs="?", help="dataset name (or use --for)")
            dp.add_argument("fields", nargs="*", help="field names (default: all)")
            dp.add_argument("--for", dest="for_experiments", type=Path, nargs="+", metavar="EXPERIMENT",
                            help="fetch every catalog field these experiment files reference")
            dp.add_argument("--keep-archive", action="store_true",
                            help="keep downloaded archives and stored files that fields are derived from")
            dp.add_argument("--source", choices=("auto", "hf", "archive"), default="auto",
                            help="auto: per-file Hugging Face mirror where the manifest has one, else the "
                                 "provider's archive (default)")
        if name == "list":
            dp.add_argument("datasets", nargs="*", help="only these datasets")
            dp.add_argument("--kind", action="append", help="only fields of this kind (repeatable)")
            dp.add_argument("--summary", action="store_true", help="one line per dataset, no fields")

    args = ap.parse_args(argv)
    if args.cmd == "run":
        from fpcbench.parallel import Execution, default_workers, parse_jobs, worker_env

        jobs = parse_jobs(args.jobs) if args.jobs is not None else default_workers()
        threads = args.threads_per_worker
        if threads is None and jobs > 1:
            threads = 1
        if jobs == 1 and threads is not None:
            # Serial runs execute in this process: set the caps before NumPy and
            # the compressors are imported.
            import os

            os.environ.update(worker_env(threads))
        from fpcbench.provenance import ProvenanceStore
        from fpcbench.runner import Experiment, run_experiment

        exp, text = Experiment.from_file(args.experiment)
        execution = Execution(workers=jobs, threads_per_worker=threads, pin=args.pin, mem_limit=args.mem_limit,
                              max_runs_per_worker=args.max_runs_per_worker)
        with ProvenanceStore(args.db) as store:
            eid = run_experiment(
                exp, store, spec_yaml=text, allow_dirty=args.allow_dirty, resume=args.resume,
                pip_freeze=not args.no_pip_freeze, execution=execution, cache=args.cache,
            )
        print(f"experiment {eid} -> {args.db}")
    elif args.cmd == "merge":
        from fpcbench.provenance import ProvenanceStore

        with ProvenanceStore(args.target) as store:
            for s in args.shards:
                store.merge(s)
    elif args.cmd == "report":
        from fpcbench.report import report

        for f in report(args.db, args.experiment, args.out, baseline=args.baseline, candidate=args.candidate,
                          reference=args.reference):
            print(f)
    elif args.cmd == "data":
        from fpcbench.catalog import Catalog

        cat = Catalog.load(args.catalog)
        if args.data_cmd == "list":
            for ds, info in cat.datasets.items():
                if args.datasets and ds not in args.datasets:
                    continue
                entries = [e for e in cat.dataset_fields(ds) if not args.kind or e.kind in args.kind]
                if not entries:
                    continue
                kinds = sorted({e.kind for e in entries})
                print(f"{ds}: {info['dtype']}{info['shape']}, {len(entries)} fields ({', '.join(kinds)}), "
                      f"archive {info.get('archive_size_note', '')}{', HF mirror' if info.get('hf') else ''}")
                if args.summary:
                    continue
                for e in entries:
                    present = cat.path(e, args.data_root).exists()
                    rec = "sha256 recorded" if cat.expected(e.relpath) else "no checksum yet"
                    print(f"  {e.ref:<48} {'present' if present else 'missing':<8} {rec}")
        elif args.data_cmd == "fetch":
            if args.for_experiments:
                wanted = refs_in_experiments(args.for_experiments, cat.name)
            elif args.dataset:
                wanted = {args.dataset: list(args.fields)}
            else:
                ap.error("data fetch needs a dataset or --for EXPERIMENT")
            for ds, fields in wanted.items():
                for p in cat.fetch(ds, fields or None, root=args.data_root, keep_archive=args.keep_archive,
                                   source=args.source):
                    print(p)
        else:
            res = cat.verify(root=args.data_root)
            bad = [k for k, v in res.items() if v in ("MISMATCH", "WRONG SIZE")]
            if bad:
                print(f"{len(bad)} file(s) failed: {', '.join(bad)}")
                return 1
    elif args.cmd == "equivalence":
        from fpcbench.equivalence import run as run_equivalence

        for f in run_equivalence(args.experiment, args.out, allow_dirty=args.allow_dirty):
            print(f)
    elif args.cmd == "expand":
        from fpcbench.runner import Experiment

        exp, text = Experiment.from_file(args.experiment)
        exp.resolved()  # validates every compressor spec
        print(text, end="")
    elif args.cmd == "list":
        from fpcbench import registry
        from fpcbench.factory import PQE_PRESETS

        for kind in registry.KINDS:
            print(f"{kind}: {', '.join(registry.names(kind)) or '-'}")
        print("presets:", ", ".join(sorted(PQE_PRESETS)))
    return 0


def refs_in_experiments(paths: list[Path], catalog: str) -> dict[str, list[str]]:
    """``{dataset: [field, ...]}`` for every ``ref: <catalog>:...`` in the files
    (read as plain YAML, so this works before the data exists)."""
    import yaml

    from fpcbench.runner import expand_spec

    out: dict[str, list[str]] = {}
    for p in paths:
        doc = yaml.safe_load(p.read_text()) or {}
        if "datasets_from" in doc or "compressors_from" in doc:
            doc = expand_spec(p)
        for d in doc.get("datasets", []):
            ref = d.get("ref") if isinstance(d, dict) else None
            if not ref or not ref.startswith(catalog + ":"):
                continue
            ds, field = ref.split(":", 1)[1].split("/", 1)
            lst = out.setdefault(ds, [])
            if field not in lst:
                lst.append(field)
    return out


if __name__ == "__main__":
    sys.exit(main())
