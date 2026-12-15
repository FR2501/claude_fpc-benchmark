"""Command line: ``fpcbench run``, ``fpcbench merge``, ``fpcbench list``."""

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

    m = sub.add_parser("merge", help="merge shard databases into one store")
    m.add_argument("target", type=Path)
    m.add_argument("shards", type=Path, nargs="+")

    sub.add_parser("list", help="list registered components and presets")

    args = ap.parse_args(argv)
    if args.cmd == "run":
        from fpcbench.provenance import ProvenanceStore
        from fpcbench.runner import Experiment, run_experiment

        text = args.experiment.read_text()
        exp = Experiment.from_yaml(text)
        with ProvenanceStore(args.db) as store:
            eid = run_experiment(
                exp, store, spec_yaml=text, allow_dirty=args.allow_dirty, resume=args.resume,
                pip_freeze=not args.no_pip_freeze,
            )
        print(f"experiment {eid} -> {args.db}")
    elif args.cmd == "merge":
        from fpcbench.provenance import ProvenanceStore

        with ProvenanceStore(args.target) as store:
            for s in args.shards:
                store.merge(s)
    elif args.cmd == "list":
        from fpcbench import registry
        from fpcbench.factory import PQE_PRESETS

        for kind in registry.KINDS:
            print(f"{kind}: {', '.join(registry.names(kind)) or '-'}")
        print("presets:", ", ".join(sorted(PQE_PRESETS)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
