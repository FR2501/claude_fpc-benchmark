#!/usr/bin/env bash
# Run the first benchmark experiments end to end: fetch and verify the SDRBench
# fields they use, run each experiment into one SQLite store, and write a
# report (CSV, Markdown summary, plots) per experiment.
#
# Usage: scripts/run-first-experiments.sh [EXPERIMENT ...]
#   EXPERIMENT  e1, e2, e3 or a path to an experiment YAML (default: e1 e2 e3)
# Environment:
#   FPCBENCH_DATA   data root                  (default: ./data)
#   RESULTS         output directory           (default: ./results)
#   ALLOW_DIRTY=1   run with uncommitted changes (the diff is stored)
#
# Run it from the virtualenv that sees LibPressio (see README, "Installing
# LibPressio with Spack"). Without LibPressio the native PQE runs still work and
# every LibPressio run is recorded as an error.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
export FPCBENCH_DATA="${FPCBENCH_DATA:-$HERE/data}"
RESULTS="${RESULTS:-$HERE/results}"
DB="$RESULTS/first-experiments.sqlite"
mkdir -p "$RESULTS"

declare -A FILES=(
  [e1]=experiments/e1-rd-baseline.yaml
  [e2]=experiments/e2-pqe-vs-sz3-lorenzo.yaml
  [e3]=experiments/e3-fixed-psnr.yaml
)
args=("$@")
[ ${#args[@]} -eq 0 ] && args=(e1 e2 e3)
exps=()
for a in "${args[@]}"; do exps+=("${FILES[$a]:-$a}"); done

step() { printf '\n==> %s\n' "$*"; }

step "Checking the Python environment"
python -c "import fpcbench" 2>/dev/null || { echo "fpcbench is not installed: pip install -e '.[plot]'"; exit 1; }
if python -c "import libpressio" 2>/dev/null; then
  python -c "import libpressio; print('LibPressio compressors:', ' '.join(libpressio.supported_compressors()))"
else
  echo "WARNING: LibPressio Python bindings not found; LibPressio runs will be recorded as errors."
fi
if python -c "import libpressio, pytest" 2>/dev/null; then
  python -m pytest -q tests/test_pressio.py || { echo "LibPressio adapter tests failed; fix before running"; exit 1; }
fi
python -c "import matplotlib" 2>/dev/null || echo "WARNING: matplotlib missing, reports will have no plots (pip install -e '.[plot]')"

step "Fetching and verifying SDRBench fields into $FPCBENCH_DATA"
fpcbench data fetch --for "${exps[@]}"
if [ -n "$(git status --porcelain -- datasets/sdrbench.sha256)" ] && [ "${ALLOW_DIRTY:-0}" != 1 ]; then
  echo
  echo "New checksums were recorded in datasets/sdrbench.sha256 (first download on this machine)."
  echo "Runs refuse uncommitted changes, so commit them first, then re-run this script:"
  echo "  git add datasets/sdrbench.sha256 && git commit -m 'Record SDRBench checksums'"
  exit 2
fi

dirty=()
[ "${ALLOW_DIRTY:-0}" = 1 ] && dirty=(--allow-dirty)
for e in "${exps[@]}"; do
  name=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$e")
  step "Running $name ($e)"
  fpcbench run "$e" --db "$DB" "${dirty[@]}"
  step "Report for $name"
  fpcbench report "$DB" --experiment "$name" --out "$RESULTS/$name"
done

step "Done"
echo "Store:   $DB"
echo "Reports: $RESULTS/<experiment>/summary.md"
echo "Checksums recorded in datasets/sdrbench.sha256; commit that file if it changed."
