#!/usr/bin/env bash
# Run E1 and E4 on every field of the four SDRBench sets (Hurricane-ISABEL,
# Miranda, CESM-ATM, NYX; all fields except the Hurricane *.log10 transforms,
# 44 fields at full size; the rule is documented in experiments/e1-full.yaml).
# Same steps as scripts/run-first-experiments.sh, kept separate so that one
# stays small: fetch and verify the fields, run into one SQLite store, report.
#
# Usage: scripts/run-full-experiments.sh [EXPERIMENT ...]
#   EXPERIMENT  e1, e4 or a path to an experiment YAML (default: e1 e4)
# Environment: as for run-first-experiments.sh (FPCBENCH_DATA, RESULTS,
#   ALLOW_DIRTY, FPCBENCH_JOBS, CACHE, VENV_DIR).
#
# What to expect (estimates from the native pipeline at ~1.3 us per value and
# run on one core; LibPressio compressors are much faster):
#   disk     about 7 GB of extracted fields (Hurricane 1.3, Miranda 2.1,
#            CESM-ATM 0.5, NYX 3.2 GB) plus one archive at a time while
#            fetching (up to 2.7 GB for NYX, deleted after extraction).
#   E1-full  44 fields x 7 bounds x 8 compressors = 2464 runs, roughly
#            12-15 CPU hours, mostly the three native PQE arms.
#   E4-full  44 fields x 8 bounds x 18 arms = 6336 runs, roughly 80 CPU hours.
#            Run it overnight on all cores. Finished runs are kept in the store
#            and reused on a re-run (CACHE=full), so an interrupted run loses little.
#   memory   NYX fields are 512^3 float32 (512 MB each); one native run on
#            them needs a few GB. The runner throttles parallel runs to
#            --mem-limit (default 80% of available memory).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
export FPCBENCH_DATA="${FPCBENCH_DATA:-$HERE/data}"
RESULTS="${RESULTS:-$HERE/results}"
DB="$RESULTS/full-experiments.sqlite"
mkdir -p "$RESULTS"

declare -A FILES=(
  [e1]=experiments/e1-full.yaml
  [e4]=experiments/e4-full.yaml
)
args=("$@")
[ ${#args[@]} -eq 0 ] && args=(e1 e4)
exps=()
for a in "${args[@]}"; do exps+=("${FILES[$a]:-$a}"); done

step() { printf '\n==> %s\n' "$*"; }

step "Checking the Python environment"
VENV_DIR="${VENV_DIR:-$HERE/.venv}"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -x "$VENV_DIR/bin/python" ]; then
  echo "Using $VENV_DIR (not activated; activating it for this script)."
  # shellcheck disable=SC1091
  . "$VENV_DIR/bin/activate"
fi
if ! python -c "import fpcbench" 2>/dev/null; then
  echo "fpcbench is not installed in $(command -v python)."
  echo "Run scripts/setup-spack-env.sh (it creates $VENV_DIR with LibPressio), or activate the venv you use."
  exit 1
fi
if ! python -c "import matplotlib" 2>/dev/null; then
  step "Installing the plot extra (numpy pinned to the installed version)"
  constraints="$(mktemp)"
  python -c "import numpy; print('numpy==' + numpy.__version__)" > "$constraints"
  python -m pip install -q -c "$constraints" -e "$HERE[plot]"
  rm -f "$constraints"
fi
if python -c "import libpressio" 2>/dev/null; then
  python -c "import libpressio; print('LibPressio compressors:', ' '.join(libpressio.supported_compressors()))"
else
  echo "WARNING: LibPressio Python bindings not found; LibPressio runs will be recorded as errors."
fi
# compressors_from / datasets_from are expanded, so check the expanded specs
for e in "${exps[@]}"; do fpcbench expand "$e" > /dev/null; done
if for e in "${exps[@]}"; do fpcbench expand "$e"; done | grep -q "type: bsc" \
   && ! python -c "from fpcbench.backends import libbsc; libbsc.load()" 2>/dev/null; then
  step "Building libbsc (needed by the bsc lossless backend)"
  scripts/build-libbsc.sh
fi

step "Fetching and verifying all fields into $FPCBENCH_DATA (about 7 GB)"
fpcbench data fetch --catalog sdrbench --for "${exps[@]}"
if [ -n "$(git status --porcelain -- datasets/)" ] && [ "${ALLOW_DIRTY:-0}" != 1 ]; then
  echo
  echo "New checksums were recorded in datasets/*.sha256 (first download of these fields here)."
  echo "Runs refuse uncommitted changes, so commit them first, then re-run this script:"
  echo "  git add datasets/ && git commit -m 'Record dataset checksums'"
  exit 2
fi

dirty=()
[ "${ALLOW_DIRTY:-0}" = 1 ] && dirty=(--allow-dirty)
for e in "${exps[@]}"; do
  name=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$e")
  step "Running $name ($e)"
  fpcbench run "$e" --db "$DB" --cache "${CACHE:-full}" "${dirty[@]}"
  step "Report for $name"
  fpcbench report "$DB" --experiment "$name" --out "$RESULTS/$name"
done

step "Done"
echo "Store:   $DB"
echo "Reports: $RESULTS/<experiment>/summary.md (plots are split into pages of 12 fields, 8 for E4)"
