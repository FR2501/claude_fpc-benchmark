#!/usr/bin/env bash
# Run the first benchmark experiments end to end: fetch and verify the SDRBench
# fields they use, run each experiment into one SQLite store, and write a
# report (CSV, Markdown summary, plots) per experiment.
#
# Usage: scripts/run-first-experiments.sh [EXPERIMENT ...]
#   EXPERIMENT  e1, e2, e3, e4, e4x, e5, e5x, e6, e6x, e7, e7-2d, e7x or a path
#               to an experiment YAML (default: e4x e4 e1 e2 e3; *x use the
#               small xarray fields). e6* run the equivalence checker
#               (`fpcbench equivalence`) instead of `fpcbench run`.
# Environment:
#   FPCBENCH_DATA   data root                  (default: ./data)
#   RESULTS         output directory           (default: ./results)
#   ALLOW_DIRTY=1   run with uncommitted changes (the diff is stored)
#   FPCBENCH_JOBS   worker processes for `fpcbench run` (default: physical
#                   cores; 1 = serial, for timing comparisons; "all" = every
#                   logical CPU)
#   CACHE           full (default): reuse unchanged runs from the store;
#                   results: also across machines/-j settings, without timings;
#                   off: recompute everything
#
# Uses ./.venv (from scripts/setup-spack-env.sh, sees LibPressio) when it
# exists, activated or not; VENV_DIR=... overrides. Installs the plot/netcdf
# extras if missing, without touching numpy. Without LibPressio the native PQE
# runs still work and every LibPressio run is recorded as an error.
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
  [e4]=experiments/e4-prediction-sdrbench.yaml
  [e4x]=experiments/e4-prediction-xarray.yaml
  [e5]=experiments/e5-interp-bsc.yaml
  [e5x]=experiments/e5-interp-bsc-xarray.yaml
  [e6]=experiments/e6-equivalence-sdrbench.yaml
  [e6x]=experiments/e6-equivalence-xarray.yaml
  [e7]=experiments/e7-scan-order-sdrbench.yaml
  [e7-2d]=experiments/e7-scan-order-sdrbench-2d.yaml
  [e7x]=experiments/e7-scan-order-xarray.yaml
)
args=("$@")
[ ${#args[@]} -eq 0 ] && args=(e4x e4 e1 e2 e3)
exps=()
for a in "${args[@]}"; do exps+=("${FILES[$a]:-$a}"); done

step() { printf '\n==> %s\n' "$*"; }

step "Checking the Python environment"
# Use the project's virtualenv (made by scripts/setup-spack-env.sh) without
# requiring it to be activated; VENV_DIR overrides, an active venv wins.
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
# Optional extras (plots, netCDF fields). Installed with numpy pinned to the
# version already there, so pip never replaces Spack's numpy (libpressio's
# extension is compiled against it).
missing=()
python -c "import matplotlib" 2>/dev/null || missing+=(plot)
python -c "import scipy" 2>/dev/null || missing+=(netcdf)
if [ ${#missing[@]} -gt 0 ]; then
  extras="$(IFS=,; echo "${missing[*]}")"
  step "Installing extras [$extras] (numpy pinned to the installed version)"
  constraints="$(mktemp)"
  python -c "import numpy; print('numpy==' + numpy.__version__)" > "$constraints"
  python -m pip install -q -c "$constraints" -e "$HERE[$extras]"
  rm -f "$constraints"
fi
python -c "import numpy; print('numpy', numpy.__version__, 'from', numpy.__file__)"
if python -c "import libpressio" 2>/dev/null; then
  python -c "import libpressio; print('LibPressio compressors:', ' '.join(libpressio.supported_compressors()))"
else
  echo "WARNING: LibPressio Python bindings not found; LibPressio runs will be recorded as errors."
fi
if python -c "import libpressio, pytest" 2>/dev/null; then
  python -m pytest -q tests/test_pressio.py || { echo "LibPressio adapter tests failed; fix before running"; exit 1; }
fi
if grep -q "type: bsc" "${exps[@]}" && ! python -c "from fpcbench.backends import libbsc; libbsc.load()" 2>/dev/null; then
  step "Building libbsc (needed by the bsc lossless backend)"
  scripts/build-libbsc.sh
fi
step "Fetching and verifying dataset fields into $FPCBENCH_DATA"
for cat in sdrbench xarray; do
  fpcbench data fetch --catalog "$cat" --for "${exps[@]}"
done
if [ -n "$(git status --porcelain -- datasets/)" ] && [ "${ALLOW_DIRTY:-0}" != 1 ]; then
  echo
  echo "New checksums were recorded in datasets/*.sha256 (first download on this machine)."
  echo "Runs refuse uncommitted changes, so commit them first, then re-run this script:"
  echo "  git add datasets/ && git commit -m 'Record dataset checksums'"
  exit 2
fi

dirty=()
[ "${ALLOW_DIRTY:-0}" = 1 ] && dirty=(--allow-dirty)
for e in "${exps[@]}"; do
  name=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$e")
  if [[ "$name" == e6-equivalence* ]]; then
    step "Equivalence check $name ($e)"
    fpcbench equivalence "$e" --out "$RESULTS/$name" "${dirty[@]}"
    continue
  fi
  step "Running $name ($e)"
  fpcbench run "$e" --db "$DB" --cache "${CACHE:-full}" "${dirty[@]}"
  step "Report for $name"
  fpcbench report "$DB" --experiment "$name" --out "$RESULTS/$name"
done

step "Done"
echo "Store:   $DB"
echo "Reports: $RESULTS/<experiment>/summary.md"
echo "Checksums live in datasets/*.sha256; commit them if they changed."
