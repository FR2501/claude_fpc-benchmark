#!/usr/bin/env bash
# Build LibPressio with Python bindings through Spack and install fpcbench
# into a virtualenv on top of it. Safe to re-run; each step is skipped if done.
#
# Usage: scripts/setup-spack-env.sh [SPACK_ROOT] [VENV_DIR]
#   SPACK_ROOT  where to clone Spack            (default: ~/spack)
#   VENV_DIR    virtualenv for fpcbench          (default: ./.venv)
# Environment:
#   SPACK_VERSION    Spack release tag            (default: v1.2.2)
#   SPACK_ENV_NAME   Spack environment name       (default: fpcbench)
#   ROBERTU94_REPO   clone of robertu94 packages  (default: ~/robertu94_packages)
#   JOBS             parallel build jobs          (default: nproc)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPACK_ROOT="${1:-$HOME/spack}"
VENV_DIR="${2:-$HERE/.venv}"
SPACK_VERSION="${SPACK_VERSION:-v1.2.2}"
SPACK_ENV_NAME="${SPACK_ENV_NAME:-fpcbench}"
ROBERTU94_REPO="${ROBERTU94_REPO:-$HOME/robertu94_packages}"
JOBS="${JOBS:-$(nproc)}"

step() { printf '\n==> %s\n' "$*"; }

step "Spack $SPACK_VERSION in $SPACK_ROOT"
if [ ! -d "$SPACK_ROOT" ]; then
  git clone -c feature.manyFiles=true --depth=2 --branch="$SPACK_VERSION" \
    https://github.com/spack/spack.git "$SPACK_ROOT"
fi
# shellcheck disable=SC1091
. "$SPACK_ROOT/share/spack/setup-env.sh"
spack --version

step "Compilers"
spack compiler find >/dev/null
spack compiler list

step "robertu94 package repository in $ROBERTU94_REPO"
if [ ! -d "$ROBERTU94_REPO" ]; then
  git clone --depth=1 https://github.com/robertu94/spack_packages "$ROBERTU94_REPO"
fi
if ! spack repo list | grep -q robertu94; then
  spack repo add "$ROBERTU94_REPO/spack_repo/robertu94"
fi
spack repo list

step "Spack environment '$SPACK_ENV_NAME'"
if ! spack env list | grep -qw "$SPACK_ENV_NAME"; then
  spack env create "$SPACK_ENV_NAME" "$HERE/spack/spack.yaml"
fi
spack -e "$SPACK_ENV_NAME" concretize -f
spack -e "$SPACK_ENV_NAME" install -j "$JOBS" --fail-fast

ENV_DIR="$(spack location -e "$SPACK_ENV_NAME")"
VIEW="$ENV_DIR/.spack-env/view"

step "Check the bindings with the environment's Python"
"$VIEW/bin/python" -c "import libpressio; print('compressors:', sorted(libpressio.supported_compressors()))"

step "Virtualenv in $VENV_DIR (sees Spack's numpy and libpressio)"
if [ ! -d "$VENV_DIR" ]; then
  "$VIEW/bin/python" -m venv --system-site-packages "$VENV_DIR"
fi
if ! grep -q FPCBENCH_SPACK_ENV "$VENV_DIR/bin/activate"; then
  printf '\n# recorded by fpcbench provenance capture\nexport FPCBENCH_SPACK_ENV=%q\n' "$ENV_DIR" \
    >> "$VENV_DIR/bin/activate"
fi
"$VENV_DIR/bin/python" -m pip install --upgrade pip
# numpy is already satisfied by Spack's build; pip must not replace it.
"$VENV_DIR/bin/python" -m pip install -e "$HERE[dev]"
"$VENV_DIR/bin/python" -c "import numpy, libpressio, fpcbench; print('numpy', numpy.__version__, numpy.__file__)"

step "Done"
echo "Activate with:  source $VENV_DIR/bin/activate"
echo "Then run:       pytest tests/test_pressio.py"
