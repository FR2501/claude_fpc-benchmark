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
#   JOBS             parallel build jobs          (default: nproc)
#   SPACK_SYSTEM_TOOLS  1: reuse system build tools via `spack external find`
#                       0: let Spack build everything (default: 1)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPACK_ROOT="${1:-$HOME/spack}"
VENV_DIR="${2:-$HERE/.venv}"
SPACK_VERSION="${SPACK_VERSION:-v1.2.2}"
SPACK_ENV_NAME="${SPACK_ENV_NAME:-fpcbench}"
JOBS="${JOBS:-$(nproc)}"

step() { printf '\n==> %s\n' "$*"; }

step "Prerequisites"
# zfp's Spack recipe always requires a Fortran compiler (even without its
# Fortran bindings), so concretization fails without one.
missing=()
for tool in git make patch curl python3 cc c++ gfortran; do
  command -v "$tool" >/dev/null || missing+=("$tool")
done
if [ ${#missing[@]} -gt 0 ]; then
  echo "Missing: ${missing[*]}" >&2
  echo "Install them with your package manager, for example:" >&2
  echo "  Arch/Manjaro:  sudo pacman -S --needed base-devel git curl python gcc-fortran" >&2
  echo "  Debian/Ubuntu: sudo apt install build-essential git curl python3 patch gfortran" >&2
  echo "  Fedora/RHEL:   sudo dnf install gcc gcc-c++ make patch git curl python3 gcc-gfortran" >&2
  exit 1
fi

step "Spack $SPACK_VERSION in $SPACK_ROOT"
if [ ! -f "$SPACK_ROOT/share/spack/setup-env.sh" ]; then
  if [ -d "$SPACK_ROOT" ] && [ -n "$(ls -A "$SPACK_ROOT")" ]; then
    # Directory exists without Spack in it, e.g. only a restored install
    # tree (opt/spack) from a CI cache: check Spack out in place.
    git -C "$SPACK_ROOT" init -q
    git -C "$SPACK_ROOT" config feature.manyFiles true
    git -C "$SPACK_ROOT" fetch -q --depth=2 https://github.com/spack/spack.git "refs/tags/$SPACK_VERSION"
    git -C "$SPACK_ROOT" checkout -q FETCH_HEAD
  else
    git clone -c feature.manyFiles=true --depth=2 --branch="$SPACK_VERSION" \
      https://github.com/spack/spack.git "$SPACK_ROOT"
  fi
fi
# shellcheck disable=SC1091
. "$SPACK_ROOT/share/spack/setup-env.sh"
spack --version

step "Compilers"
spack compiler find >/dev/null
spack compiler list
# Spack 1.x registers gcc as a package; check that it saw gfortran too.
# (Capture output first: with pipefail, `grep -q` closing the pipe early makes
# spack fail with "cannot read 'packages' configuration".)
packages_cfg="$(spack config get packages)"
if ! grep -q "fortran:" <<<"$packages_cfg"; then
  echo "Spack found no Fortran compiler. Install gfortran (see above), then re-run." >&2
  exit 1
fi

step "Spack environment '$SPACK_ENV_NAME'"
# The package repositories (robertu94's LibPressio recipes, pinned, and our
# fix-up overlay in spack/repo) are declared in spack/spack.yaml, so there is
# nothing to clone or `spack repo add` by hand. An older manual
# `spack repo add .../robertu94` in ~/.spack is harmless: the environment's
# entry of the same name wins.
#
# Recreate the environment whenever spack/spack.yaml changed since it was
# created (e.g. after a git pull), so new fixes are picked up. This only
# drops the environment definition; installed packages stay in the store
# and are reused.
src_sum="$(sha256sum "$HERE/spack/spack.yaml" | cut -d' ' -f1)"
env_exists() { grep -qw "$SPACK_ENV_NAME" <<<"$(spack env list)"; }
if env_exists; then
  stamp="$(spack location -e "$SPACK_ENV_NAME")/.fpcbench-source-sha256"
  if [ "$(cat "$stamp" 2>/dev/null)" != "$src_sum" ]; then
    echo "spack/spack.yaml changed since '$SPACK_ENV_NAME' was created; recreating it."
    spack env rm -y "$SPACK_ENV_NAME"
  fi
fi
if ! env_exists; then
  # Create from a copy with the overlay's path made absolute. (Spack would
  # rewrite the relative path itself, but warns "No repo.yaml found in
  # .../environments/<name>/repo/..." first, which is harmless but alarming.)
  tmp_manifest="$(mktemp -d)/spack.yaml"
  sed "s|^\(\s*fpcbench:\s*\)repo/spack_repo/fpcbench\s*\$|\1$HERE/spack/repo/spack_repo/fpcbench|" \
    "$HERE/spack/spack.yaml" > "$tmp_manifest"
  spack env create "$SPACK_ENV_NAME" "$tmp_manifest"
  rm -r "$(dirname "$tmp_manifest")"
  echo "$src_sum" > "$(spack location -e "$SPACK_ENV_NAME")/.fpcbench-source-sha256"
fi
spack -e "$SPACK_ENV_NAME" repo list
# Reuse the system's build tools instead of compiling them. Saves time, and
# avoids old tool versions that no longer compile against new system headers
# (e.g. tar@1.35 on rolling distributions). tar is made non-buildable so
# Spack never falls back to building it. Externals are written into the
# environment's spack.yaml and recorded in spack.lock.
if [ "${SPACK_SYSTEM_TOOLS:-1}" = 1 ]; then
  spack -e "$SPACK_ENV_NAME" external find --not-buildable tar
  # Only tools here, no libraries: an external xz, bzip2, zstd or curl
  # can lack its headers (Debian/Ubuntu split them into -dev packages), and
  # Spack's Python then silently builds without _lzma, _bz2 or _zstd.
  spack -e "$SPACK_ENV_NAME" external find \
    cmake gmake autoconf automake libtool m4 pkgconf perl gawk sed grep \
    gzip diffutils findutils git
fi
spack -e "$SPACK_ENV_NAME" concretize -f
spack -e "$SPACK_ENV_NAME" install -j "$JOBS" --fail-fast

ENV_DIR="$(spack location -e "$SPACK_ENV_NAME")"
VIEW="$ENV_DIR/.spack-env/view"

step "Check the bindings with the environment's Python"
"$VIEW/bin/python" "$HERE/scripts/check-libpressio.py"

step "Virtualenv in $VENV_DIR (sees Spack's numpy and libpressio)"
# The venv must see the Spack *view's* site-packages, where libpressio and
# numpy are linked in. --system-site-packages alone is not enough: venv
# resolves the view's python symlink to the Python package's own store
# prefix, whose site-packages has neither. So we add a .pth file that puts the
# view's site-packages on sys.path.
view_py_ver="$("$VIEW/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
# Replace a venv made from a different Python (or not a venv at all). It is
# moved aside, not deleted.
if [ -e "$VENV_DIR" ]; then
  venv_py_ver="$("$VENV_DIR/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true)"
  if [ "$venv_py_ver" != "$view_py_ver" ] || [ ! -f "$VENV_DIR/pyvenv.cfg" ]; then
    old="$VENV_DIR.old-$(date +%Y%m%d-%H%M%S)"
    echo "$VENV_DIR is not a Python $view_py_ver venv; moving it to $old (delete it when no longer needed)."
    mv "$VENV_DIR" "$old"
  fi
fi
if [ ! -e "$VENV_DIR" ]; then
  "$VIEW/bin/python" -m venv --system-site-packages "$VENV_DIR"
fi
venv_site="$("$VENV_DIR/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
: > "$venv_site/fpcbench-spack-view.pth"
for d in "$VIEW/lib/python$view_py_ver/site-packages" "$VIEW/lib64/python$view_py_ver/site-packages"; do
  if [ -d "$d" ]; then echo "$d" >> "$venv_site/fpcbench-spack-view.pth"; fi
done
# A numpy that pip put into the venv earlier would shadow Spack's (the .pth
# entries come after the venv's own site-packages). Remove it.
numpy_in_venv() {
  "$VENV_DIR/bin/python" - <<'PY' 2>/dev/null
import os, sys
import numpy
sys.exit(0 if os.path.abspath(numpy.__file__).startswith(sys.prefix + os.sep) else 1)
PY
}
if numpy_in_venv; then
  echo "Removing the venv's own numpy so Spack's is used."
  "$VENV_DIR/bin/python" -m pip uninstall -y numpy
fi
if ! grep -q FPCBENCH_SPACK_ENV "$VENV_DIR/bin/activate"; then
  printf '\n# recorded by fpcbench provenance capture\nexport FPCBENCH_SPACK_ENV=%q\n' "$ENV_DIR" \
    >> "$VENV_DIR/bin/activate"
fi
"$VENV_DIR/bin/python" -m pip install --upgrade pip
# numpy is already satisfied by Spack's build; pip must not replace it.
# libpressio's extension was compiled against exactly that numpy.
constraints="$(mktemp)"
"$VIEW/bin/python" -c "import numpy; print('numpy==' + numpy.__version__)" > "$constraints"
"$VENV_DIR/bin/python" -m pip install -c "$constraints" -e "$HERE[dev,plot,netcdf]"
rm -f "$constraints"
"$VENV_DIR/bin/python" -c "import numpy, libpressio, fpcbench; print('numpy', numpy.__version__, numpy.__file__)"
if numpy_in_venv; then
  echo "pip installed its own numpy into $VENV_DIR; libpressio needs Spack's. See README, Troubleshooting." >&2
  exit 1
fi

step "Done"
if ! grep -qs "share/spack/setup-env.sh" "$HOME/.bashrc"; then
  echo "Spack is not on your PATH in new shells. To fix that:"
  echo "  echo '. $SPACK_ROOT/share/spack/setup-env.sh' >> ~/.bashrc"
fi
echo "Activate with:  source $VENV_DIR/bin/activate"
echo "Then run:       pytest tests/test_pressio.py"
