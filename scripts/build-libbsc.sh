#!/usr/bin/env bash
# Build libbsc (https://github.com/IlyaGrebnov/libbsc) as a shared library for
# fpcbench's `bsc` lossless backend. libbsc is not packaged in Spack or on
# PyPI, so we build a pinned release from source. Needs git, cmake >= 3.24
# and a C/C++ compiler.
#
# Usage: scripts/build-libbsc.sh [PREFIX]   (default: ./.local/libbsc)
# fpcbench finds PREFIX/lib/libbsc.so by default from a checkout; elsewhere set
# FPCBENCH_LIBBSC=/path/to/libbsc.so.
#
# Built without -march=native, OpenMP and CUDA: single-threaded, portable, and
# with the same output on every machine (the compressed size is what E4 measures).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${1:-$HERE/.local/libbsc}"
TAG="${LIBBSC_TAG:-v3.4.1}"
COMMIT="${LIBBSC_COMMIT:-6542faafd0c235975e77e219c77f8227f770fe91}"  # v3.4.1
SRC="$(mktemp -d)"
trap 'rm -rf "$SRC"' EXIT

git -c advice.detachedHead=false clone -q --depth 1 --branch "$TAG" https://github.com/IlyaGrebnov/libbsc "$SRC/libbsc"
got="$(git -C "$SRC/libbsc" rev-parse HEAD)"
if [ "$got" != "$COMMIT" ]; then
  echo "libbsc $TAG is commit $got, expected $COMMIT; refusing to build" >&2
  exit 1
fi
cmake -S "$SRC/libbsc" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DBSC_BUILD_SHARED_LIB=ON -DBSC_ENABLE_NATIVE_COMPILATION=OFF -DBSC_ENABLE_OPENMP=OFF -DBSC_ENABLE_CUDA=OFF \
  >/dev/null
cmake --build "$SRC/build" -j "$(nproc)" >/dev/null
cmake --install "$SRC/build" >/dev/null
lib="$(find "$PREFIX" -name 'libbsc*.so*' -type f | head -1)"
[ -n "$lib" ] || lib="$(find "$PREFIX" -name '*bsc*.so*' | head -1)"
echo "libbsc $TAG ($COMMIT) -> $lib"
echo "$COMMIT" > "$PREFIX/COMMIT"
