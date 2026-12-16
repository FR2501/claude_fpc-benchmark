#!/usr/bin/env python3
"""Check that LibPressio's Python bindings load and offer the compressors
that spack/spack.yaml enables. Run it with the Spack environment's Python:

    $(spack location -e fpcbench)/.spack-env/view/bin/python scripts/check-libpressio.py

Extra compressor ids to require can be passed as arguments.
"""
import sys

# LibPressio ids for the variants enabled in spack/spack.yaml.
EXPECTED = {"qoz", "sz3", "zfp", "mgard", "szx", "fpzip", "bit_grooming"}

try:
    import libpressio
except ImportError as exc:
    sys.exit(f"FAIL: cannot import libpressio ({exc}) with {sys.executable}")

available = set(libpressio.supported_compressors())
print("libpressio", getattr(libpressio, "__file__", "?"))
print("compressors:", " ".join(sorted(available)))
missing = (EXPECTED | set(sys.argv[1:])) - available
if missing:
    sys.exit(f"FAIL: missing compressors: {' '.join(sorted(missing))}")
print("OK: all expected compressors are available")
