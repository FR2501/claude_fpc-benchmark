# fpcbench Spack recipe overlay

Small fixes on top of the `robertu94` and `builtin` Spack recipes that LibPressio
1.0.6 needs on current toolchains (found on Manjaro with GCC 16 and Python 3.14).
Each recipe subclasses the upstream one and only adds what is missing, so
upstream updates still flow through. `spack/spack.yaml` registers this
repository ahead of the others.

| Package | Fix |
| --- | --- |
| `libpressio` | depends on `qoz` for 1.0.6+ (upstream only covers `@:1.0.5`); pins `swig@:4.2` for the Python wrapper |
| `qoz` | adds QoZ 2.0 (`2025.06.08`, szcompressor/QoZ), which has the `QoZ_VER_*` macros 1.0.6 needs; adds the missing `<cstdint>`/`<array>` includes |
| `py-numcodecs` | adds 0.16.6 (needed by libpressio 1.0.6 `+python`); adds the meson build deps of `@main` |
| `digitrounding` | declares the C++ compiler dependency it needs |

These could be upstreamed to robertu94/spack_packages and spack/spack-packages
once they have been tested on more machines. Delete a recipe here when upstream
has the fix.
