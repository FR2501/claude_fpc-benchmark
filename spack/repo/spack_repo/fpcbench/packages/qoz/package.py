# Overlay on the robertu94 qoz recipe (itself a wrapper of builtin). See ../../README.md.
try:
    from spack_repo.robertu94.packages.qoz.package import Qoz as _Qoz
except ImportError:
    from spack_repo.builtin.packages.qoz.package import Qoz as _Qoz

from spack.package import *


class Qoz(_Qoz):
    # QoZ 2.0 from the szcompressor repository. Unlike 2023.11.07 (robertu94
    # fork) it defines QoZ_VER_MAJOR etc., which libpressio 1.0.6 needs.
    version(
        "2025.06.08",
        git="https://github.com/szcompressor/QoZ",
        commit="a506cb0b1599f810c6f56e75edfdc418f9fd226f",
    )

    def flag_handler(self, name, flags):
        # QoZ uses std::uint*_t and std::array without including <cstdint> and
        # <array>. Older GCC pulled them in transitively, GCC 15+ does not.
        # Force-including standard headers is harmless with any compiler.
        if name == "cxxflags":
            flags = list(flags) + ["-include", "cstdint", "-include", "array"]
        return (flags, None, None)
