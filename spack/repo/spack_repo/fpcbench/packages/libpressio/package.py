# Overlay on the robertu94 libpressio recipe. See ../../README.md.
from spack_repo.robertu94.packages.libpressio.package import Libpressio as _Libpressio

from spack.package import *


class Libpressio(_Libpressio):
    # Upstream's qoz dependencies stop at @:1.0.5, so with 1.0.6 QoZ is never
    # built and CMake cannot find it. 1.0.6's qoz plugin uses the QoZ_VER_*
    # macros, which QoZ only has from 2.0 (2025.06.08 in our qoz overlay).
    depends_on("qoz@2025.06.08:", when="@1.0.6:+qoz")

    # SWIG 4.3 added a third argument to SWIG_Python_AppendOutput, which the
    # generated Python wrapper of 1.0.6 does not compile against. Builtin's
    # newest release below 4.3 is 4.1.1. Keep the swig-fortran fork out: it
    # sorts above 4.1.1 and would otherwise be picked.
    depends_on("swig@:4.2", when="@:1.0.6+python", type="build")
    conflicts(
        "^swig@4.0.2-fortran,4.1.0-fortran,4.1.1-fortran,fortran",
        when="@:1.0.6+python",
        msg="build the Python wrapper with mainline SWIG",
    )
