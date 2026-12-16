# Overlay on the builtin digitrounding recipe. See ../../README.md.
from spack_repo.builtin.packages.digitrounding.package import Digitrounding as _Digitrounding

from spack.package import *


class Digitrounding(_Digitrounding):
    # The project is C++ too, but upstream only declares "c", so Spack does not
    # set SPACK_CXX and the CMake configure step fails.
    depends_on("cxx", type="build")
