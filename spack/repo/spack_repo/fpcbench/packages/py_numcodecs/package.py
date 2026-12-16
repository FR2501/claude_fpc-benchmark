# Overlay on the builtin py-numcodecs recipe. See ../../README.md.
from spack_repo.builtin.packages.py_numcodecs.package import PyNumcodecs as _PyNumcodecs

from spack.package import *


class PyNumcodecs(_PyNumcodecs):
    # libpressio 1.0.6 +python needs py-numcodecs@0.16.6:, which builtin lacks.
    # 0.16.6 still builds with setuptools, like 0.16.5, but wants numpy 2.
    version("0.16.6", sha256="5e446928af7c40b4dc8f51e960b4c9fb14f617846577d2fcf35ae2f92738f00f")
    depends_on("py-numpy@2:", when="@0.16.6:", type=("build", "link", "run"))

    # @main (and 0.17+) moved to meson-python.
    with default_args(type="build"):
        depends_on("py-meson-python@0.17:", when="@main")
        depends_on("meson@1.6:", when="@main")
