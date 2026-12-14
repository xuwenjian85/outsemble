#!/usr/bin/env python
"""Build the bundled OUTRIDER extension ``outsemble._outrider._ol``.

The kernels are vendored from outrider_lite (GPL-2.0-or-later).  The build
needs a Python environment that provides gcc/g++, OpenMP, OpenBLAS and the
Armadillo headers.  By default that is the interpreter running the build; point
``OUTSEMBLE_PYENV`` (or ``OL_PYENV``/``CONDA_PREFIX``) at a conda/micromamba
prefix if the libraries live elsewhere::

    OUTSEMBLE_PYENV=/path/to/pyenv311 pip install --no-build-isolation .
"""
import os
import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ROOT = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(ROOT, "outsemble", "_outrider")
SRC = os.path.join(PKG, "src")
SRC_REL = os.path.join("outsemble", "_outrider", "src")
ENV = (os.environ.get("OUTSEMBLE_PYENV")
       or os.environ.get("OL_PYENV")
       or os.environ.get("CONDA_PREFIX")
       or sys.prefix)

# dpofa/dtrsl are compiled from plain C (src/linpack_c.c, exact Fortran-ABI
# ports with identical arithmetic order) -- no gfortran needed.
ext = Pybind11Extension(
    "outsemble._outrider._ol",
    sources=[os.path.join(SRC_REL, "ol_kernels.cpp"),
             os.path.join(SRC_REL, "lbfgsbR_core.c"),
             os.path.join(SRC_REL, "brent.c"),
             os.path.join(SRC_REL, "blas_shim.c"),
             os.path.join(SRC_REL, "linpack_c.c")] +
            [os.path.join(SRC_REL, "rmath", f) for f in (
                "toms708.c", "pnbinom.c", "dnbinom.c", "dbinom.c",
                "stirlerr.c", "bd0.c", "lgamma.c", "lgammacor.c",
                "chebyshev.c", "gamma.c", "gamma_cody.c", "dpois.c",
                "pbeta.c", "cospi.c", "d1mach.c", "lgamma1p.c", "misc.c")],
    include_dirs=[SRC, os.path.join(SRC, "rmath"), os.path.join(ENV, "include")],
    define_macros=[("ARMA_DONT_USE_WRAPPER", None), ("_OPENMP_198612L", None)],
    libraries=["openblas"],
    library_dirs=[os.path.join(ENV, "lib")],
    extra_compile_args=["-O2", "-fopenmp", "-std=c++14", "-fPIC", "-w"],
    # Link the C++ runtime statically so the wheel only needs the old
    # GLIBCXX symbols allowed by manylinux2014 (this is how the previous
    # 0.2.0 wheels were built).
    extra_link_args=["-fopenmp", "-static-libstdc++", "-static-libgcc"],
    runtime_library_dirs=[os.path.join(ENV, "lib")],
)

setup(ext_modules=[ext], cmdclass={"build_ext": build_ext})
