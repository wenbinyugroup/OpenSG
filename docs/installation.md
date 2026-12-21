# Installation

OpenSG is a Python package (`src/opensg`) with the vendored finite-element core `fe_jax` (`src/fe_jax`). It needs a
64-bit Python 3.11 or newer (`requires-python` in `pyproject.toml`) and runs on Linux, macOS (Apple Silicon and
Intel) and Windows. Every computation is in double precision: `import opensg` sets `jax_enable_x64` (`src/opensg/__init__.py`).

## Recommended: conda, the same on every system

Install [Miniforge](https://conda-forge.org/download/) (or Miniconda or Anaconda) and Git, then run these four
commands. On Windows run them in the Miniforge Prompt (or Anaconda Prompt), on Linux and macOS in a terminal.

```console
$ git clone https://github.com/wenbinyugroup/OpenSG.git
$ cd OpenSG
$ conda env create -f environment-cpu.yml
$ conda activate opensg
```

This makes a new environment named `opensg` (Python 3.13) and installs OpenSG in it, in editable mode with pytest.
Run `conda activate opensg` in every new terminal before `opensg`. Then check the install (last section).

Notes per system:

| system | note |
|---|---|
| Linux | the reference system of the tests. With an NVIDIA GPU use `environment.yml` (CUDA 12) instead. |
| macOS, Apple Silicon (M1 and newer) | PARDISO (Intel MKL) has no Apple Silicon build, so it is not installed and the direct solves use SciPy SuperLU. The laws agree to round-off (the CI tests pass without PARDISO). |
| macOS, Intel | JAX stops at version 0.4.38 on Intel Macs. The environment file takes that version (and flax 0.10.4) there. |
| Windows | CPU only. Use the Miniforge or Anaconda Prompt, not PowerShell without conda. |

## With pip

In a new virtual environment with a 64-bit Python 3.11 or newer (the Python that ships with macOS is too old):

```console
$ python3 -m venv opensg-env
$ source opensg-env/bin/activate        # Windows: opensg-env\Scripts\activate
$ python -m pip install --upgrade pip
$ git clone https://github.com/wenbinyugroup/OpenSG.git
$ pip install -e ./OpenSG
```

The editable install puts the `opensg` command on the path (entry point `opensg.sg_main:main`). The extras of
`pyproject.toml`:

| extra | adds | for |
|---|---|---|
| `dev` | pytest | the test suite ({doc}`developer`) |
| `docs` | sphinx, pydata-sphinx-theme, myst-parser, sphinx-design, sphinx-copybutton, sphinxcontrib-mermaid | this documentation |
| `cuda12`, `cuda13` | `jax[cuda12]`, `jax[cuda13]` | JAX on an NVIDIA GPU |

```console
$ pip install -e "./OpenSG[dev,docs]"
```

## The two environment files

`environment-cpu.yml` (CPU, every system) and `environment.yml` (GPU, CUDA 12, Linux) build the same set from
conda-forge and pip and install the package editable at the end. Both files take `fenics-basix` 0.12.0 from pip. Its default quadrature on tetrahedra differs from basix 0.8 (tet10:
23 points per element instead of 24).

## CPU and GPU

JAX takes the GPU when one is visible and the CUDA build of JAX is installed (`pip install -e ".[cuda12]"` or the
`environment.yml` route), else the CPU. `JAX_PLATFORMS=cpu` forces the CPU, as the CI workflow does
(`.github/workflows/tests.yml`). The solvers choose their path from `jax.default_backend()` (see
{doc}`theory/units_solvers`). Set the thread counts of a CPU run with `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and
`OPENBLAS_NUM_THREADS`.

## Dependencies

The list of `pyproject.toml`. The first block is the list of the finite-element core FEMx, kept as FEMx has it.
The three packages marked "OpenSG" are what OpenSG adds on top.

| package | used by |
|---|---|
| fenics-basix | reference bases and quadrature of `fe_jax` and `sg_mesh` |
| flax, jax, jaxopt | `fe_jax` and every kernel of `sg_assembly` |
| libigl, matplotlib, meshio, mpi4py, numba, psutil | the FEMx list |
| numpy, scipy | arrays, sparse matrices, SuperLU |
| pyyaml (OpenSG) | the SG yaml reader `sg_utilities.read_sg` |
| pypardiso (OpenSG) | the direct solver (PARDISO), the default |
| pyamg (OpenSG) | the iterative solver `cg_amg` and the `auto` choice above the direct limit |

## Environment variables

| variable | default | meaning |
|---|---|---|
| `JAX_COMPILATION_CACHE_DIR` | `$XDG_CACHE_HOME/opensg_jax`, else `~/.cache/opensg_jax` | folder of the persistent JAX compile cache (`__init__.py`). A new process reuses the compiled kernels. The folder can be cleared at any time. |
| `OPENSG_SLAB_BYTES` | `4e9` | memory budget of one element slab of the assembly (`sg_utilities.slab_budget`) |
| `JAX_PLATFORMS` | (JAX chooses) | `cpu` forces the CPU |

## Troubleshooting

| message | cause and fix |
|---|---|
| `Cannot install on Python version 3.11.x; only versions >=3.7,<3.11 are supported` (while pip builds numba) | the environment holds an old llvmlite or numba and pip fell back to numba 0.56. Install into a new environment (conda route above). |
| `Cannot install opensg ... conflicting dependencies` naming llvmlite or numba | the same cause, reported by the current version. The same fix. |
| `requires a different Python` | the Python is older than 3.11. Use the conda route, which brings Python 3.13. |
| `opensg: command not found` | the environment is not active: `conda activate opensg`. |

## Check the install

```console
$ python -c "import struct; assert struct.calcsize('P') == 8; import opensg, fe_jax; print('imports ok')"
$ opensg --help
```

The first line is the import check of the CI workflow.
