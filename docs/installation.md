# Installation

OpenSG is a Python package (`src/opensg`) with the vendored finite-element core `fe_jax` (`src/fe_jax`). It needs a
64-bit Python 3.11 or newer (`requires-python` in `pyproject.toml`) and runs on Linux. Every computation is in double
precision: `import opensg` sets `jax_enable_x64` (`src/opensg/__init__.py`).

## From the source tree

```console
$ git clone https://github.com/wenbinyugroup/OpenSG.git
$ cd OpenSG
$ pip install -e .
```

The editable install puts the `opensg` command on the path (entry point `opensg.sg_main:main`). The extras of
`pyproject.toml`:

| extra | adds | for |
|---|---|---|
| `dev` | pytest | the test suite ({doc}`developer`) |
| `docs` | sphinx, pydata-sphinx-theme, myst-parser, sphinx-design, sphinx-copybutton, sphinxcontrib-mermaid | this documentation |
| `cuda12`, `cuda13` | `jax[cuda12]`, `jax[cuda13]` | JAX on an NVIDIA GPU |

```console
$ pip install -e ".[dev,docs]"
```

## Conda environment

`environment-cpu.yml` (CPU, used by the continuous integration) and `environment.yml` (GPU, CUDA 12) build the same
set from conda-forge and pip and install the package editable at the end:

```console
$ conda env create -f environment-cpu.yml
$ conda activate opensg
```

Both files take `fenics-basix` 0.12.0 from pip. Its default quadrature on tetrahedra differs from basix 0.8 (tet10:
23 points per element instead of 24). The laws agree with the 0.8 results to 1e-12. The development
environment of the rebuild is `opensg_2_3` on the MSG server (`/home/msg/a/bagla0/conda_envs/opensg_2_3`), built by
the environment report ({ref}`work/EN <ref-rebuild-records>`). Its laws equal those of the older `opensg_2_0` environment bit for bit once the OpenMP build of OpenBLAS
and the same numba were installed (same report, step 4).

## CPU and GPU

JAX takes the GPU when one is visible and the CUDA build of JAX is installed (`pip install -e ".[cuda12]"` or the
`environment.yml` route), else the CPU. `JAX_PLATFORMS=cpu` forces the CPU, as the CI workflow does
(`.github/workflows/tests.yml`). The solvers choose their path from `jax.default_backend()` (see
{doc}`theory/units_solvers`). Set the thread counts of a CPU run with `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and
`OPENBLAS_NUM_THREADS`.

## Dependencies

The list of `pyproject.toml`. The first block is the list of the finite-element core femx, kept as femx has it
(SPEC UPDATE 37). The three packages marked "OpenSG" are what OpenSG adds on top (SPEC UPDATE 38).

| package | used by |
|---|---|
| fenics-basix | reference bases and quadrature of `fe_jax` and `sg_mesh` |
| flax, jax, jaxopt | `fe_jax` and every kernel of `sg_assembly` |
| libigl, matplotlib, meshio, mpi4py, numba, psutil | the femx list |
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

## Check the install

```console
$ python -c "import struct; assert struct.calcsize('P') == 8; import opensg, fe_jax; print('imports ok')"
$ opensg --help
```

The first line is the import check of the CI workflow.
