# Contributing to OpenSG

Thank you for helping with OpenSG. Questions go to [SUPPORT.md](SUPPORT.md), and everyone taking part follows the
[Code of Conduct](CODE_OF_CONDUCT.md). Contributions are licensed under the Apache License 2.0 ([LICENSE](LICENSE)).

Maintainer: Akshat Bagla (GitHub `bagla0`).

## Set up the environment

OpenSG runs on Linux x86-64 with a 64-bit Python 3.13.

```bash
git clone https://github.com/wenbinyugroup/OpenSG.git
cd OpenSG
conda env create -f environment-cpu.yml        # environment.yml on a machine with an NVIDIA GPU (CUDA 12)
conda activate opensg
```

The environment file installs every dependency of `pyproject.toml` and OpenSG itself in editable mode with the `dev`
extra (pytest), so edits under `src/` are live. It pins the versions with which every test passes: some unit tests
compare arrays bit for bit, and newer jax, numpy or scipy releases change the last digits. Use it for development. Pass `-n <name>` to `conda env create` for another
environment name, for example `-n opensg_2_3` for the 2.3 line.

Into an existing conda environment, without the pins (enough to use OpenSG, not to reproduce the bit-for-bit unit
tests):

```bash
conda install -c conda-forge python=3.13 pip fenics-basix=0.8.0
pip install -e ".[dev]"
```

`fenics-basix` 0.8.0 comes from conda-forge: the newer basix that pip takes from PyPI lacks a quadrature name OpenSG
uses. Check the interpreter and the import:

```bash
python -c "import struct; assert struct.calcsize('P') == 8; import opensg; print(opensg.__file__)"
```

## Where things are

| path | content |
|---|---|
| `src/opensg/sg_main.py` | the `opensg` command: arguments, screen messages, `run(yaml)`. No physics. |
| `src/opensg/sg_homo.py` | the homogenization pipeline only: read, batches, constraints, kernel, solve, law |
| `src/opensg/sg_mesh.py` | basis and quadrature tables, element batches of mixed meshes, boundary SGs |
| `src/opensg/sg_assembly.py` | the element kernel and its periodic assembly (solid and shell) |
| `src/opensg/sg_constraints.py` | periodic renumbering, Dirichlet values, Lagrange rows |
| `src/opensg/sg_solvers/` | the solvers, reached only through `make_solver` |
| `src/opensg/sg_constitutive.py` | constitutive-law algebra |
| `src/opensg/sg_dehom.py`, `sg_nonlinear.py`, `sg_failure.py` | dehomogenization, the nonlinear classical beam, failure criteria |
| `src/opensg/sg_write.py` | every file OpenSG writes |
| `src/opensg/sg_utilities.py` | materials, layup SGs, profiling helpers |
| `src/fe_jax/` | the finite-element core from femx (fea-in-jax). Changes go to femx first. |
| `tests/` | the pytest suite, its yaml cases and their references |
| `docs/` | the Sphinx documentation |

## Code rules

Every pull request follows these rules. A reviewer will ask for them.

- **File header.** A module docstring of one line saying what the file does, then only its inputs, one per line, as
  `name:  short description (shape)`. No list of functions, no theory, no equations, no history, no notes on where
  code came from.
- **Function docstrings in NumPy style.** One to three summary lines, `Parameters` with type and shape of each input
  (`x_end : ndarray, shape (E, N, d)`), `Returns` with the data structure (for a dict, one line per key with its
  type and shape), `Raises` only when the function raises on purpose. No paragraphs, no theory. Sphinx builds the
  API reference from these docstrings.
- **Shape suffixes.** An array name carries its shape after an underscore: `x_end` is (element, node, direction),
  `dphi_dxi_qnp` is (quadrature point, node, parametric direction), `C_ess` is (element, 6, 6). One symbol per role:
  the same quantity has the same name in the solid and the shell paths.
- **Constraints as Lagrange rows only.** Rigid-body modes and the drilling relation are removed by Lagrange
  multiplier rows built in `sg_constraints.py`. No pinned node, no penalty, no null-space projection.
- **Only code that runs.** Every function, constant and argument is used by a route that runs and is tested. No
  unused functions, no legacy aliases, no options nobody passes, no print or diagnostic helpers. A pull request
  that removes the last caller of a function removes the function as well.
- **Each step in its module.** `sg_homo.py` and `sg_main.py` only call the modules. Solvers are reached through
  `make_solver`. Files are written only through `sg_write.py`, and OpenSG writes no file that nobody reads.
- **Imports.** numpy, scipy, jax, `fe_jax`, pyyaml, pyamg, pypardiso and `opensg.*`. A new dependency goes into
  `pyproject.toml` (marked `# OpenSG` on its line) and both environment files in the same pull request.
- **64-bit.** Every script starts with `import struct; assert struct.calcsize("P") == 8`. The package sets
  `jax_enable_x64` on import. Files OpenSG writes keep at least 11 significant digits.
- **Speed.** A change is never slower than `main` on the same case. Report the median of 3 timed runs after a
  warm-up run, with the thread counts fixed (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`).
- **Words.** The effective matrix is the constitutive law (`const_law` in code). "SG" means the whole structure
  genome and "element" one finite element. Comments are one line, only where a line is not obvious.

## Tests

| tier | folder | what it checks |
|---|---|---|
| unit | `tests/unit/` | each module on small inputs, against saved reference arrays in `tests/unit/data/` and the dehomogenization cases in `tests/dehom/` |
| regression | `tests/solid/`, `tests/shell/` | the constitutive law of every yaml case against its reference (SwiftComp `.sc.k`, a saved `.dat` law or a stored external result) |
| regression | `tests/swiftcomp/` | dehomogenized local strain and stress against SwiftComp (`.sc.sg`) |
| benchmark | `tests/benchmark/swiftcomp_benchmark.py` | law difference, time and memory against SwiftComp, run by hand (not collected by pytest) |

Markers, declared in `pyproject.toml`:

| marker | meaning |
|---|---|
| `slow` | too expensive for the default fast run |
| `swiftcomp` | the case has a SwiftComp reference |
| `ci` | the set the GitHub workflow `.github/workflows/tests.yml` runs on every push and pull request |

```bash
pytest tests/unit -m "not slow"                # fast unit tests
pytest -m ci tests/solid tests/swiftcomp       # the continuous-integration set
pytest -m swiftcomp                            # every SwiftComp comparison
pytest tests                                   # everything, before a release
```

Large runs can be split into one process per test file with the thread counts capped, for example
`OMP_NUM_THREADS=4 pytest tests/unit/test_solvers.py`.

### Adding a test case

1. Put the SG yaml in its own folder under the category it tests, for example
   `tests/solid/yaml/get_plate_props_from_solid/<case>/<case>.yaml`. Keep the mesh small, so the case runs in
   seconds, or mark it slow.
2. Put the reference next to it:
   - a SwiftComp result as `swiftcomp/<case>.sc.k` (with the SwiftComp input deck that made it),
   - or a saved law as `reference/<name>.dat`: one header line per array, `# name  shape  dtype  words`, then the
     values with 17 significant digits, one matrix row per line (read by `read_dat` in `tests/conftest.py`),
   - or a stored result of another code as a plain whitespace matrix in `reference/<name>.txt`.
3. Add an entry to the `manifest.json` of the tree: `case` (the folder name), `category`, `yaml`, `point` (one line
   on what the case covers), `source` (provenance: where the yaml came from, and which code, version and commit
   made the reference), `benchmark` (kind `swiftcomp`, `dat` or `text`, the file, the result key, `tol`) and `slow`.
4. The tolerance applies to the largest entry difference, each entry divided by sqrt(Cii Cjj) of the reference
   (by the largest reference entry when the reference has no positive diagonal). Use 1e-10 for a
   reference made by OpenSG itself and 1e-6 for a SwiftComp result written with 8 digits.
5. A reference is never regenerated to make a failing test pass. A pull request that changes a reference says
   why and gives the old and new numbers.

## Branches and pull requests

1. Open an issue first for anything larger than a typo, so the change can be agreed on.
2. Branch from `main` with a short topic name (`fix/shell-frame`, `add/tet10-dehom`).
3. Keep one topic per pull request. Add or update a test for every change of behavior.
4. Keep run output (`.out`, `.ech`, `_dehom.txt`, `.vtu`, figures) and large meshes out of git.
5. Open the pull request against `main` and fill in its checklist. The GitHub workflow must pass and a maintainer
   (`CODEOWNERS`) reviews it. Nobody pushes to `main` directly.
6. Add a line under "Unreleased" in [CHANGELOG.md](CHANGELOG.md) (Added, Changed, Removed or Fixed).

## Making a release

1. Run the full suite on a quiet machine: `pytest tests`, including the slow and SwiftComp cases. Run the benchmark
   script for the timing table of the release.
2. Set the new version number where the package defines it, and in `CITATION.cff` (`version` and `date-released`).
3. Move the "Unreleased" entries of `CHANGELOG.md` under the new version with its date.
4. Merge the release pull request into `main`, tag the merge commit `vX.Y.Z` and publish a GitHub release with the
   CHANGELOG entries of that version.
