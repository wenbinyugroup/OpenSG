# Developer guide

## Code map, bottom to top

| file | role | main functions |
|---|---|---|
| `src/fe_jax/` | finite-element core (femx, vendored, not edited) | basis, quadrature, periodic map |
| `sg_utilities.py` | yaml reader, materials and frames, the 1-D layup SG, stage timing, profile, batch run | `read_sg`, `material_arrays`, `layup_sg`, `layup_sgs`, `stage`, `profile`, `msg_batch` |
| `sg_mesh.py` | basis and quadrature tables, element batches, SG measure, boundary faces, shell strips and junctions | `fe_tables`, `build_batches`, `sg_measure`, `solid_end_faces`, `shell_batches`, `line_strip`, `line_junctions` |
| `sg_assembly.py` | element residuals and stiffness of solid and wall elements, the operator columns, thermal and conduction blocks | `calculate_RHS_and_Ke_batch_periodic`, `kernel_columns`, `solid_system`, `gamma_l_columns`, `thermal_columns`, `conduction_system`, `shell_system`, `shell_kernel_columns` |
| `sg_constraints.py` | periodicity check, master-slave renumbering, Dirichlet values, Lagrange rows (rigid, drilling, junction links) | `detect_periodicity`, `periodic_remap`, `boundary_values`, `rigid_body_rows`, `shell_constraint_rows`, `rigid_link_rows` |
| `sg_solvers/` | one solver interface: PARDISO, SuperLU, cg_amg, cg_cheb | `make_solver`, `resolve_auto_solver` |
| `sg_constitutive.py` | law algebra from block products (no solve, no assembly) | `classical`, `timoshenko`, `rm_reduction`, `rm_plate_law`, `thermal_entries`, `conductivity_law`, `mass_law`, `scale_back` |
| `sg_homo.py` | the homogenization pipeline only: read, batches, constraints, kernel, solve, law | `msg_homo`, `homo_solid`, `homo_shell` |
| `sg_dehom.py` | dehomogenization: load cases, local strain and stress | `msg_dehom`, `dehom_solid`, `dehom_shell`, `read_load_table` |
| `sg_nonlinear.py` | geometric nonlinearity of the classical beam, Newton in load steps | `msg_nonlinear`, `homo_nonlinear` |
| `sg_failure.py` | failure index and strength ratio from the local stresses | `msg_failure`, `failure_index`, `strength_ratio` |
| `sg_write.py` | the files of a run: `.out`, `.ech`, `_dehom.txt`, `_nonlinear.txt`, VTU | `write_sc_K`, `write_ech`, `write_dehom`, `write_nonlinear`, `write_vtu` |
| `sg_main.py` | the `opensg` command, no physics | `main`, `run` |

Rules of the code (SPEC, Rules and UPDATE 17, 22, 37, 44): only functions a tested route uses, one symbol per role,
variable names that carry their shape after an underscore (`x_end`, `dphi_dxi_qnp`), NumPy docstrings, the
physics in its module and `sg_homo` as orchestration only.

## Test tiers

| tier | folder | marker | run |
|---|---|---|---|
| unit | `tests/unit` | none (`slow` for the long ones) | `python -m pytest tests/unit -m "not slow"` |
| regression of the laws | `tests/solid`, `tests/shell` (yaml trees with `manifest.json`) | `ci` for the CI subset | `python -m pytest tests/solid tests/shell` |
| SwiftComp | `tests/swiftcomp`, and the `swiftcomp/` folders of the yaml trees | `swiftcomp` | `python -m pytest -m swiftcomp` |
| CI | the CI set | `ci` | `python -m pytest -m ci tests/solid tests/swiftcomp` |
| benchmark | `tests/benchmark/swiftcomp_benchmark.py` | none | run by hand, alone on a quiet machine (SPEC UPDATE 32) |

The markers are declared in `pyproject.toml` (`[tool.pytest.ini_options]`, `--strict-markers`). The reference
numbers are plain-text `.dat` files read by one reader in `tests/conftest.py` (SPEC UPDATE 19). Split long runs into
processes, one per folder, with the BLAS threads capped (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`).

## Continuous integration

`.github/workflows/tests.yml` runs on every push and pull request, on a CPU runner with `JAX_PLATFORMS=cpu` and
Python 3.13: the 64-bit import check, the unit tests (`-m "not slow"`), the CI set against SwiftComp and one shell
line case. The whole SwiftComp set is run by hand before a release.

## Documentation

```console
$ pip install -e ".[docs]"
$ sphinx-build -W -b html docs docs/_build/html
```

`-W` turns every warning into an error. autodoc imports `opensg`, so the build runs in the OpenSG environment.

## Release steps

The order before a release (SPEC UPDATE 41, 44, 45):

1. The renaming and docstring pass (shape suffixes, NumPy docstrings), gated bit for bit.
2. The yaml check at read time, the remaining ports.
3. The version in one place, `opensg.__version__`, read by `pyproject.toml`, and a `CHANGELOG.md` entry per version
   (added, changed, removed, fixed).
4. Every tier passes: unit, regression, SwiftComp, and the benchmark rerun on a quiet machine.
5. The branch is pushed to `wenbinyugroup/OpenSG` at a point where every test passes, and reaches `main` through a
   pull request. The documentation is not published to `main` or `gh-pages` (the website there stays as it is).
