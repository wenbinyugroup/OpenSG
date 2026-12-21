# Changelog

## Unreleased

### Fixed

- Install on macOS and Windows: `environment-cpu.yml` now works on Linux, macOS (Apple Silicon and Intel) and Windows.
  pypardiso is installed only on x86-64 (MKL has no Apple Silicon build), and Intel Macs take JAX 0.4.38 with flax
  0.10.4. `numba>=0.60` and `numpy>=2.0` stop pip from falling back to numba 0.56 (no Python 3.11 build) in an
  environment with an old llvmlite. The installation guide gives the steps and notes per system.

### Added

- Tapered (aperiodic) shell surface segments for the beam law: `homo_shell` solves each end as a short periodic strip
  of the segment's elements (`sg_mesh.segment_end_strips`), prescribes its $V_0$ and $V_1$ on the end nodes and hands
  over the end drilling multipliers. A prismatic segment gives the periodic law on both routes (+-45 tube 3e-14). On
  the BAR-URC blade segment the shell law follows the solid segment within the shell-vs-solid difference of its two
  end sections.
- Tutorials: tapered shell segment (shell against solid, both ends then the segment), shell cross section (line
  elements against VABS and OpenSG FEniCSx), tapered solid segment against OpenSG FEniCSx with its two end faces.
- `tests/data/tutorials/<id>/`: the input yaml, load file and reference result of every tutorial.

## 2.4.0 (2026-12-14)

OpenSG 2.4.0 is a rebuild of the homogenization code from first principles on new modules. Every function is used by
a route that runs and is tested. The laws of the test SGs equal those of 2.2.3 and SwiftComp within the gates stated
in the tests (direct solves 1e-10 of max|K|). It is released as 2.4.0 because the tag v2.3.0 already exists on an
earlier commit of the 2.2 code.

### Added

- Public interface in `opensg/__init__.py`: `run`, `msg_homo`, `msg_dehom`, `msg_failure`, `msg_batch`, `read_sg` and
  `__version__`, so `from opensg import msg_homo` works. These are the stable promise across versions. Every other
  function stays importable from its module.
- `opensg.__version__` is the one place of the version. pyproject.toml reads it.
- `sg_main.py`: the `opensg` command and `run(yaml, mode)`. `opensg case.yaml` homogenizes (and runs the nonlinear
  block when the yaml has one). `opensg case.yaml D` dehomogenizes from the saved homogenization. `opensg case.yaml F`
  runs the failure block on solid SGs: the failure index and strength ratio of its load cases (`<base>_failure.txt`),
  and when the block asks, the first-failure loads (`<base>_strength.txt`) and the failure envelope
  (`<base>_envelope.txt`). Every output goes through `sg_write`. `opensg --profile` prints the time
  per stage (materials, assembly, solve, law). Plain `opensg case.yaml` carries no profiling cost.
- `sg_errors.py`: `OpenSGError`, `InputError` and `MeshError` (also `ValueError`), `SolverError` (also
  `RuntimeError`), raised in place of the generic errors, so existing callers keep working.
- `sg_dehom.py`: dehomogenization, `dehom_solid` and `dehom_shell` (shell two-step recovery as in 2.2.3), picked by
  `msg_dehom`. Load cases from a dehom block in the SG yaml or from a load file of numbers only (one row per load
  case, the kind of load, strains or forces, given once in the yaml). Thermal dehomogenization (thermal stress, heat flux).
- `sg_failure.py`: the SwiftComp failure criteria, failure index and strength ratio from the dehomogenized
  stresses. Strength and strain limits per material, a top-level failure block in the yaml. Tsai-Wu with
  SwiftComp's interaction terms.
- `sg_nonlinear.py`: the nonlinear loop (state variables, load steps, Newton iterations) for the classical beam. Its
  first Newton step from zero state gives the `msg_homo` law.
- Saved homogenization: `opensg` writes the result to `<base>.npz` with a hash of the SG and a format number.
  `msg_dehom` reads it when it matches the SG of the yaml, else runs `msg_homo`.
- Mass matrix in the result for beam, plate and solid models, shell line SGs included (density default 0). With
  equal principal inertias the `.out` says so, as SwiftComp does.
- VTU output for ParaView through `sg_write` (Gauss-point fields in material axes, nodal fields).
- `msg_batch`: a run over a folder of SG yamls.
- Mesh check at read time: a zero or negative Jacobian is an error that names the elements. Bad aspect ratio and
  strongly distorted elements are warnings in the `.ech` file with element numbers. The mesh is never changed.
- Shell elements follow the input order: MITC4+ on 4-node and MITC3+ on 3-node surface elements, MITC9 on 8- and
  9-node quads, 6-node triangles. Line elements with 3 nodes (default) or 5 nodes, n-1 drilling rows per element.
- Shell junctions at the OML: each wall end gets its own mid-surface point tied to the shared OML node by six
  rigid-link Lagrange rows, so the shear flow passes between wall mid-surfaces.
- Shell wall reference as a number from the yaml key `reference`: 0 = OML (default), 0.5 = mid-surface, 1 = IML.
- Solver `superlu` (scipy SuperLU) for users without PARDISO.
- Optional dependency group `fast` (pypardiso, pyamg). Without it `direct` falls back to `superlu` and `cg_amg` to
  `cg_cheb`, with one line on screen.
- Iterative solvers print one line when they stop at the iteration limit above the tolerance and return the last
  iterate.
- Unit, regression and benchmark test tiers. SwiftComp results (`.sc.k` laws, local fields) are tests. Plain-text
  `.dat` test references with 17 significant digits.
- ruff lint in CI (`ruff.toml`), a publish workflow (`.github/workflows/publish.yml`, trusted publishing to PyPI on
  a `v*` tag), `constraints-ref.txt` with the reference package versions, `CITATION.cff`, `.zenodo.json`.

### Changed

- `msg_homo(yaml_path)` takes only the yaml. The solver comes from the yaml key `solver` (default `auto`: direct
  for shells and beams, iterative above about 1.2 million dofs or when the yaml names one).
- Constraints are Lagrange rows only, solved as one KKT system (no penalty, no null space, no pinned node). Beams:
  rigid-body rows (3 translations and the twist). Plates and solids: 3 translation rows. Shells: one drilling row
  per node from the drilling kinematics of 2.2.3.
- Periodicity per direction pair. A periodic pair is renumbered master-slave. A pair that is not periodic has its
  two faces cut from the mesh and solved as boundary SGs by the same `homo_solid`, whose laws enter as Dirichlet
  values. Nodes within the periodic tolerance are moved onto their partner in place, and the `.ech` lists them.
- One jitted kernel per element shape for every SG, the boundary SGs of a tapered segment included.
- PARDISO (symmetric indefinite, scaling and weighted matching always on for shell systems) is the direct solver
  and the default for shells and beams. The iterative default is `cg_amg` (AMG with the rigid modes as near null
  space and a Chebyshev smoother). Every CG-type solver stops at relative residual 1e-10.
- The solve runs in units of the SG size, so thin plies in SI units lose no digits.
- The `.out` holds everything SwiftComp's `.sc.k` holds, in the same layout, with the date, the solver and the run
  time. No version number in it.
- The screen shows a short banner and, per step, one line and its time. No matrices on the screen, they are in
  the `.out`. Notes on the mesh go to the `.ech` and to Python warnings.
- Thermal resultants keep OpenSG's sign (SwiftComp prints the opposite sign).
- Shell surface mass: the wall offset follows the surface normal at each quadrature point (BAR-URC segment 12 mass
  moments change by up to 1.3e-3).
- Void SGs: the SG measure comes from the SG bounds for every model, not from the element volume sum.
- Names: one symbol per role across solid and shell, shape suffixes on variables, NumPy docstrings.
- Dependencies: the femx list, with `fenics-basix` 0.12 (pip wheels for Python 3.11 to 3.13 on Linux, macOS and
  Windows), plus `pyyaml`. Python 3.11 or newer. `pypardiso` and `pyamg` moved to
  the `fast` extra.

### Removed

- `jetsci`, `petsc4py` and the solvers `cg_gamg` and `cg_stream`.
- The penalty and null-space constraint routes, `average_rows` and every mean-zero row, the pinned node.
- The forced raise of linear shells to quadratic elements, plain MITC4, the MITC4 prb variant, MITC6a and
  `mitc4_g23`.
- Loads in homogenization, the `scale` key, `aperiodic_axes`, the separate tapered and boundary solvers.
- Intermediate files (`<base>_boundaries.npz`, `<base>_sg.npz`): data passes in memory.
- The Kirchhoff-Love shell element and the pyNuMAD route (they stay in the FEniCSx version of OpenSG).
- `tests/validation_data` and the `.npz` test references (kept in a backup folder).

### Fixed

- Dependent drilling rows on regular quad meshes: one drilling row per node in place of one per element.
- BAR-URC segment 12 reference replaced by the corrected FEniCSx result (`segment_timo_12_fixed.txt`).

## Fixes on the 2.2.3 line (branch akshat/opensg, after 2.2.3, not part of 2.4.0)

### Fixed

- Periodic 3-D solid beam SG (`msg: solid`, `n_model: 1`, a 3-D mesh, no `aperiodic: 1`). 2.1.1 gave no law: NaN
  in all 36 terms at `refined: 1` and a singular 4x4 at `refined: 0`, because the beam macro map treated the 3-D
  SG as a 1-D one (y2 = 0, y3 = the mesh `x` column: the kappa3 row and column were zero), the periodic map tied
  the mesh `x` faces, and the mass matrix integrated a hex8 as the quad of its first four nodes. The route now
  uses the solid segment route's axes (mesh `z` = the beam axis x1, mesh `x` = x2, mesh `y` = x3, with the law
  about the mesh `z` axis per unit length of the period, omega = the `z` span). The second-order Timoshenko
  blocks are divided by omega like the classical part, and the mass matrix is the volume integral of the period
  per unit length. A mesh whose end faces `z_min`, `z_max` do not pair node for node (absolute 1e-6, as in a
  taper or a twist) is refused before the solve with a pointer to `aperiodic: 1`. The elements are hex8, tet4 or
  tet10, one type per mesh (a mixed mesh is refused with a pointer to `aperiodic: 1`, whose segment route takes
  it). `opensg <yaml> D` and the API recovery refuse a 3-D beam SG. A prismatic bar gives its 2-D section's law
  and mass matrix: the evaluation's aluminium bar (0.10 m x 0.04 m, 4 x 2 x 3 hex8) equals its 2-D section and
  SwiftComp 2.1 on the same periodic 3-D deck to 1e-16 of max|K| (Timoshenko 6x6, Euler-Bernoulli 4x4 and mass
  matrix: every printed digit). See `docs/user_guide/solid_segment.md`.
- `opensg sc_to_yaml` on a SwiftComp 3-D beam deck (`--n_model 1`, nSG 3). The nodes are written on the 3-D beam SG
  axes (`y1 y2 y3` -> mesh `z x y`), with the global frame row in the beam spelling on every element, `refined:`
  from the deck's submodel line unless `--refine` states it, and no `aperiodic:` key. The trailing value (the
  period along `y1`) is dropped, with a note only when it differs from the mesh `z` span. A deck whose header is not
  a beam header, a Vlasov or trapeze submodel, initial curvatures, an oblique section, a nonzero control flag or a
  commented header is refused before anything is written. The `.msh` writer takes hex8, so every hex8 deck (and
  `inp_to_yaml`'s hex8 route) now gets its `.msh`. 2.1.1 stopped with `8 nodes unsupported for 3D` after writing
  the yaml. 2-D beam decks and every plate or solid deck give the same yaml as before.
- `opensg sc_to_yaml` no longer keeps an existing yaml of a SwiftComp 3-D beam deck when its mesh is not the deck's
  mesh on the 3-D beam axes, such as the yaml 2.1.1's failed conversion left behind (y1 on mesh `x`): it refuses
  and asks to delete the yaml and the `.msh`. That yaml would otherwise run along the wrong axis, and it still
  does when run directly (`opensg <base>.yaml`): delete the yaml of every 3-D beam deck 2.1.1 converted.
  `--n_model 1` over a plate or solid deck's kept yaml is refused and leaves that yaml untouched.
- msg-shell 3-D segment (`n_model: 1` on a surface mesh). Without `aperiodic: 1` (key absent, empty, 0 or any
  other integer) 2.1.1 ran the boundary-solution segment route under a periodic request, with exit 0 and no
  warning. OpenSG has no periodic shell beam route, so the command now refuses such a yaml before any solve and
  before any file is written, says which of the three header states it found (no key, a key with no value, a
  value other than 1) and names the remedy. A non-integer `aperiodic:` value is refused with a message. With
  `aperiodic: 1` the law is unchanged.
- Shell segment end rings (`boundary_<stem>_L.yaml`, `_R.yaml`). The frame rows are written in ring axes, with the
  same permutation as the nodes. 2.1.1 copied them in segment axes, with exit 0. Run through the ring command at
  the OML against the segment's own end rings, the written rings of example 5's isotropic cylinder (a segment along
  mesh `x`) gave GA -4.7 %, GJ +5.6 %, EI +11.1 % and a spurious K23 of -6.76e8 N and K56 of 1.40e9 N m^2 (after
  the fix: 6e-7 of max|K|), and the [45/-45] tube of `tests/unit/fixtures/f4_seg_tube_pm45.yaml` gave GA -6.3 %,
  GJ +4.0 %, EI +11.1 % and a spurious K23 of -2.54e8 N and K56 of 2.45e8 N m^2 (after: 3.4e-5 of max|K|, the
  ring command's refit of the wall transverse-shear stiffness). At `--center` the isotropic cylinder's rings were
  already right, and a segment along mesh `z` was not affected. The boundary rings of example 5's tube segments
  are regenerated (frame rows only), and the BAR-URC rings come out byte-identical.

### Changed

- Help texts (`opensg --help`, `opensg_solid --help`, `opensg_shell --help`, `opensg sc_to_yaml --help`) and the
  user guide and manual pages on the header keys, the routes, the SG measure and the converters say the above.

### Known issues

- No recovery for a 3-D solid beam SG, periodic or segment: it is refused. Recover on the 2-D section SG.
- The shell segment route with the beam axis along mesh `y` gives a wrong law in memory (an isotropic tube with
  t/R 0.1: GA, GJ and EI about 22 % high at the OML and 0.03 to 0.17 % off at `--center`, and K14 67 % low on a
  [45/-45] tube) with exit 0. Beam axes along mesh `x` and `z` are right. Not fixed yet.
- `opensg_shell.helper.msh_to_yaml` with `n_model: 1` writes no `aperiodic:` key (the command refuses its output)
  and node rows the segment route cannot read, so it does not produce a runnable shell segment yet.

## 2.2.3 (2026-12-08)

### Added

- The solid model (`n_model: 3`) solves the conduction problem alone when no material gives elastic constants (none
  of `E`, `G`, `nu`, `engineering`, `C` or an `elastic:` block) and every material gives `conductivity`: the
  periodic node map, the pinned node (or the boundary nodes of the aperiodic mode), the element batches and the SG
  measure of the elastic solve, without the elastic solve. The `.out` holds the banner, the block "The Effective
  Thermal Conductivity" and the time line, and no elastic matrix or engineering constant. `plate_homo_2d` returns
  `k_eff`, `conduction_time` and `conduction_only` and no elastic entry, and `read_k_blocks` reads that `.out`
  (the tensor under `conductivity`, no matrix). `density` is optional. The `mat_id` spelling and the mesh spelling
  (material list or materials by id) carry the rule. The layup spelling (`sg: plate_1d`) and a SwiftComp `.sc`
  input carry no `conductivity`, as in 2.2.2. New in `opensg_solid/sg_thermal.py`: `ELASTIC_KEYS`,
  `has_elastic_constants`, `conduction_only`, and in `opensg_solid/sg_homo.py`: `write_conductivity_out`.
- Refused before any solve, one line each: materials with and without elastic constants in one yaml (the line names
  the first material without them), no elastic constants with `cte`, no elastic constants with `n_model` 1 or 2,
  and the dehomogenization of such a yaml by the `opensg` command. A yaml whose materials all give elastic
  constants writes the same `.out` as 2.2.2, with or without `conductivity`.
- `tests/unit/test_conduction_only.py`: the conductivity without elastic constants equals the run with them to
  1e-12 on a 1-D, a 2-D and two 3-D SGs of the SwiftComp conduction benchmark (element frames, and a ply angle of
  30 deg), in the three spellings, and in the aperiodic mode; the `.out` blocks, `read_k_blocks`, the refusals and
  the command. Its yamls are in `tests/unit/fixtures/conduction_only` (the benchmark yamls and their twins without
  the elastic keys).
- `tests/msg_k_reference/test_swiftcomp_conduction.py`: the effective conductivity of 16 SGs against SwiftComp 2.1,
  one to one. Each folder of `tests/msg_k_reference/SwiftComp_conduction/` holds the yaml without elastic
  constants, the SwiftComp deck byte for byte and SwiftComp's `.sc.k`, and every entry of the conductivity and of
  its inverse agrees within 1e-6 (largest 4.1e-8, the 8 printed digits). The SGs are 1-D, 2-D and 3-D, with line,
  quadrilateral and hexahedron elements and linear and quadratic triangles and tetrahedra, element frames, a layer
  table, a fully anisotropic material and the gmsh yarn SG of the CompositesAI woven tutorial. A pairing test reads
  each deck back against its yaml, and a `.sc.k` of 0 bytes fails. The other 13 decks of the benchmark (the
  tutorial's TexGen weaves of 32,000 elements, finer yarn meshes, SGs with a hole) agree the same way and are not in
  the repository. New in `tests/msg_k_reference/swiftcomp_k_parse.py`: `conduction_k`, `compare_conduction`.

### Fixed

- Mesh spelling: a material with neither elastic constants nor `conductivity` gets the one-line refusal of the
  `mat_id` spelling ("gives no conductivity while another material does", "there is nothing to compute"), not a
  KeyError traceback or a request for E/G/nu.
- `opensg yaml_to_sc` on a yaml without elastic constants: one line, "no material gives elastic constants: the
  SwiftComp deck writer writes elastic decks only", exit 1, no deck (it printed "FAILED: 'type'"). The VABS `.sg`
  writer refuses the same way.
- `opensg <yaml> D` on a yaml without elastic constants is refused before any solve and before any file is written
  (it wrote the `.out` and the mesh picture first).
- The command header of a conduction-only run gives the conduction unknowns ("dofs : <nodes> (conduction: one per
  node)") and "conduction only" (it printed 3 dofs per node and "classical").
- An elastic key written as a yaml null (`E: null`, `E: ~`, `E:`, `engineering: null`) is refused with one line
  naming the material and the key, in every spelling and on both paths (a traceback or "could not convert string to
  float: 'n'" before). New: `sg_thermal.refuse_null_elastic_keys`.
- `tests/msg_k_reference/test_swiftcomp_conduction.py`: a `<case>.sc.k` of 0 bytes fails with "<case>.sc.k is
  empty: SwiftComp failed on this deck, see <case>.sc.ech" (it was skipped). Only a missing `.sc.k` skips.
- `tests/unit/test_conduction_only_inputs.py` (29 tests): each item above with its input, its message and its exit
  code, through the `opensg` command.

## 2.2.2 (2026-12-07)

### Added

- Effective thermal conductivity of the solid model (`n_model: 3`), after Liu, Peng and Yu, Int. J. Heat Mass
  Transfer 179 (2021) 121673. A material block may give `conductivity` (in the material axes, the units of the
  input): one number, `[k1, k2, k3]`, or the six tensor components `[k11, k22, k33, k23, k13, k12]` (not
  doubled, unlike the shears of `cte`). When any material gives it, the run solves the steady conduction problem
  of the SG after the elastic solve: one unknown per node, the three unit temperature gradients as right-hand
  sides, on its own matrix with the elastic solve's periodic node map, pinned node (or the boundary nodes of the
  aperiodic mode), SG measure and element batches. The `.out` gains the block "The Effective Thermal
  Conductivity" (3x3, SG axes) after the CTE block. The ply `angle` and the element frames rotate the
  conductivity as a second-order tensor. `read_k_blocks` returns it under `conductivity`, and `plate_homo_2d`
  under `k_eff`. New module `opensg_solid/sg_thermal.py`.
- Refused, with one line naming the material: a material without `conductivity` while another gives it (no safe
  default), a count other than 1, 3 or 6, a non-finite value, a quoted number. A plate or beam run prints one NOTE
  line ("conductivity is computed for the solid model only") and ignores the key. A yaml that gives no
  `conductivity` runs as before and writes the same `.out`.
- Checked against closed forms in `tests/unit/test_conductivity.py`: one material under a ply angle and an element
  frame (K̄ = the rotated K), a 1-D laminate SG (the series rule through the thickness and the exact in-plane
  terms), a 2-D SG with the phases in parallel along y1. A SwiftComp 2.1 conduction benchmark (2-D and 3-D SGs,
  among them the yarn of Liu, Peng and Yu) is being prepared. `docs/theory/thermal.md` gains the conductivity
  sections, `docs/user_guide/materials_and_layups.md` the key `conductivity`, and example 12
  (`examples/OpenSG-solid/12_get_solid_conductivity_from_SG/`) runs that yarn.

## 2.2.1 (2026-12-03)

### Fixed

- The laminate spelling of the 1-D plate SG (`sg: plate_1d` with per-ply `sections`, the yaml `plate_sg_yaml`
  writes) carries `cte`. 2.2.0 read the materials of that spelling without it, so such a yaml ran with exit 0 and
  gave no thermal block. A `materials` entry may now give `cte` as in the other spellings (1, 3 or 6 values in its
  own axes, with the same refusals), each ply turns it by its angle as a strain, and `plate_sg_yaml` writes it when
  the material database gives it. `tests/unit/test_cte_laminates_clt.py` holds four laminates in that spelling to
  the canonical spelling (1e-8 per entry) and to lamination theory, and checks that one without `cte` gives no
  thermal result.

## 2.2.0 (2026-12-03)

### Added

- Effective coefficients of thermal expansion of the solid model (`n_model: 3`). A material block may give `cte`
  (per degree, in the material axes): one number, `[a11, a22, a33]`, or the six values
  `[a11, a22, a33, 2a23, 2a13, 2a12]`. When any material of the yaml gives it, the run solves one more load
  case, a unit temperature change, on the same matrix as the six unit strains. The `.out` gains the block "The
  Effective Coefficients of Thermal Expansion" (`alpha11 alpha22 alpha33 2alpha23 2alpha13 2alpha12`) after the
  engineering constants. A material without `cte` counts as 0, and all zeros print six zeros without a solve.
  The ply `angle` and the element frames rotate the expansion as a strain. `read_k_blocks` returns the six
  values under `cte`.
- The plate and beam models take `cte` the same way: the unit temperature change is one more load column on
  their own matrix (the beam: a fifth right-hand side on its KKT system), only the integral of the free thermal
  stress over the macro strain map changes. The `.out` of a plate or beam law gains two blocks after the
  compliance (and the mass): "The Effective Thermal Stress Resultants per Unit Temperature Change" (plate
  `N11T N22T N12T M11T M22T M12T`, Reissner-Mindlin also `Q1T Q2T` = 0, Euler-Bernoulli beam `F1T M1T M2T M3T`,
  Timoshenko beam `F1T F2T F3T M1T M2T M3T` with `F2T = F3T = 0`) and "The Effective Thermal Strains per Unit
  Temperature Change" (the law's compliance times those resultants). `read_k_blocks` returns them under
  `thermal_resultants` and `thermal_strains`. The resultants are those of the free thermal stress C alpha
  (positive where the material expands, the sign of classical lamination theory). SwiftComp 2.1 prints them with
  the opposite sign. The solid segment route (aperiodic beam segment) prints one NOTE
  line and ignores `cte`.
- A yaml that gives no `cte` runs as before and writes the same `.out`. The `gamg` solver refuses a non-zero
  `cte`.
- Checked against SwiftComp 2.1. A plain-weave SG with yarn frames (44,544 tet4 elements) and two small solid SGs
  (2-D and 3-D, two phases) agree in the 6x6 stiffness and the six coefficients in every printed digit. A
  two-layer plate (Kirchhoff-Love) and a two-material beam section (Euler-Bernoulli and Timoshenko) agree in the
  plate A and B blocks, the beam 4x4 and 6x6, the beam mass matrix and every thermal resultant, the resultants
  with the opposite sign. On 2-node line elements SwiftComp's plate D block is 15/16 of the lamination value (one
  Gauss point per element) and OpenSG's is 0.64 % above it (the linear element), so a 1-D plate SG needs
  higher-order elements for an exact D. `tests/unit/test_cte.py` holds 46 tests (plate and
  beam: the free expansion of one material, classical lamination theory for a laminate, a beam section of two
  materials with zero Poisson ratios).
- Two test files gate the thermal results on every change. `tests/msg_k_reference/test_swiftcomp_thermal.py` runs
  the 15 cases SwiftComp 2.1 ran (five solid SGs, five plates, five beam sections, fixtures in
  `tests/msg_k_reference/SwiftComp_thermal/`) and compares every block both programs print, entry by entry, at
  1e-6. The largest difference is 2.0e-8. A new folder with a yaml, a deck and SwiftComp's result becomes a new
  test. `tests/unit/test_cte_laminates_clt.py` checks the plate law and the thermal resultants of six laminates
  against classical lamination theory: exact on 5-node elements, and on 2-node elements D11 is 1.0063961527 times
  the lamination value.
- Three examples: `examples/OpenSG-solid/9_get_solid_cte_from_SG` (the six CTEs of a unidirectional
  glass/epoxy SG, checked by the exact two-phase relation), `10_get_plate_thermal_from_1DSG` (the thermal
  resultants and free strains of an unsymmetric [0/90] laminate, checked by lamination theory) and
  `11_get_beam_thermal_from_SG` (an Invar/brass bimetal strip, checked by its closed form). Each folder holds
  the yaml and a README with the expected numbers.
- The theory page `docs/theory/thermal.md`: the thermoelastic SG problem, the macro law of every model, the
  sign convention, the SwiftComp checks and what is not computed.

## 2.1.1 (2026-11-04)

### Solid segment route

- A 3-D solid beam segment with aperiodic ends gives its beam properties. A solid yaml with `n_model: 1` and
  `aperiodic: 1` on a 3-D mesh (mesh `z` = the beam axis) runs the new `opensg_solid/sg_segment.py`. It writes the
  Timoshenko 6x6 (or the 4x4 for `refined: 0`) and the mass matrix per unit length to `<base>.out`, and each end
  section's 6x6 to `<base>_ends.out`. The law is referred to the line `x = y = 0` of the mesh. Elements: hex8, tet4,
  mixed hex8 and tet4, and tet10. The solves use SuperLU.
- The algorithm is FEniCS OpenSG v1.2's tapered solid segment, through its JAX port in OpenSG-TW-claude
  (`opensg_jax/fe_jax/solid_taper.py`). The end warping is pinned by its area means, as in FEniCS v1.2 and the 2-D
  beam route (the port pins it to the nodal rigid modes). Tapered tubes match FEniCS v1.2 to 6e-14 at the same
  quadrature, and a prismatic segment matches OpenSG's 2-D beam route.
- A 2-D beam SG with `aperiodic: 1` is refused with a message that names the route. `opensg <segment.yaml> D` and the
  iterative solvers are refused too. See `docs/user_guide/solid_segment.md`.

### Added

- Every D route's `.vtk` holds the three fields: the 6 stresses, the 6 strains and the 3
  displacements. The old arrays keep their names and their values, byte for byte.
- Solid routes (beam, plate and 3-D solid SGs; `opensg <yaml> D` and `export_gauss`): the
  `.vtk` adds `U1 U2 U3` (`SCALARS`) and `VECTORS U` after `Eps_*`, `Sig_*` and `mat_id`. They
  are the per-element mean of the Gauss values, like the other arrays. `U1 U2 U3` are in the SG
  axes on both frames. `VECTORS U` is the displacement in the `.vtk` point axes, where the SG
  coordinates come first: `(U2, U3, U1)` on a 2-D SG, `(U3, U1, U2)` on a 1-D SG. The
  point-cloud fallback writes them per Gauss point.
- msg-shell ring (`opensg <yaml> D`): the `.vtk` adds the strains `E11 E22 E33 2E23 2E13 2E12`,
  as the `.txt` names them, `U1 U2 U3` (the `.txt` columns `u1 u2 u3`) and `VECTORS U`, one
  value per cell like the stresses `S11` to `S12`. The strains follow the frame of the run, like
  the stresses. `U1 U2 U3` and `VECTORS U` are in the section axes, the axes of the points.
- `<base>_dehom_elemental.EM` (`_elemental_global.EM` with `--global`): the per-element mean
  strain, next to `_elemental.SM`.
- `export_gauss(..., u_rigid=False)`: pass `u_rigid=True` when `U_eqd` already holds the macro
  rigid motion. The command line passes it when a `.ff` is given.

### Fixed

- The `.ff` rigid motion `u + (C - I) y` that `opensg <yaml> D` adds to the solid displacement.
  `y` now holds the SG coordinates in the last `n_sg` slots, as in the `x y z` columns of the
  `.U` file: `(0, y2, y3)` on a beam section, `(0, 0, z)` on a 1-D plate SG. 2.1.0 put them in
  the first slots, so a `theta` or `C` in the `.ff` gave a wrong rigid part on 1-D and 2-D SGs.
  3-D SGs, and a `.ff` without `theta` or `C`, are unchanged.
- The `.U` title said `FLUCTUATION-ONLY` also when the command line had added the `.ff` rigid
  motion. It now reads `TOTAL displacement` then. The `.vtk` and `_elemental.U` titles say
  which one the file holds.

- Solid beam dehomogenization (`n_model: 1`, `refined: 1`) under a shear force. The recovery
  is now the generalized-Timoshenko chain of the msg-shell route
  (`sg_dehom.compute_fluctuations_gpu`). The beam force seeds it directly, and the fixed
  operator `R1` gives `F' = R1 F`. The field is the zeroth-order (`V0`) part plus the
  first-order (`V1`) correction, so `F2` and `F3` recover (`int s12 = F2`, `int s13 = F3`)
  and the field is linear in the load. 2.1.0 seeded the chain with `C^-2 F` through a
  load-dependent operator, and recovered `1/GA^2` of the applied shear.
- Per-element frames on the beam D route are applied once (`sigma = C_ess Gamma`, SG axes).
  `--material` now rotates into each element's frame first, then by the ply angle. 2.1.0
  ignored the frames there.
- `--material` undoes the ply angle the stiffness was actually built with: the `angles=`
  argument of `plate_homo_2d` when given (2.1.0 read the material blocks only). A type-2
  block with no `angle` keeps its stored 6x6, and the command line names it in a note.

### Changed

- The `.EM` files label their shear columns `2E12 2E13 2E23`. The values are engineering
  shears, as before; 2.1.0 labelled the same numbers `E12 E13 E23`.
- The per-element frame block is `orientation:` (PreVABS' word), the one name OpenSG writes.
  The shipped example yamls use it, and their laws are unchanged. `elementOrientations:` is
  still read, with a one-line note printed once per file in a run. A file or SG dict that
  carries both names is refused. OpenSG 2.1.0 and earlier ignore an `orientation:` block.
- `opensg <yaml> D` writes `<base>_dehom.SM/.EM` for `--material` (the default) and
  `<base>_dehom_global.SM/.EM` for `--global`. `export_gauss` without a frame writes the
  SG-axes names `<prefix>_global.SM/.EM`, where 2.1.0 wrote `<prefix>.SM/.EM`. A free-text
  `frame=` note is read by its first word, or by its words when they name one frame. A note
  that names neither frame, or both, is refused (pass `frame_kind=`). A file of the other
  frame's name next to the prefix is reported. The summary line lists the files written.
- The beam D route takes exactly one driver, `epsilon_bar` (the strain) or the new
  `beam_force=` (the force, the `1:` identifier of a `.ff`). The log prints the resultants the
  field integrates to (`sg_dehom.beam_expected_resultants`): the applied `[F2 F3]`, and
  `[F1 M1 M2 M3]` plus `Delta F_cl`, the classical excess of this recovery. VABS 4.1 has the
  same excess, and it depends on the section origin (see the recovery note of
  `docs/examples/solid_beam_2d.md`).
- A `refined: 0` beam runs the classical recovery (`V0`, the 4x4 law) and refuses `F2`, `F3`
  or a shear strain.
- The D route refuses frames that are not proper rotations: `det M <= 0`, or
  `max|M M^T - I|` above 1.7321e-6, the bound of rows written with 6 decimals. The
  homogenization law does not change.
- A refused input ends the command with its one-line reason (exit 1), not a traceback.
- API: `compute_fluctuations_gpu(Deff_srt, st, V0, V1, F0)` takes the force that seeds the
  chain (2.1.0: `(Deff_srt, st, V0, V1)`) and refuses an `st`, `F0` pair that is not one
  state. `recover_gauss_point_fields` lost its `elem_rotation` argument, and
  `get_Rsig_matrix` is gone. `sg_mesh.load_sg_input(dict)` returns a renamed copy and leaves
  the caller's dict as it was.

### Also in 2.1.1 (since 2.1.0)

- `msh_to_yaml` reads gmsh meshes as gmsh writes them, order-2 `tet10` included.
- The repository holds the OpenSG packages only. The tests moved out of `src`, and the
  documentation and packaging were rewritten.
- The documentation is rebuilt in the PreVABS structure (getting started, user guide,
  examples, theory, reference) on the pydata Sphinx theme.
- The OpenSG 2.x documentation is published at `/OpenSG_v2_0` by a Pages workflow.
- A CPU-only conda environment, vendored PETSc options, and a CI workflow that runs
  `opensg --help` and a smoke run of the 2-D SG plate example.
- CI runs the optional PETSc GAMG test apart from the suite, without failing the job.
- `CITATION.cff`, `CODEOWNERS` and `CONTRIBUTING.md`. The README names the authors.
- Test-side fixes: the 23 earlier failures of `tests/msg_k_reference` and four stale unit
  tests. The engine was not changed by them.
- The IEA 51-station sweep example reads its station folder from `OPENSG_IEA51_DIR`
  (default `data/iea_all_stations/shell51/1d_yaml`) instead of a hard-coded path.
