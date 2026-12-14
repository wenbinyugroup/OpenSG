# Output reference

Every file is written by `src/opensg/sg_write.py`, called from `sg_main.run`, next to the yaml with its base name.
The examples are from the run of {doc}`../getting_started`.

## `<base>.out`, the constitutive law

Written by `sg_write.write_sc_K` (`sg_write.write_conductivity_out` for a run with the conductivity alone). Numbers
are written as `%.7E` with a three-digit exponent, 19 characters per number (`sg_write.knum`). The sections, in
this order:

| section | when | content |
|---|---|---|
| banner | always | `OpenSG msg-<solid or shell> <beam, plate or 3D solid> model`, then a `Date:` and a `Solver:` line when the caller gives them |
| The Effective `<name>` Stiffness Matrix | always | the law, H x H, `<name>` from the model (table below) |
| The Effective `<name>` Compliance Matrix | always | its inverse |
| The Engineering Constants (Approximated as Orthotropic) | `n_model: 3` | E1 E2 E3 G12 G13 G23 nu12 nu13 nu23 from the compliance (`sg_utilities.elastic_constants`) |
| The Effective Coefficients of Thermal Expansion | `n_model: 3` with `cte` | alpha11 alpha22 alpha33 2alpha23 2alpha13 2alpha12 |
| The Effective Thermal Conductivity | `n_model: 3` with `conductivity` | the 3 x 3 tensor |
| The Effective Thermal Stress Resultants / Thermal Strains per Unit Temperature Change | `n_model` 1, 2 with `cte` | resultants and strains per unit temperature, labels of `sg_constitutive.THERMAL_LABELS` |
| Effective Mass Matrix | always (zero without `density`) | beam and plate: the 6 x 6 mass matrix, solid: `Effective Density` |
| Mass Center Location and inertias | beam | mass center (x2, x3), mass per unit span, i11, i22, i33, the angle of the principal inertia axes, the mass-weighted radius of gyration |
| Mass per unit area | plate | mass center, mass per unit area, i11 = i22 |
| Time taken | always | the run time in seconds |

Strain order of each law (`sg_main._LAWS`):

| model | `<name>` | order |
|---|---|---|
| `n_model: 1`, `refined: 0` | Euler-Bernoulli Beam | $\varepsilon_{11}\ \kappa_{1}\ \kappa_{2}\ \kappa_{3}$ |
| `n_model: 1`, `refined: 1` | Timoshenko Beam | $\varepsilon_{11}\ \gamma_{12}\ \gamma_{13}\ \kappa_{1}\ \kappa_{2}\ \kappa_{3}$ |
| `n_model: 2`, `refined: 0` | Classical Plate | $N_{11}\ N_{22}\ N_{12}\ M_{11}\ M_{22}\ M_{12}$ |
| `n_model: 2`, `refined: 1` | Reissner-Mindlin | $N_{11}\ N_{22}\ N_{12}\ M_{11}\ M_{22}\ M_{12}\ Q_{1}\ Q_{2}$ |
| `n_model: 3` | Cauchy Continuum | $\varepsilon_{11}\ \varepsilon_{22}\ \varepsilon_{33}\ 2\varepsilon_{23}\ 2\varepsilon_{13}\ 2\varepsilon_{12}$ |

Shear strains are engineering strains ($\gamma_{12} = 2\varepsilon_{12}$). The beam law is per unit length, the plate law per unit
area. The units are those of the yaml.

The example (Euler-Bernoulli law of the 8-element prism, 70 GPa, cross-section 0.004 m^2):

```text
 OpenSG msg-solid beam model

 The Effective Euler-Bernoulli Beam Stiffness Matrix
 --------------------------------------------
     2.8000000E+008     0.0000000E+000    -1.1175871E-011    -7.3015690E-010
     0.0000000E+000     4.6187909E+004     0.0000000E+000     0.0000000E+000
    -1.9371510E-010     0.0000000E+000     3.8968818E+004     1.6391277E-011
    -7.7486038E-010     0.0000000E+000     1.3224781E-011     2.3540863E+005
 ...
 Mass per unit span     1.0800000E+001
 ...
 Time taken: 1.21 sec
```

The off-diagonal entries of order 1e-10 against 2.8e8 on the diagonal are round-off, a relative size of 3e-18.

## `<base>.ech`, the periodicity echo

Written by `sg_write.write_ech` from the report of `sg_constraints.detect_periodicity`. One line per macro
direction pair the SG is checked along:

| column | meaning |
|---|---|
| direction | the macro direction (x1, x2, x3) |
| decision | `periodic` (master-slave renumbering) or `aperiodic` (boundary SG route) |
| lo nodes, hi nodes | nodes on the two faces |
| tolerance | 1e-6 x the SG extent along the direction (`PERIODIC_RTOL`) |
| max gap | largest distance of a face node from the image of its partner |
| max move/h | largest node move over the shortest element edge at that node |
| adjusted | nodes moved onto the image of their partner and tied (at most 2 % of the face nodes, each within h) |
| unmatched | nodes that could not be tied |

Then one table per direction of the adjusted nodes (node, old and new coordinates, partner, gap, move/h) and of
the unmatched nodes, with 1-based node numbers and the coordinates in the axes of the yaml mesh. A 2-D beam
cross-section has no macro direction in its plane, so its table is empty (the example).

## `<base>_dehom.txt`, the local fields

Written by `sg_write.write_dehom`. Numbers with 17 significant digits (`sg_write.NUM = "%24.16E"`), so every double
reads back bit for bit. Two comment lines, then per load case:

- `# load case <n>, macro strains|forces ...`, the `d1`, `d2` lines when given, and `# macro strain ...` (the
  macro strain the case resolves to, `sg_dehom.macro_states`).
- `msg: solid`: one table, one line per integration point: `point element weight x1 .. xd e11 e22 e33 2e23 2e13
  2e12 s11 s22 s33 s23 s13 s12`, strain and stress in the SG axes.
- `msg: shell`: two tables. The wall table, one line per contour point: `point element weight x2 x3`, the reference
  surface strains `e11 e22 2e12 k11 k22 2k12 2g13 2g23` and resultants `N11 N22 N12 M11 M22 M12 Q13 Q23`. The
  through-thickness table: `point wall_pt ply weight depth x2 x3`, strain and stress in the wall axes a1 a2 n.

## `<base>_nonlinear.txt`

Written by `sg_write.write_nonlinear`: the macro strain $[\varepsilon_{11}\ \kappa_{1}\ \kappa_{2}\ \kappa_{3}]$, the stress resultants $F = [F_1\ M_1\ M_2\ M_3]$,
the tangent law $C_T$ at the last converged state, the linear F and law for comparison, one line per load step, and
the Newton history (step, iteration, relative residual). Numbers in `%24.16E`.

## VTU files for ParaView

`sg_write.write_vtu(path, sg, fields, cases)` writes, per load case, `<base>_<case>.vtu` (the SG mesh, the material
or section id and the material axes of each element, nodal averages of strain and stress or of the wall strain and
resultant, the displacement when the result carries it) and `<base>_<case>_gauss.vtu` (one vertex per
integration point with strain and stress in the SG axes and in the material axes). VTK XML UnstructuredGrid,
base64 binary. `opensg case.yaml D` writes them when the `dehom` block has `vtu: true`.

## `<base>_failure.txt`, failure index and strength ratio

Written by `sg_write.write_failure` (`opensg case.yaml F`). Three comment lines (the criterion of each material),
then per load case of the failure block:

- `# load case <n>, macro strains|forces ...`;
- a table `element FI SR`, one line per element, from the strain and stress averaged over the element (as SwiftComp
  reports them). SR is the factor on the load that brings FI to 1;
- `# failure mode per element: ...` for the Hashin criterion;
- `# critical element <k>, FI ..., SR ...`, the element with the smallest SR;
- `# integration points: largest FI ..., smallest SR ...`, the same criterion at the integration points.

## `<base>_strength.txt`, first-failure loads

Written by `sg_write.write_strength` when the failure block has `strengths: force` or `strengths: strain`. One line
per macro direction: `direction positive negative`, the load along that direction alone at which the first element
fails. A direction under which the element means carry almost no stress (for example bending across a section with
one element across its width) gets a note under the table.

## `<base>_envelope.txt`, failure envelope

Written by `sg_write.write_envelope` when the failure block has `envelope: {kind: force, directions: [i, j]}`. One
line per point, `point load<i> load<j>`: the two macro loads at first failure, the other loads zero.

## `<base>.npz`, the saved homogenization

`opensg case.yaml` saves the homogenization result (the constitutive law, V0, V1 and the rest of the result) to
`<base>.npz`, with a hash of the SG part of the yaml (every key except the `dehom`, `nonlinear` and `failure`
blocks) and a format number. A shell SG also gets `<base>_layups.npz` with the wall records of its sections.

`opensg case.yaml D` and `msg_dehom` read `<base>.npz` when its hash equals that of the yaml, so a new load case
needs no new homogenization. When the file is missing, or the mesh, materials or header changed, they run the
homogenization again. The file holds numbers and text only (no pickled objects).
