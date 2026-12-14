# Input reference

One SG is one yaml file. The reader is `sg_utilities.read_sg`. The mesh blocks (`nodes`, `cells`, `elements`,
`orientation`, `mat_id`) are read by a byte scanner without the yaml parser (`sg_utilities._mesh_rows`), the rest
by PyYAML. Every number is read as float64. The keys below are the ones the code reads: the source of each row is
given as `file:function`.

## Units

OpenSG has no unit system of its own. Give every length in one unit and every modulus in one unit (for example m
and Pa, or mm and MPa). The law comes back in the same units. Inside the solve the lengths are divided by the SG
size and the moduli by the nearest power of 2 to the largest modulus, then the law is scaled back
(`sg_constitutive.unit_scale`, `sg_constitutive.scale_back`, {doc}`../theory/units_solvers`).

## Header keys

| key | type | default | allowed | meaning | read in |
|---|---|---|---|---|---|
| `msg` | str | from the mesh keys | `solid`, `shell` | SG meshed with solid elements, or with Reissner-Mindlin wall elements | `sg_utilities:read_sg` |
| `n_model` | int | none, required | `1`, `2`, `3` | macro model: 1 beam, 2 plate, 3 solid | `sg_homo:msg_homo` |
| `refined` | int | none, required for `n_model` 1 and 2 | `0`, `1` | 0 classical, 1 refined (Timoshenko beam, Reissner-Mindlin plate). Ignored for `n_model: 3` | `sg_homo:msg_homo` |
| `solver` | str | `auto` | `auto`, `direct`, `superlu`, `cg_amg`, `cg_cheb`, `iterative` | linear solver ({doc}`../theory/units_solvers`) | `sg_homo:msg_homo`, `sg_solvers:make_solver` |
| `aperiodic` | int | `0` | `0`, `1` | 1 forces the aperiodic route along the first macro direction even when its faces match | `sg_homo:homo_solid`, `sg_homo:homo_shell` |
| `omega` | float | the SG measure | > 0 | the measure the law is divided by, for `n_model: 3` only (volume of a 3-D SG, area of a 2-D SG). Use it for an SG with voids at its boundary | `sg_homo:homo_solid`, `sg_homo:homo_shell` |
| `reference` | float | `0.0` | 0 to 1 | `msg: shell` only: wall reference surface, 0 OML (outer mold line, the default), 0.5 mid-surface, 1 IML (inner mold line), any value between | `sg_homo:homo_shell` (`REFERENCE_DEFAULT`) |
| `dim` | int | from the node spread | `1`, `2`, `3` | SG dimension of a `msg: solid` SG. Without it the highest coordinate column with a spread above 1e-9 times the largest spread decides | `sg_utilities:read_sg` |
| `analysis` | str | none | any | read and kept in the header, no route reads it | `sg_utilities:read_sg` |

The SG dimension of `msg: solid` decides the element tables (`sg_mesh.build_batches`): 1-D line elements,
2-D triangles and quadrilaterals, 3-D tetrahedra and hexahedra.

## msg: solid

| key | type | meaning |
|---|---|---|
| `nodes` | list of rows of 1 to 3 floats | node coordinates. Beam (`n_model: 1`): a 2-D SG in the `(x2, x3)` plane (the cross-section), a 3-D SG with the beam axis along the third column (mesh z, `sg_homo._BEAM_AXES`). Plate: the thickness along the last column. |
| `cells` | list of int rows | elements, 0-based node numbers in gmsh order. A file may mix element types. |
| `elements` | list of int rows | the same, 1-based (the other spelling) |
| `mat_id` | list of int | 1-based material id of each element |
| `sets: element:` | list of `{name, labels}` | instead of `mat_id`: one set per material, by material name or by position, `labels` 1-based element numbers or `all` (`sg_utilities._mat_id_from_sets`) |
| `materials` | dict `{id: block}` or list of blocks | see the material table below |
| `orientation` | list of rows of 9 floats | element frame of each element: three unit vectors, each written in the order (y2, y3, axial) (`sg_utilities.elem_rotation_from_yaml`). `elementOrientations` is read as the same key. Without it the element frame is the SG frame. |

### Material block

| key | type | default | meaning |
|---|---|---|---|
| `type` | int | from the keys given | 0 isotropic (`E`, `nu`), 1 orthotropic (`engineering` or `elastic`), 2 anisotropic (`C`) |
| `E`, `nu` | float | none | isotropic modulus and Poisson ratio, G = E / (2 (1 + nu)) (`sg_utilities.build_material_C`) |
| `engineering` | 9 floats | none | E1 E2 E3 G12 G13 G23 nu12 nu13 nu23 (`sg_utilities.C_from_eng`) |
| `elastic: {E, G, nu}` | 3 values each, or 1 | none | the list form, read into `engineering` (`sg_utilities._material_list_entry`) |
| `C` | 6 x 6 floats | none | stiffness in the order 11 22 33 23 13 12, engineering shear strains |
| `angle` | float, degrees | `0` | ply angle about y3, fiber at +angle (`sg_utilities.rotate_C`) |
| `density` or `rho` | float | `0` | mass per unit volume, for the mass matrix (`sg_constitutive.mass_law`) |
| `cte` | 1, 3 or 6 floats | none | thermal expansion: 1 isotropic, 3 alpha11 alpha22 alpha33, 6 alpha11 alpha22 alpha33 2alpha23 2alpha13 2alpha12 (`sg_constitutive.cte_column`). Given for any material, the thermal law is computed. |
| `conductivity` | 1, 3 or 6 floats | none | k11 k22 k33 k23 k13 k12 (`sg_constitutive.conductivity_tensor`). Given for every material and `n_model: 3`, the effective conductivity is computed. A material block with the conductivity alone and no elastic keys runs the conduction alone. |
| `name` | str | id | used by element sets and by layups |

An SG whose materials give `cte` or `conductivity` must be periodic in every macro direction
(`sg_homo.homo_solid` refuses it otherwise).

### 1-D layup SG (plate)

A `msg: solid` file with `sections` and `elements` but no `cells` and no `orientation` is a 1-D layup SG
(`sg_utilities._read_plate_1d`): one 5-node line element per ply, each section `{elementSet, material, angle,
thickness}`, and `sg: {reference_fraction}` for the reference plane (0 bottom to 1 top). The layup SG is built by
`sg_utilities.layup_sg` with `LAYUP_ELEMENT_ORDER = 4` (5 nodes per ply).

## msg: shell

A shell SG is meshed with wall elements on the reference surface of the walls (SPEC UPDATE 19 and 20).

| key | type | meaning |
|---|---|---|
| `nodes` | rows of 3 floats | nodes on the reference surface |
| `elements` | 1-based int rows | line elements of 3 to 5 nodes (2-D cross-section SG) or surface elements of 3, 4, 6, 8 or 9 nodes (3-D SG). 2-node line elements are refused (`sg_mesh.line_order`). |
| `sets: element:` | list of `{name, labels}` | element sets the sections name |
| `sections` | list of `{elementSet, layup}` | `layup`: plies from the OML side first, each `[material name, thickness, angle in degrees]` |
| `orientation` | rows of 9 floats | per element: e1, e2, e3. e3 is the wall normal pointing inward. A surface element takes e1 from this row projected on its tangent plane (`sg_mesh.surface_e1`). |
| `materials` | list of `{name, density, elastic: {E, G, nu}}` | ply materials, 3 values each for E, G, nu |

Routes of `msg: shell` (`sg_homo.homo_shell`):

| mesh | `n_model: 1` | `n_model: 3` |
|---|---|---|
| line elements | beam cross-section | solid SG periodic in its plane |
| surface elements | 3-D segment periodic along its axis, or aperiodic (tapered, or `aperiodic: 1`) | solid SG periodic along x1, x2, x3 |

`n_model: 2` with a shell mesh is refused.

## The dehom block

```yaml
dehom:
  cases:
  - case: 1
    kind: force          # strain | force
    values: [1000.0, 10.0, 20.0, 30.0]
  table: loads.txt       # optional, path from the yaml folder
```

`sg_dehom.read_dehom` reads the keys `cases` and `table` (any other key is refused). Each case has `case` (id),
`kind` (`strain` or `force`), `values` (one per macro strain of the model: 4 Euler-Bernoulli, 6 Timoshenko,
6 classical plate, 8 Reissner-Mindlin, 6 solid), and optionally `d1`, `d2` (6 values each, x1 and x2
derivatives of the refined plate strains), `dT` (uniform temperature change) and `grad` (3 values, macro
temperature gradient). Without `table`, a file `<base>_loads.txt` next to the yaml is read when it exists
(`sg_dehom.LOAD_FILE`).

### Load file

`sg_dehom.read_load_table` reads plain text: text after `#` is a comment, blank lines are skipped, the first other
line is the header, then one line per load case. Columns are separated by blanks.

```text
# case kind and the values of the model, then the optional columns
case  kind    F1      M1    M2    M3
1     force   1000.0  10.0  20.0  30.0
2     strain  1e-4    0     0     0
```

| column | meaning |
|---|---|
| `case` | load case id, first column |
| `kind` | `strain` or `force`, second column |
| any other name | the values, in the order of the model strains |
| `d1_1` to `d1_6`, `d2_1` to `d2_6` | x1 and x2 derivatives of the refined plate strains |
| `dT` | uniform temperature change from the reference temperature |
| `g1 g2 g3` | macro temperature gradient dT/dy1 dT/dy2 dT/dy3 (all three) |

Numbers are parsed by Python `float()`, which rounds every decimal string correctly: a value written with 17
significant digits reads back bit for bit (SPEC UPDATE 37 and 38).

## The nonlinear block

```yaml
nonlinear:
  strain: [1e-3, 0.0, 0.0, 0.0]   # eps11 k1 k2 k3
  steps: 4
  tol: 1e-9
  max_iter: 25
```

Read by `sg_nonlinear.nonlinear_block` for `msg: solid`, `n_model: 1`, `refined: 0` on a 2-D SG only
(`sg_nonlinear.msg_nonlinear`). Defaults: `steps` 1, `tol` 1e-9 (2-norm of the residual over the 2-norm of the
load of the step), `max_iter` 25 (`N_STEPS`, `TOL`, `MAX_ITER`).

## The failure block

Read by `sg_failure.msg_failure`: each material carries `strength` (stresses: isotropic `Xt Xc S`, anisotropic
`Xt Yt Zt Xc Yc Zc S23 S13 S12`) or `strain_limit` (the same names in strain), and the top-level `failure:` block
gives `criterion` (one name, or one per material name) and `cases` or `table` as the dehom block. The criteria
(`sg_failure.CRITERIA`): `max_principal_stress`, `max_principal_strain`, `max_shear_stress`, `max_shear_strain`,
`mises` (isotropic), `max_stress`, `max_strain`, `tsai_hill`, `tsai_wu`, `hashin` (orthotropic and anisotropic).

## Environment variables

See {doc}`../installation`: `JAX_COMPILATION_CACHE_DIR`, `OPENSG_SLAB_BYTES`, `JAX_PLATFORMS`.
