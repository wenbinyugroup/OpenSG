# Input reference

One SG is one yaml file. The reader is `sg_utilities.read_sg`. It checks the file once against the key table
`sg_utilities.YAML_KEYS` (this page is generated from the same table by `docs/scripts/input_reference.py`): a value
of the wrong type or outside the allowed values raises `InputError` with the key, the value found and what is
allowed. A key the table does not hold is read past with a warning that names it and the closest known key.

The mesh blocks (`nodes`, `cells`, `elements`, `orientation`, `mat_id`) are read by a byte scanner without the yaml
parser (`sg_utilities._mesh_rows`), the rest by PyYAML. Every number is read as float64.

## Units

OpenSG has no unit system of its own. Give every length in one unit and every modulus in one unit (for example m
and Pa, or mm and MPa). The law comes back in the same units. Inside the solve the lengths are divided by the SG
size and the moduli by the nearest power of 2 to the largest modulus, then the law is scaled back
(`sg_constitutive.unit_scale`, `sg_constitutive.scale_back`, {doc}`../theory/units_solvers`).

In the tables, allowed `a|b` means one of the values, `lo..hi` a closed range, `n|m values` the count of a list,
followed by the range of each value. Default `required`: the check refuses the block without the key.

## Top-level keys

The SG dimension of `msg: solid` decides the element tables (`sg_mesh.build_batches`): 1-D line elements, 2-D triangles and quadrilaterals, 3-D tetrahedra and hexahedra. Beam (`n_model: 1`): a 2-D SG lies in the `(x2, x3)` plane, a 3-D SG has the beam axis along the third column. Plate: the thickness along the last column.

| key | type | default | units | allowed | meaning |
|---|---|---|---|---|---|
| `msg` | str | from the mesh keys | - | solid\|shell | SG meshed with solid elements, or with Reissner-Mindlin wall elements |
| `n_model` | int | required by msg_homo | - | 1\|2\|3 | macro model: 1 beam, 2 plate, 3 solid |
| `refined` | int | required by msg_homo for n_model 1 and 2 | - | 0\|1 | 0 classical, 1 refined (Timoshenko beam, Reissner-Mindlin plate), ignored for n_model 3 |
| `solver` | str | auto | - | auto\|iterative\|direct\|superlu\|cg_cheb\|cg_amg | linear solver |
| `aperiodic` | int | 0 | - | 0\|1 | 1 forces the aperiodic route along the first macro direction even when its faces match |
| `omega` | float | the SG measure | length^dim | > 0 | measure the law is divided by, n_model 3 only, for an SG with voids at its boundary |
| `reference` | float | 0 | - | 0..1 | msg: shell wall reference surface, 0 OML, 0.5 mid-surface, 1 IML |
| `dim` | int | from the node spread | - | 1\|2\|3 | SG dimension of a msg: solid SG |
| `analysis` | any | none | - | - | kept in the header, no route reads it |
| `nodes` | mesh | required | length | - | node coordinates, one row of 1 to 3 numbers per node |
| `cells` | mesh | cells or elements | - | - | elements, 0-based node numbers in gmsh order |
| `elements` | mesh | cells or elements | - | - | elements, 1-based node numbers in gmsh order |
| `mat_id` | mesh | one material, or the element sets | - | - | 1-based material id of each element |
| `orientation` | mesh | the SG frame | - | - | element frame, 9 numbers per element (msg: shell e1 e2 e3, e3 the inward wall normal) |
| `elementOrientations` | mesh | none | - | - | older spelling of orientation |
| `materials` | materials | required | - | - | {id: material block} or a list of material blocks |
| `sets` | block sets | none | - | - | element sets |
| `sections` | blocks section | none | - | - | msg: shell wall layups, or the plies of a 1-D layup SG |
| `sg` | block sg | none | - | - | header of a 1-D layup SG |
| `dehom` | block dehom | none | - | - | load cases of the dehomogenization |
| `failure` | block failure | none | - | - | failure criteria and load cases |
| `nonlinear` | block nonlinear | none | - | - | macro strain of the nonlinear classical beam |

## Material block

One entry of `materials`. `type` 0 reads `E` and `nu` (G = E / (2 (1 + nu))), 1 reads `engineering` or `elastic`, 2 reads `C`. The list form gives `name` and `elastic`. A block with `conductivity` alone and no elastic keys runs the conduction alone. An SG whose materials give `cte` or `conductivity` must be periodic in every macro direction.

| key | type | default | units | allowed | meaning |
|---|---|---|---|---|---|
| `type` | int | from the keys given | - | 0\|1\|2 | 0 isotropic, 1 orthotropic, 2 anisotropic |
| `name` | id | the material id | - | - | name used by element sets and layups |
| `E` | numbers | none | stress | 1\|3 values > 0 | Young's modulus, or E1 E2 E3 |
| `G` | numbers | none | stress | 1\|3 values > 0 | shear modulus, or G12 G13 G23 |
| `nu` | numbers | none | - | 1\|3 values | Poisson ratio, or nu12 nu13 nu23 |
| `elastic` | block elastic | none | - | - | E, G and nu of the list form |
| `engineering` | numbers | none | stress | 9 values | E1 E2 E3 G12 G13 G23 nu12 nu13 nu23 |
| `C` | numbers | none | stress | 36 values | 6 x 6 stiffness, order 11 22 33 23 13 12 |
| `angle` | float | 0 | degree | - | ply angle about y3, fiber at +angle |
| `density` | float | 0 | mass/length^3 | >= 0 | mass per unit volume |
| `rho` | float | 0 | mass/length^3 | >= 0 | older spelling of density |
| `cte` | numbers | none | 1/temperature | 1\|3\|6 values | thermal expansion: 1 isotropic, 3 alpha11 alpha22 alpha33, 6 with 2alpha23 2alpha13 2alpha12 |
| `conductivity` | numbers | none | power/(length temperature) | 1\|3\|6 values | $k_{11}\ k_{22}\ k_{33}\ k_{23}\ k_{13}\ k_{12}$, 1 isotropic, 3 the diagonal |
| `strength` | block strength | none | stress | - | strengths for the failure criteria |
| `strain_limit` | block strength | none | - | - | strain limits for the failure criteria |
| `criterion` | criterion | the failure block | - | - | failure criterion of this material |
| `aux` | any | none | - | - | written by other tools, not read |
| `full_name` | any | none | - | - | written by other tools, not read |

## elastic block of a material

Three values each are E1 E2 E3, G12 G13 G23, nu12 nu13 nu23.

| key | type | default | units | allowed | meaning |
|---|---|---|---|---|---|
| `E` | numbers | required | stress | 1\|3 values > 0 | Young's modulus, or E1 E2 E3 |
| `G` | numbers | required | stress | 1\|3 values > 0 | shear modulus, or G12 G13 G23 |
| `nu` | numbers | required | - | 1\|3 values | Poisson ratio, or nu12 nu13 nu23 |

## strength and strain_limit blocks of a material

Stresses in `strength`, strains in `strain_limit`. Isotropic: `Xt Xc S`. Orthotropic and anisotropic: `Xt Yt Zt Xc Yc Zc S23 S13 S12`. Compressive strengths are positive.

| key | type | default | units | allowed | meaning |
|---|---|---|---|---|---|
| `Xt` | float | none | stress | > 0 | tension along 1, isotropic: the tension |
| `Yt` | float | none | stress | > 0 | tension along 2 |
| `Zt` | float | none | stress | > 0 | tension along 3 |
| `Xc` | float | none | stress | > 0 | compression along 1, isotropic: the compression |
| `Yc` | float | none | stress | > 0 | compression along 2 |
| `Zc` | float | none | stress | > 0 | compression along 3 |
| `S23` | float | none | stress | > 0 | shear in the 2-3 plane |
| `S13` | float | none | stress | > 0 | shear in the 1-3 plane |
| `S12` | float | none | stress | > 0 | shear in the 1-2 plane |
| `S` | float | none | stress | > 0 | isotropic shear |

## sets block

Instead of `mat_id`: one element set per material, by material name or by position.

| key | type | default | units | allowed | meaning |
|---|---|---|---|---|---|
| `element` | blocks set | none | - | - | element sets |

## One element set

| key | type | default | units | allowed | meaning |
|---|---|---|---|---|---|
| `name` | id | none | - | - | set name, a material name or a section elementSet |
| `labels` | labels | none | - | - | 1-based element numbers, or all |

## One section

`msg: shell`: `elementSet` and `layup`. A `msg: solid` file with `sections` and `elements` but no `cells` and no `orientation` is a 1-D layup SG (`sg_utilities._read_plate_1d`): one 5-node line element per ply, each section `elementSet`, `material`, `angle`, `thickness`.

| key | type | default | units | allowed | meaning |
|---|---|---|---|---|---|
| `elementSet` | id | required | - | - | element set of the section |
| `layup` | layup | none | length, degree | - | msg: shell plies from the OML side, each [material name, thickness, angle] |
| `material` | id | none | - | - | 1-D layup SG: material name of the ply |
| `angle` | float | 0 | degree | - | 1-D layup SG: ply angle |
| `thickness` | float | the element span | length | > 0 | 1-D layup SG: ply thickness |
| `type` | any | none | - | - | written by other tools, not read |

## sg block of a 1-D layup SG

| key | type | default | units | allowed | meaning |
|---|---|---|---|---|---|
| `reference_fraction` | float | from the node coordinates | - | 0..1 | reference plane of a 1-D layup SG, 0 bottom, 1 top |
| `type` | any | none | - | - | written by other tools, not read |
| `thickness` | any | none | - | - | written by other tools, not read |
| `n_ply` | any | none | - | - | written by other tools, not read |
| `n_per_layer` | any | none | - | - | written by other tools, not read |
| `elem_order` | any | none | - | - | written by other tools, not read |

## dehom block

Read by `sg_dehom.read_dehom`, for example `dehom: {kind: strain, loads: plate_loads.txt, vtu: true}`. Without `loads`, a file `<base>_loads.txt` next to the yaml is read when it exists (`sg_dehom.LOAD_FILE`). The cases written in the yaml come first, then the rows of the load file (see Load file below).

| key | type | default | units | allowed | meaning |
|---|---|---|---|---|---|
| `kind` | str | required with a load file | - | strain\|force | the load file rows (and the cases without kind) are macro strains or stress resultants |
| `loads` | str | <base>_loads.txt when it exists | - | - | load file, path from the yaml folder |
| `cases` | blocks case | none | - | - | load cases written in the yaml, before the load file rows |
| `vtu` | bool | false | - | true\|false | write the ParaView files of every load case |

## One load case (dehom and failure)

`values` holds one number per macro strain of the model, in the order of the Load file table below: 4 Euler-Bernoulli beam, 6 the other models.

| key | type | default | units | allowed | meaning |
|---|---|---|---|---|---|
| `case` | id | dehom: the position in the list | - | - | load case id |
| `kind` | str | dehom: the kind of the block | - | strain\|force | the values are macro strains or stress resultants |
| `values` | numbers | none | - | - | one value per macro strain of the model |
| `d1` | numbers | none | - | 6 values | x1 derivative of the refined plate strains |
| `d2` | numbers | none | - | 6 values | x2 derivative of the refined plate strains |
| `dT` | float | none | temperature | - | uniform temperature change |
| `grad` | numbers | none | temperature/length | 3 values | macro temperature gradient |

## failure block

Read by `opensg.msg_failure(yaml)` (Python, msg: solid SGs). Without `cases` and `loads` the dehom cases are used. The criteria: `max_principal_stress`, `max_principal_strain`, `max_shear_stress`, `max_shear_strain`, `mises`, `max_stress`, `max_strain`, `tsai_hill`, `tsai_wu`, `hashin` (the first five for isotropic materials).

| key | type | default | units | allowed | meaning |
|---|---|---|---|---|---|
| `criterion` | criterion | required unless every material names one | - | - | one criterion, or {material name: criterion} |
| `cases` | blocks case | the dehom cases | - | - | load cases |
| `kind` | str | required with a load file | - | strain\|force | the load file rows (and the cases without kind) are macro strains or stress resultants |
| `loads` | str | none | - | - | load file, path from the yaml folder |
| `strengths` | str | none | - | force\|strain | strength ratios under unit loads of this kind |
| `envelope` | block envelope | none | - | - | failure envelope in one load plane |

## envelope block of the failure block

| key | type | default | units | allowed | meaning |
|---|---|---|---|---|---|
| `kind` | str | force | - | force\|strain | load kind of the envelope |
| `directions` | numbers | required | - | 2 values >= 1 | the two 1-based load directions |

## nonlinear block

Read by `sg_nonlinear.nonlinear_block` for `msg: solid`, `n_model: 1`, `refined: 0` on a 2-D SG only.

| key | type | default | units | allowed | meaning |
|---|---|---|---|---|---|
| `strain` | numbers | required | - | - | macro strain $\varepsilon_{11}\ \kappa_{1}\ \kappa_{2}\ \kappa_{3}$ |
| `steps` | int | 1 | - | >= 1 | load steps |
| `tol` | float | 1e-9 | - | > 0 | residual over load, 2-norms, per step |
| `max_iter` | int | 25 | - | >= 1 | Newton iterations per step |

## Routes of msg: shell

| mesh | `n_model: 1` | `n_model: 3` |
|---|---|---|
| line elements of 3 to 5 nodes | beam cross-section | solid SG periodic in its plane |
| surface elements of 3, 4, 6, 8 or 9 nodes | 3-D segment periodic along its axis, or aperiodic (tapered, or `aperiodic: 1`) | solid SG periodic along x1, x2, x3 |

`n_model: 2` with a shell mesh is refused. 2-node line elements are refused (`sg_mesh.line_order`).

## Load file

The load file holds numbers only, read by `sg_dehom.read_load_table`: one row per load case, columns separated by
blanks, text after `#` and blank lines skipped. The `kind` of the dehom block is the kind of every row. The load
cases are numbered by row, 1, 2, ... A classical plate under two strain cases:

```text
1.0e-3  0       0  0       0  0
0       2.0e-4  0  1.0e-2  0  0
```

Each row holds the values of the model, then the optional columns that apply, in this order: d1 then d2, dT,
g1 g2 g3. The number of columns tells which optional columns are given. A row of three numbers is a macro
temperature gradient alone (an SG with the conductivity alone).

| model | kind strain | kind force |
|---|---|---|
| beam, refined 0 | $\varepsilon_{11}\ \kappa_{1}\ \kappa_{2}\ \kappa_{3}$ | $F_{1}\ M_{1}\ M_{2}\ M_{3}$ |
| beam, refined 1 | $\varepsilon_{11}\ 2\varepsilon_{12}\ 2\varepsilon_{13}\ \kappa_{1}\ \kappa_{2}\ \kappa_{3}$ | $F_{1}\ F_{2}\ F_{3}\ M_{1}\ M_{2}\ M_{3}$ |
| plate, refined 0 | $\varepsilon_{11}\ \varepsilon_{22}\ 2\varepsilon_{12}\ \kappa_{11}\ \kappa_{22}\ 2\kappa_{12}$ | $N_{11}\ N_{22}\ N_{12}\ M_{11}\ M_{22}\ M_{12}$ |
| plate, refined 1 | $\varepsilon_{11}\ \varepsilon_{22}\ 2\varepsilon_{12}\ \kappa_{11}\ \kappa_{22}\ 2\kappa_{12}$ | $N_{11}\ N_{22}\ N_{12}\ M_{11}\ M_{22}\ M_{12}$ |
| solid | $\varepsilon_{11}\ \varepsilon_{22}\ \varepsilon_{33}\ 2\varepsilon_{23}\ 2\varepsilon_{13}\ 2\varepsilon_{12}$ | $\sigma_{11}\ \sigma_{22}\ \sigma_{33}\ \sigma_{23}\ \sigma_{13}\ \sigma_{12}$ |

| optional columns | model | meaning |
|---|---|---|
| d1 (6), then d2 (6) | plate, refined 1 | x1 and x2 derivatives of the six plate strains, in the order of the strains |
| dT (1) | `msg: solid` with `cte` | uniform temperature change from the reference temperature |
| g1 g2 g3 (3) | `msg: solid` with `conductivity` | macro temperature gradient dT/dy1 dT/dy2 dT/dy3 |

The beam and plate strains are the macro strains of the reference line or surface, the forces the stress resultants
per unit length or width, the solid values the average strain or stress. Numbers are parsed by Python `float()`,
which rounds every decimal string correctly: a value written with 17 significant digits reads back bit for bit.

## Environment variables

See {doc}`../installation`: `JAX_COMPILATION_CACHE_DIR`, `OPENSG_SLAB_BYTES`, `JAX_PLATFORMS`.
