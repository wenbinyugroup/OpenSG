# API reference

Every public function of `src/opensg`, read from the docstrings by `sphinx.ext.autodoc` with
`sphinx.ext.napoleon` (NumPy style, SPEC UPDATE 44). A docstring that is not yet in the NumPy form is shown as
written until the renaming pass gives it that form (`conf.py`, `_verbatim_until_numpy`). The order follows the code
map of {doc}`developer`, bottom to top.

## Pipelines

```{eval-rst}
.. automodule:: opensg.sg_main
.. automodule:: opensg.sg_homo
.. automodule:: opensg.sg_dehom
.. automodule:: opensg.sg_nonlinear
.. automodule:: opensg.sg_failure
```

## Data types

`read_sg` returns an `SG` (a dataclass that also reads as `sg["cells"]`). `msg_homo`, `homo_solid` and `homo_shell`
return a `Result`: a dict (`result["const_law"]`) whose keys also read as attributes (`result.const_law`, None
when not set). `Result.to_dict()` gives the plain dict.

| SG field | type, shape | meaning |
|---|---|---|
| `msg` | str | "solid" or "shell" |
| `nodes` | float array (n_node, d) | node coordinates, d = 3 for a shell SG, the yaml width for a solid SG, x3 in column 0 for a layup SG |
| `cells` | list of n_elem int lists (n_en each) | 0-based element connectivity, mixed element types allowed |
| `materials` | dict or list of dict | solid: {material id: block}, shell: the yaml material table |
| `header` | dict | top-level scalar keys of the yaml (msg, n_model, refined, aperiodic, omega, reference, analysis, dim, solver) |
| `dim` | int or None | SG dimension of a solid SG (1, 2, 3), None for a shell SG |
| `mat_id` | int array (n_elem,) or None | 1-based material id of each element of a solid SG |
| `orientation` | float array (n_elem, 9) or None | element frames as the yaml writes them |
| `sections` | list of dict or None | shell sections, each {elementSet, layup (n_ply, 3)} |
| `sets` | dict or None | shell element sets {"element": [{name, labels}]} |
| `n_model`, `refined`, `omega` | read from `header`, None when not given | macro model, classical or refined, SG measure |
| `aperiodic` | int, default 0 | 1 asks for the boundary route of an aperiodic SG |
| `reference` | float, default 0.0 | shell wall reference, 0 OML .. 1 IML |
| `solver` | str, default "auto" | linear solver of `sg_solvers` |

| Result key | type, shape | meaning |
|---|---|---|
| `const_law` | float array (n_h, n_h) | effective law: beam 4 x 4 or 6 x 6, plate 6 x 6 or 8 x 8, solid 6 x 6 |
| `V0` | float array (n_dof, n_e) or None | zeroth-order fluctuation per unit macro strain |
| `V1` | float array (n_dof, n_l) or None | first-order fluctuation of the refined model |
| `periodicity` | dict | periodicity report of each macro direction pair |
| `mass` | dict | mass law of `sg_constitutive.mass_law` |
| `cte_eff`, `beta_eff` | float array (6,) | effective CTE and thermal stress per unit temperature, solid model |
| `thermal` | dict | thermal law of the beam and plate models |
| `k_eff` | float array (3, 3) | effective conductivity |

Only the keys a run sets are present (`key in result`, `result.keys()`), in the order they were set.

```{eval-rst}
.. automodule:: opensg.sg_types
```

## Building blocks

```{eval-rst}
.. automodule:: opensg.sg_constitutive
.. automodule:: opensg.sg_constraints
.. automodule:: opensg.sg_assembly
.. automodule:: opensg.sg_mesh
```

## Solvers

```{eval-rst}
.. automodule:: opensg.sg_solvers
.. automodule:: opensg.sg_solvers.direct
.. automodule:: opensg.sg_solvers.cg_amg
.. automodule:: opensg.sg_solvers.cg_cheb
```

## Input, output and utilities

```{eval-rst}
.. automodule:: opensg.sg_utilities
.. automodule:: opensg.sg_write
```
