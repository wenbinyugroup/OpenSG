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
