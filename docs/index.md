# OpenSG

OpenSG computes the constitutive law of a beam, plate or 3-D solid model from a Structure Genome (SG), the smallest
mathematical building block of a structure, by the Mechanics of Structure Genome (MSG) ({ref}`Yu 2016 <ref-yu2016>`). This is
homogenization. From the macro strains or forces of the structural analysis it recovers the local strain and stress
in the SG (dehomogenization). It is developed by the Multiscale Structural Mechanics Group of Prof. Wenbin Yu at
Purdue University and is written in JAX.

An SG is a finite-element mesh in one yaml file. One command runs it:

```console
$ opensg case.yaml
```

The yaml names the engine of the SG (`msg: solid` for solid elements, `msg: shell` for Reissner-Mindlin wall
elements) and the macro model (`n_model`, `refined`):

| `n_model` | `refined: 0` | `refined: 1` | SG meshes |
|---|---|---|---|
| 1 beam | Euler-Bernoulli 4x4 $[\varepsilon_{11}\ \kappa_{1}\ \kappa_{2}\ \kappa_{3}]$ | Timoshenko 6x6 $[\varepsilon_{11}\ \gamma_{12}\ \gamma_{13}\ \kappa_{1}\ \kappa_{2}\ \kappa_{3}]$ | 2-D cross-section (solid), 3-D segment (solid, periodic or aperiodic), line-element cross-section (shell), surface-element segment (shell, periodic or aperiodic) |
| 2 plate | Classical plate 6x6 $[N_{11}\ N_{22}\ N_{12}\ M_{11}\ M_{22}\ M_{12}]$ | Reissner-Mindlin 8x8 $[\dots\ Q_{1}\ Q_{2}]$ | 1-D layup, 2-D or 3-D solid SG |
| 3 solid | Cauchy continuum 6x6 $[\varepsilon_{11}\ \varepsilon_{22}\ \varepsilon_{33}\ 2\varepsilon_{23}\ 2\varepsilon_{13}\ 2\varepsilon_{12}]$ | (not used) | 1-D, 2-D or 3-D solid SG, line-element or surface-element shell SG |


::::{grid} 2
:gutter: 3

:::{grid-item-card} Installation
:link: installation
:link-type: doc

pip install opensg, the conda environment, CPU and GPU.
:::

:::{grid-item-card} Getting started
:link: getting_started
:link-type: doc

Run the first SG from a terminal or from Python, read the files.
:::

:::{grid-item-card} Tutorials
:link: tutorials/index
:link-type: doc

Beam, plate and solid SGs from the test cases, with SwiftComp.
:::

:::{grid-item-card} Theory
:link: theory/index
:link-type: doc

Models, constraints, periodic and aperiodic SGs, shell walls, solvers.
:::

:::{grid-item-card} Reference
:link: reference/index
:link-type: doc

Every yaml key, every output file and the Python functions.
:::
::::

```{toctree}
:hidden:
:maxdepth: 2

installation
getting_started
tutorials/index
theory/index
reference/index
```
