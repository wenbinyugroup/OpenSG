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
| 1 beam | Euler-Bernoulli 4x4 `[eps11 kappa1 kappa2 kappa3]` | Timoshenko 6x6 `[eps11 gam12 gam13 kappa1 kappa2 kappa3]` | 2-D cross-section (solid), 3-D segment (solid, periodic or aperiodic), line-element cross-section (shell), surface-element segment (shell) |
| 2 plate | Classical plate 6x6 `[N11 N22 N12 M11 M22 M12]` | Reissner-Mindlin 8x8 `[... Q1 Q2]` | 1-D layup, 2-D or 3-D solid SG |
| 3 solid | Cauchy continuum 6x6 `[11 22 33 23 13 12]` | (not used) | 1-D, 2-D or 3-D solid SG, line-element or surface-element shell SG |

The model names and strain orders are the ones the command prints (`_LAWS` in `sg_main.py`). The SG meshes per row
are the routes of `homo_solid` and `homo_shell` in `sg_homo.py`.

::::{grid} 2
:gutter: 3

:::{grid-item-card} Installation
:link: installation
:link-type: doc

The package, the conda environment, CPU and GPU, the dependency list.
:::

:::{grid-item-card} Getting started
:link: getting_started
:link-type: doc

Run the first SG and read the files the run writes.
:::

:::{grid-item-card} Input and output reference
:link: reference/input
:link-type: doc

Every yaml key, the load file of dehomogenization, every output file.
:::

:::{grid-item-card} Theory
:link: theory/index
:link-type: doc

Models, constraints, periodic and aperiodic SGs, shell walls, units, solvers.
:::

:::{grid-item-card} Verification
:link: verification
:link-type: doc

The tutorials made from the test cases and the comparison with SwiftComp.
:::

:::{grid-item-card} API and developer guide
:link: api
:link-type: doc

Every public function, the code map, the test tiers and the release steps.
:::
::::

```{toctree}
:hidden:
:maxdepth: 2
:caption: Introduction

installation
getting_started
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Tutorials
:glob:

tutorials/inde[x]
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Usage

reference/input
reference/output
theory/index
api
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Backmatter

verification
developer
references
```
