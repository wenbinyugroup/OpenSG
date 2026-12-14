# OpenSG

**GPU-enabled multiscale modeling of composites.** From the finite-element mesh of a Structure Genome (SG), OpenSG
gives the beam, plate or 3D solid properties of a composite structure, and the local stress in every ply. It is open
source, built on [FEMx](https://github.com/afrl/femx) (AFRL) using JAX, and runs on CPU and GPU. It is developed by the
Multiscale Structural Mechanics Group of Prof. Wenbin Yu at Purdue University.

```console
$ pip install opensg
$ opensg case.yaml
```

![A tapered wind turbine blade segment modeled with solid elements (left) and shell elements (right), each with its end cross-section](_static/opensg_tapered_segment.png)

- **Beam, plate and solid properties**: Timoshenko and Euler-Bernoulli beams, classical and Reissner-Mindlin plates,
  3D solids.
- **Solid or shell models**: 1D, 2D and 3D solid elements, and MITC shell elements.
- **Prismatic and tapered structures**: periodic SGs and tapered blade segments.
- **Local stress and failure**: the strain and stress in every ply for each load case.
- **Verified**: against VABS, SwiftComp and OpenSG FEniCSx in the {doc}`tutorials <tutorials/index>`.
- **Windows, macOS and Linux**: one `pip install`, Python 3.11 or newer.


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

Beam, plate and solid SGs, compared with VABS, SwiftComp and OpenSG FEniCSx.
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
