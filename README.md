# OpenSG

OpenSG computes the constitutive law of a beam, plate or 3D solid model from a Structure Genome (SG), the smallest
mathematical building block of a structure, by the Mechanics of Structure Genome (MSG). This step is
homogenization. From the macro strains or forces of a structural analysis it recovers the local strain, stress and
displacement in the SG (dehomogenization). An SG is a finite-element mesh with its materials, given in one yaml
file, and one command runs it. OpenSG is written in JAX and runs on the CPU or on a GPU. It is developed by the
Multiscale Structural Mechanics Group of Prof. Wenbin Yu at Purdue University.

## What it computes

The yaml names the kind of SG (`msg: solid` for solid elements, `msg: shell` for Reissner-Mindlin wall elements)
and the macro model (`n_model`, `refined`).

| `n_model` | `refined: 0` | `refined: 1` |
|---|---|---|
| 1 beam | Euler-Bernoulli 4x4 `[eps11 kappa1 kappa2 kappa3]` | Timoshenko 6x6 `[eps11 gam12 gam13 kappa1 kappa2 kappa3]` |
| 2 plate | classical plate 6x6 `[N11 N22 N12 M11 M22 M12]` | Reissner-Mindlin 8x8 `[N11 N22 N12 M11 M22 M12 Q1 Q2]` |
| 3 solid | Cauchy continuum 6x6 `[11 22 33 23 13 12]` | |

Besides the stiffness and compliance matrices, a run gives the mass matrix, and when the yaml asks for it the
thermal expansion terms and the effective thermal conductivity. A `dehom` block in the yaml adds the local fields
of given load cases, and a `nonlinear` block the geometrically nonlinear classical beam.

Element types:

| SG | elements |
|---|---|
| `msg: solid`, 1D (layup through the thickness) | line, 2 to 5 nodes |
| `msg: solid`, 2D | tri3, tri6, quad4, quad9 |
| `msg: solid`, 3D | tet4, tet10, hex8 |
| `msg: shell`, line elements (beam cross-section contour) | line, 3 nodes (default), 4 or 5 nodes |
| `msg: shell`, surface elements | quad4 (MITC4+), tri3 (MITC3+), quad8 and quad9 (MITC9), tri6 |

A direction in which the SG is periodic is tied node to node. A direction that is not periodic (a tapered segment,
for example) is solved with the end cross-sections of the SG as boundary values.

## Install

```bash
pip install opensg
```

OpenSG needs a 64-bit Python 3.11 or newer. No GPU is needed. `pip install "opensg[fast]"` adds the PARDISO direct
solver and the algebraic-multigrid solver (without them the direct solves use SciPy SuperLU), and
`pip install "opensg[cuda12]"` runs JAX on an NVIDIA GPU.

From the source tree with conda, the same four commands on Linux, macOS (Apple Silicon and Intel) and Windows
(Windows: in the Anaconda or Miniforge Prompt):

```bash
git clone https://github.com/wenbinyugroup/OpenSG.git
cd OpenSG
conda env create -f environment-cpu.yml      # environment.yml on Linux with an NVIDIA GPU (CUDA 12)
conda activate opensg
```

This installs OpenSG in editable mode with pytest in a new environment named `opensg`. Install into a new environment: an existing one (an Anaconda base environment, for example) may hold an old numba or llvmlite that blocks the install. Details are in the [installation guide](https://wenbinyugroup.github.io/OpenSG/installation.html).

## Quick start

An SG is one yaml file: nodes, elements, materials and the macro model. The repository ships the test SGs. Copy
one, a 1D SG of a nine-layer sandwich plate (graphite/epoxy faces, foam core), and run it:

```bash
cp tests/solid/yaml/get_plate_props_from_solid/plate_layup_line5_r1/1dsg.yaml .
opensg 1dsg.yaml
```

The Reissner-Mindlin stiffness matrix is in `1dsg.out`, next to `1dsg.ech` (the periodicity check) and `1dsg.npz`
(the saved homogenization). Each step of OpenSG is one command:

| command | step | files |
|---|---|---|
| `opensg case.yaml` | homogenization: the constitutive law | `case.out`, `case.ech`, `case.npz` |
| `opensg case.yaml D` | dehomogenization: local strain and stress under the load cases of the `dehom` block | `case_dehom.txt`, VTU files with `vtu: true` |
| `opensg case.yaml F` | failure analysis of the `failure` block: failure index, strength ratio, first-failure loads, failure envelope | `case_failure.txt`, `case_strength.txt`, `case_envelope.txt` |

`D` and `F` reuse the saved homogenization while the SG is unchanged. `opensg <folder>` runs every SG yaml of a
folder, and `opensg --help` lists the options.

The same from Python or a Jupyter notebook:

```python
import opensg

result = opensg.msg_homo("1dsg.yaml")     # homogenization, writes no file
print(result.const_law)                   # (8, 8) Reissner-Mindlin stiffness matrix

opensg.run("1dsg.yaml")                   # the opensg command: prints the steps and writes the files
# opensg.run("case.yaml", mode="D")       # dehomogenization, as opensg case.yaml D
# opensg.run("case.yaml", mode="F")       # failure, as opensg case.yaml F
```

## Tests

```bash
pytest tests/unit -m "not slow"      # unit tests of every module
pytest -m ci tests/solid tests/swiftcomp    # the set the continuous integration runs
pytest -m swiftcomp                  # every case that has a SwiftComp reference
```

The test tiers, the markers and how to add a case are described in [CONTRIBUTING.md](https://github.com/wenbinyugroup/OpenSG/blob/main/CONTRIBUTING.md).

## Documentation

The documentation is online at [wenbinyugroup.github.io/OpenSG](https://wenbinyugroup.github.io/OpenSG/):

- [Getting started](https://wenbinyugroup.github.io/OpenSG/getting_started.html): the first SG, the three commands, the files a run writes
- [Tutorials](https://wenbinyugroup.github.io/OpenSG/tutorials/index.html): beam, plate, solid, thermal and shell SGs from the test cases and earlier
  OpenSG examples (airfoil section, tapered blade segment, laminate and sandwich plates, unidirectional composite,
  lattices, thermal expansion and conductivity, failure), each compared with SwiftComp, VABS or FEniCSx OpenSG
- [Theory](https://wenbinyugroup.github.io/OpenSG/theory/index.html): MSG basics, beam, plate, solid and shell models, MITC shell elements, constraints,
  thermal problems and solvers
- [Input reference](https://wenbinyugroup.github.io/OpenSG/reference/input.html) and [output reference](https://wenbinyugroup.github.io/OpenSG/reference/output.html): every yaml key and every
  file a run writes
- [Code map](https://wenbinyugroup.github.io/OpenSG/reference/code_map.html): how homogenization, constraints, assembly, the solve and dehomogenization
  fit together
- [Python API](https://wenbinyugroup.github.io/OpenSG/api.html)

The Sphinx sources are in `docs/`. Build them with

```bash
pip install -e ".[docs]"
python -m sphinx -b html docs docs/_build/html
```

## Contributing, support and conduct

- [CONTRIBUTING.md](https://github.com/wenbinyugroup/OpenSG/blob/main/CONTRIBUTING.md): setting up the environment, the code rules, the tests, pull requests and
  releases.
- [SUPPORT.md](https://github.com/wenbinyugroup/OpenSG/blob/main/SUPPORT.md): where to ask a question or report a problem.
- [CODE_OF_CONDUCT.md](https://github.com/wenbinyugroup/OpenSG/blob/main/CODE_OF_CONDUCT.md): the Contributor Covenant 2.1, which every contributor follows.
- [CHANGELOG.md](https://github.com/wenbinyugroup/OpenSG/blob/main/CHANGELOG.md): the changes of each version.

## How to cite

The citation data are in [CITATION.cff](https://github.com/wenbinyugroup/OpenSG/blob/main/CITATION.cff). On GitHub, the "Cite this repository" button gives them as
BibTeX and APA.

## Authors and credit

- Akshat Bagla (Purdue University): lead developer
- Wenbin Yu (Purdue University): the Mechanics of Structure Genome, principal investigator
- Ernesto Camarena (Sandia National Laboratories): wind-blade applications and verification
- `src/fe_jax` is the finite-element core of [fea-in-jax](https://github.com/KeithBallard/fea-in-jax) by Keith
  Ballard (Air Force Research Laboratory), included so that OpenSG installs as one package. Distribution
  Statement A. Approved for public release: distribution is unlimited. Case #: AFRL-2025-4644.

## License

Apache License 2.0, see [LICENSE](https://github.com/wenbinyugroup/OpenSG/blob/main/LICENSE).
