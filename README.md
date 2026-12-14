# OpenSG

OpenSG computes the constitutive law of a beam, plate or 3-D solid model from a Structure Genome (SG), the smallest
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
| `msg: solid`, 1-D (layup through the thickness) | line, 2 to 5 nodes |
| `msg: solid`, 2-D | tri3, tri6, quad4, quad9 |
| `msg: solid`, 3-D | tet4, tet10, hex8 |
| `msg: shell`, line elements (beam cross-section contour) | line, 3 nodes (default), 4 or 5 nodes |
| `msg: shell`, surface elements | quad4 (MITC4+), tri3 (MITC3+), quad8 and quad9 (MITC9), tri6 |

A direction in which the SG is periodic is tied node to node. A direction that is not periodic (a tapered segment,
for example) is solved with the end cross-sections of the SG as boundary values.

## Install

OpenSG needs Linux x86-64, a 64-bit Python 3.13 and [conda](https://docs.conda.io) (Miniforge or Miniconda). No GPU
is needed.

```bash
git clone https://github.com/wenbinyugroup/OpenSG.git
cd OpenSG
conda env create -f environment-cpu.yml
conda activate opensg
```

`environment-cpu.yml` installs every dependency of `pyproject.toml` and then OpenSG itself in editable mode with
pytest, so the `opensg` command is on the `PATH`. On a machine with an NVIDIA GPU (CUDA 12) use
`environment.yml` instead. A plain pip install into an existing conda environment works as well:

```bash
conda create -n opensg -c conda-forge python=3.13 pip
conda activate opensg
pip install -e ".[dev]"
```

`pip` installs `fenics-basix` 0.12 from PyPI.

## Quick start

The repository ships the test SGs. Copy one, a 1-D SG of a nine-layer sandwich plate (graphite/epoxy faces, foam
core), and run it:

```bash
mkdir run && cd run
cp ../tests/solid/yaml/get_plate_props_from_solid/plate_layup_line5_r1/1dsg.yaml .
opensg 1dsg.yaml
```

The command prints the Reissner-Mindlin stiffness matrix, the solver used and the run time, and writes three files
next to the yaml:

| file | content |
|---|---|
| `1dsg.out` | effective stiffness matrix, compliance matrix and mass matrix |
| `1dsg.ech` | echo of the run: the periodicity decision of each macro direction and any node it adjusted |
| `1dsg.npz` | the homogenization result, read again by a dehomogenization of the same, unchanged SG |

`opensg --help` lists the options (`opensg --profile <case.yaml>` times each stage of the run). The same run from
Python:

```python
from opensg.sg_homo import msg_homo

r = msg_homo("1dsg.yaml")
print(r["const_law"])        # (8, 8) Reissner-Mindlin stiffness matrix
```

## Tests

```bash
pytest tests/unit -m "not slow"      # unit tests of every module
pytest -m ci tests/solid tests/swiftcomp    # the set the continuous integration runs
pytest -m swiftcomp                  # every case that has a SwiftComp reference
```

The test tiers, the markers and how to add a case are described in [CONTRIBUTING.md](https://github.com/wenbinyugroup/OpenSG/blob/main/CONTRIBUTING.md).

## Documentation

The documentation is online at [wenbinyugroup.github.io/OpenSG/OpenSG_v2_0](https://wenbinyugroup.github.io/OpenSG/OpenSG_v2_0/) (Sphinx sources in `docs/`): installation, getting started, the yaml input, the API
reference and the tutorials made from the test cases. Build it with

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
