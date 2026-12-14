# Getting started

## One SG, one command

An SG is one yaml file: the nodes, the elements, the materials and the macro model. The example below is the
prismatic beam test case `tests/dehom/beam_prism_quad4_r0/beam_prism_quad4_r0.yaml`: a 2D cross-section SG of
8 four-node quadrilaterals of one isotropic material, homogenized to the Euler-Bernoulli beam, with one load case
for dehomogenization.

```yaml
n_model: 1      # 1 = beam, 2 = plate, 3 = solid
refined: 0      # 0 = classical, 1 = refined (Timoshenko beam, Reissner-Mindlin plate)
msg: solid      # SG meshed with solid elements
nodes:
- [...]         # one row per node
cells:
- [...]         # one row per element, 0-based node numbers in gmsh order
mat_id: [1, 1, 1, 1, 1, 1, 1, 1]
materials:
  1:
    type: 0
    E: 70000000000.0
    nu: 0.3
    density: 2700.0
dehom:
  cases:
  - case: 1
    kind: force
    values: [1000.0, 10.0, 20.0, 30.0]
```

Every key is listed in {doc}`reference/input`. Run it with

```console
$ opensg beam_prism_quad4_r0.yaml
==============================================================================
                                    OpenSG
------------------------------------------------------------------------------
  OpenSG  is  a  multiscale  modeling  code  for  composite  structures  and
  materials,  developed by the Multiscale Structural Mechanics Laboratory at
  Purdue University. From a Structure Genome (SG) meshed with solid elements
  (1D,  2D  or  3D)  or  shell  elements  (line or surface), it computes the
  constitutive  law of a beam, plate or solid model (homogenization) and the
  local  strain  and stress fields in the SG (dehomogenization). The code is
  built on the FEMx backend (AFRL) using JAX.

  Open source under the Apache License 2.0: free to use, modify and share.
==============================================================================
 Homogenization computed
 Time taken: 0.01 sec
 Output: beam_prism_quad4_r0.out
```

The constitutive law is in the .out file. The times shown are those of a second call in one Python session (`opensg.run`) on a shared server: the first call of a session also loads and compiles the JAX kernels, about 2 s for this SG. The axial
stiffness 2.8e8 N is E A = 70 GPa x 0.004 m^2.

The local strain and stress under the load cases of the `dehom` block come from a second command, `D`:

```console
$ opensg beam_prism_quad4_r0.yaml D
 =====================================================================
  ...
 =====================================================================
 Dehomogenization computed
 Time taken: 0.01 sec
```

It reads the homogenization the first command saved (`beam_prism_quad4_r0.npz`), so a new load case needs no new
homogenization. The fields are in `beam_prism_quad4_r0_dehom.txt`.

## Three commands

| command | step | files |
|---|---|---|
| `opensg case.yaml` | homogenization: the constitutive law (and the nonlinear beam when the yaml has a `nonlinear` block) | `<base>.out`, `<base>.ech`, `<base>.npz` |
| `opensg case.yaml D` | dehomogenization: local strain and stress under the load cases of the `dehom` block | `<base>_dehom.txt`, VTU files with `vtu: true` |
| `opensg case.yaml F` | failure analysis of the `failure` block: failure index and strength ratio of its load cases, the first-failure loads, the failure envelope | `<base>_failure.txt`, `<base>_strength.txt`, `<base>_envelope.txt` |

`D` and `F` use the saved homogenization while the SG part of the yaml is unchanged, else they homogenize first.
`opensg <folder>` homogenizes every SG yaml of a folder. The failure analysis is shown in the
{doc}`failure tutorial <tutorials/failure>`.

## The files a run writes

Every file goes next to the yaml and takes its base name.

| file | written when | holds |
|---|---|---|
| `<base>.out` | always | the constitutive law, its inverse, the thermal and mass blocks, the run time |
| `<base>.ech` | always | the periodicity decision of every macro direction and every node the check moved or could not tie |
| `<base>.npz` | always | the saved homogenization that `D` and `F` read |
| `<base>_nonlinear.txt` | the yaml has a `nonlinear` block | the nonlinear classical beam: resultants, tangent law, Newton history |
| `<base>_dehom.txt` | `opensg case.yaml D` | strain and stress at every integration point, per load case |
| `<base>_failure.txt` | `opensg case.yaml F` | failure index and strength ratio per element and load case, the critical element |
| `<base>_strength.txt` | `F`, with `strengths` in the failure block | the first-failure load along each macro direction, positive and negative |
| `<base>_envelope.txt` | `F`, with `envelope` in the failure block | the failure envelope in one plane of two macro loads |

The layout of each file is in {doc}`reference/output`.

## What the command does

`opensg case.yaml [D | F]` calls `sg_main.run(case.yaml, mode)` (`src/opensg/sg_main.py`):

- `opensg case.yaml`: `sg_homo.msg_homo`, the constitutive law. It dispatches on `msg` to `homo_solid` or
  `homo_shell`. Then `sg_nonlinear.msg_nonlinear` when the yaml has a top-level `nonlinear:` block.
- `opensg case.yaml D`: `sg_dehom.msg_dehom` under the load cases of the `dehom:` block.
- `opensg case.yaml F`: `sg_failure.msg_failure` with the criterion and load cases of the `failure:` block.

`opensg --profile case.yaml` runs the same steps timed: the first call, three steady calls, the time of every
pipeline stage and a cProfile table of the OpenSG functions (`sg_utilities.profile`, `sg_main._function_table`).
Without `--profile` the stage markers cost nothing.

## From Python

The same run from a script or a Jupyter notebook:

```python
import opensg

result = opensg.msg_homo("beam_prism_quad4_r0.yaml")   # homogenization, writes no file
const_law = result.const_law                           # constitutive law (4x4 Euler-Bernoulli for this SG)
print(const_law)

opensg.run("beam_prism_quad4_r0.yaml")                 # the same step and files as the opensg command
print(open("beam_prism_quad4_r0.out").read())

fields = opensg.msg_dehom("beam_prism_quad4_r0.yaml", homo=result)   # local strain and stress (yaml with a dehom block)
```

`opensg.run(path, mode="D")` and `opensg.run(path, mode="F")` are the `D` and `F` commands. The other functions
are `opensg.msg_failure` (failure criteria), `opensg.msg_batch` (every yaml of a folder, in
parallel) and `opensg.read_sg` (the SG as an object). The result keys and every argument are in the
{doc}`Python API <api>`.
