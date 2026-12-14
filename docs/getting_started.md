# Getting started

## One SG, one command

An SG is one yaml file: the nodes, the elements, the materials and the macro model. The example below is the
prismatic beam test case `tests/dehom/beam_prism_quad4_r0/beam_prism_quad4_r0.yaml`: a 2-D cross-section SG of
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
 =====================================================================
  OpenSG: multiscale modeling code of composite structures and materials,
  developed by the Multiscale Structural Mechanics Laboratory at Purdue University.
  It computes the constitutive law of a beam, plate or solid model from a
  Structure Genome (homogenization) and the local fields in it (dehomogenization).
  Open source under the Apache License 2.0: free to use, modify and share.
 =====================================================================
 Homogenization computed
 Time taken: 1.96 sec
 Output: beam_prism_quad4_r0.out
 Dehomogenization computed
 Time taken: 0.19 sec
 Output: beam_prism_quad4_r0_dehom.txt
```

The screen names each step, its time and the files it wrote next to the yaml. The constitutive law is in the .out file. The time is
one run on a shared server, not a benchmark. The axial stiffness 2.8e8 N is E A = 70 GPa x 0.004 m^2.

## The files a run writes

Every file goes next to the yaml and takes its base name.

| file | written when | holds |
|---|---|---|
| `<base>.out` | always | the constitutive law, its inverse, the thermal and mass blocks, the run time |
| `<base>.ech` | always | the periodicity decision of every macro direction and every node the check moved or could not tie |
| `<base>_dehom.txt` | the yaml has a `dehom` block | strain and stress at every integration point, per load case |
| `<base>_nonlinear.txt` | the yaml has a `nonlinear` block | the nonlinear classical beam: resultants, tangent law, Newton history |

The layout of each file is in {doc}`reference/output`.

## What the command does

`opensg case.yaml` calls `sg_main.run`, which runs, in this order (`src/opensg/sg_main.py`):

1. `sg_homo.msg_homo(case.yaml)`: the constitutive law, always. It dispatches on `msg` to `homo_solid` or
   `homo_shell`.
2. `sg_dehom.msg_dehom`, when the yaml has a top-level `dehom:` block, on the law of step 1 kept in memory.
3. `sg_nonlinear.msg_nonlinear`, when the yaml has a top-level `nonlinear:` block.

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

opensg.run("beam_prism_quad4_r0.yaml")                 # the same steps and files as the opensg command
print(open("beam_prism_quad4_r0.out").read())

fields = opensg.msg_dehom("beam_prism_quad4_r0.yaml", homo=result)   # local strain and stress (yaml with a dehom block)
```

The other functions are `opensg.msg_failure` (failure criteria), `opensg.msg_batch` (every yaml of a folder, in
parallel) and `opensg.read_sg` (the SG as an object). The result keys and every argument are in the
{doc}`Python API <api>`.
