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
Euler-Bernoulli Beam Stiffness Matrix  [eps11 kappa1 kappa2 kappa3]:
[[ 2.80000000e+08  0.00000000e+00 -1.11758709e-11 -7.30156898e-10]
 [ 0.00000000e+00  4.61879092e+04  0.00000000e+00  0.00000000e+00]
 [-1.93715096e-10  0.00000000e+00  3.89688177e+04  1.63912773e-11]
 [-7.74860382e-10  0.00000000e+00  1.32247806e-11  2.35408630e+05]]
Homogenization stored in beam_prism_quad4_r0.out
Time taken: 1.21 sec
Dehomogenization of 1 load case stored in beam_prism_quad4_r0_dehom.txt
```

The screen lines and the files above are those of the run in `work/DOC1/runs/getting_started` of the rebuild
records ({ref}`rebuild records <ref-rebuild-records>`), made by `work/DOC1/py/run_getting_started.sh`. The time is
one run on the shared MSG server, not a benchmark. The axial stiffness 2.8e8 N is E A = 70 GPa x 0.004 m^2.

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
Without `--profile` the stage markers cost nothing (`sg_utilities.stage`, SPEC UPDATE 36).

## From Python

```python
import struct
assert struct.calcsize("P") == 8
from opensg.sg_homo import msg_homo

r = msg_homo("beam_prism_quad4_r0.yaml")
r["const_law"]      # (4, 4) Euler-Bernoulli law, same units as the yaml
r["V0"]             # classical fluctuation columns, one per macro strain
r["periodicity"]    # the decision of every macro direction (the .ech content)
```

The keys of the result are listed in {doc}`api` under `msg_homo`.
