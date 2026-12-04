# UD glass/epoxy: the effective coefficients of thermal expansion of the solid model

A unidirectional glass/epoxy at fibre volume fraction 0.5, square packing, homogenized to the 3-D solid
(`n_model: 3`). Each material block carries the key `cte`, and the `.out` then holds the six effective CTEs after
the engineering constants.

| file | what |
|---|---|
| `ud_glass_epoxy_cte.yaml` | the periodic 2-D SG of size 1 x 1: 550 nodes, 1018 linear triangles (gmsh), fibre radius 0.39894228, one global-frame `orientation` row per element |

Inputs (SI: Pa, m, CTE per K, the fibre along y1, out of the mesh plane):

| material | E | nu | cte |
|---|---|---|---|
| glass fibre | 73 GPa | 0.22 | 5.0e-6 |
| epoxy matrix | 3.5 GPa | 0.35 | 60e-6 |

`cte` takes one number (isotropic), three (the normal values in the material axes) or six
(`[a11, a22, a33, 2a23, 2a13, 2a12]`), per degree of temperature. Every material of the SG must give it. A yaml
without `cte` gives the same `.out` as before, with no CTE block.

## Running

```bash
opensg ud_glass_epoxy_cte.yaml
```

It writes `ud_glass_epoxy_cte.out` and the mesh picture `ud_glass_epoxy_cte_mesh.png` next to the yaml. About 2 s
on one CPU.

## Expected numbers

Engineering constants (axis 1 = fibre):

| E1 | E2 | E3 | G12 | G13 | G23 | nu12 | nu13 | nu23 |
|---|---|---|---|---|---|---|---|---|
| 3.8182718e10 | 1.1340398e10 | 1.1339808e10 | 3.5581866e9 | 3.5582440e9 | 2.7033860e9 | 0.27675209 | 0.27675760 | 0.32183606 |

The Effective Coefficients of Thermal Expansion (per K, SG axes):

| alpha11 | alpha22 | alpha33 | 2alpha23 | 2alpha13 | 2alpha12 |
|---|---|---|---|---|---|
| 7.8346624e-6 | 3.6629673e-5 | 3.6632807e-5 | -2.2096967e-9 | 0 | 0 |

alpha11 sits close to the glass value because the stiff fibre holds the epoxy back along y1. Across the fibre the
epoxy dominates. 2alpha23 is mesh noise, four orders below alpha22, as C24 is against C22.

## Independent check

For two isotropic phases the effective CTE follows from the effective stiffness alone (the exact two-phase relation
of Levin):

    beta = (C - C2) (C1 - C2)^-1 C1 a1 + (C - C1) (C2 - C1)^-1 C2 a2,    alpha = C^-1 beta

with C the effective 6x6 of the `.out`, C1 and C2 the phase stiffnesses and a1, a2 the phase CTEs. It gives the six
CTEs of the `.out` to 3.4e-8 of the largest CTE (the `.out` prints 8 digits). The same numbers come out of the
OpenSG-AI skill example "UD glass/epoxy CTE" (opensg-solid-3d, example 04), which runs this mesh through its own
writer.
