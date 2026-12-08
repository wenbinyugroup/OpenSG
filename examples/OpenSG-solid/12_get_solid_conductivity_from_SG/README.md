# T700S/epoxy yarn: the effective thermal conductivity of the solid model

The yarn of Liu, Peng and Yu (2021): T700S carbon fibres in epoxy, hexagonal packing, fibre volume fraction 0.6.
With the key `conductivity` on every material the solid model (`n_model: 3`) solves the steady heat conduction
problem of the SG after the elastic one and prints the effective 3x3 conductivity.

X. Liu, B. Peng, W. Yu, "Multiscale modeling of the effective thermal conductivity of 2D woven composites by
mechanics of structure genome and neural networks", International Journal of Heat and Mass Transfer 179 (2021)
121673.

| file | what |
|---|---|
| `yarn_t700s_epoxy_conductivity.yaml` | the periodic 2-D SG of 1 x sqrt(3): one fibre in the middle and a quarter fibre at each corner, fibre radius 0.40669235, 5371 nodes, 10460 linear triangles (gmsh, periodic node pairs on opposite sides), built fibre area fraction 0.59975907, one global-frame `orientation` row per element |

Inputs (W/(m K), material axes, the fibre along y1, out of the mesh plane), from the paper:

| material | conductivity |
|---|---|
| T700S fibre | [10.2, 1.256, 1.256] (k1 along the fibre, k2 = k3 across) |
| epoxy | 0.18 (isotropic) |

`conductivity` takes one number (isotropic), three (the normal values in the material axes) or six
(`[k11, k22, k33, k23, k13, k12]`, tensor components), in the units the user chooses. It rotates with the ply angle
and the element frame as the CTE does. Every material must give it. A yaml without `conductivity` gives the same
`.out` as before.

The solid model needs elastic constants too. They are stated inputs here (the fibre: the transversely isotropic
lamina E 140, 10, 10 GPa, G 7, 7, 3.36 GPa, nu 0.3, 0.3, 0.49. The epoxy: E 3.5 GPa, nu 0.35). The conductivity does
not depend on them, and the elastic law in the `.out` is not a property of this yarn.

## Running

```bash
opensg yarn_t700s_epoxy_conductivity.yaml
```

It writes `yarn_t700s_epoxy_conductivity.out` and the mesh picture. About 4 s on one CPU (elastic and conduction
solves together).

## Expected numbers

The Effective Thermal Conductivity (W/(m K), SG axes):

|  | 1 | 2 | 3 |
|---|---|---|---|
| 1 | 6.1895859 | 0 | 0 |
| 2 | 0 | 0.47505330 | 2.8014420e-7 |
| 3 | 0 | 2.8014420e-7 | 0.47505361 |

k23 is mesh noise (6e-7 of k22), and k22 = k33 to 6.5e-7 relative, as hexagonal packing makes the transverse plane
isotropic.

## Independent checks

| check | result |
|---|---|
| k11, the exact parallel rule at the built fibre fraction: vf k1f + (1 - vf) km = 6.1895859 | to 3.0e-9 |
| k22, k33 between the Hashin-Shtrikman bounds of a transversely isotropic two-phase composite at the built fraction (0.4738341 and 0.6764534) | 0.4750533, just above the lower bound, as for a hexagonal array of the better conductor |
| mesh convergence: the same SG at half the element size (40780 triangles, built fraction 0.59993976) | k22 0.47509544, a change of 8.9e-5, k11 6.1913964 (the parallel rule at that fraction) |
| the paper (its 840-element SwiftComp run): k11 6.157, k22 = k33 0.473 | k22 +0.43 %, k11 +0.53 % |

The paper's k11 is below the exact parallel value at Vf 0.6 (6.192). The parallel rule gives 6.157 at a fibre
fraction of 0.5965, so the paper's coarser mesh most likely held less fibre than 0.6. That is an inference from the
numbers, the paper does not state its built fraction.
