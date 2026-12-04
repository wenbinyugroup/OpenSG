# Unsymmetric [0/90] laminate: thermal stress resultants and free thermal curvature of the plate model

A two-ply cross-ply T300/914C laminate homogenized to the Kirchhoff-Love plate (`n_model: 2`, `refined: 0`). With
`cte` on its materials the plate model adds the thermal stress resultants per unit temperature change and the free
thermal strains and curvatures. The laminate is unsymmetric, so a uniform temperature change curves the plate,
with kappa11T = -kappa22T and no twist.

| file | what |
|---|---|
| `crossply_0_90_thermal.yaml` | the 1-D SG through the thickness: 0 deg ply y3 from -0.125 to 0 mm, 90 deg ply from 0 to 0.125 mm, one 5-node line element per ply |

Inputs (SI: Pa, m, CTE per K), T300/914C lamina, transversely isotropic about the fibre axis 1:
E1 138 GPa, E2 = E3 11 GPa, G12 = G13 5.5 GPa, G23 = E2 / (2 (1 + nu23)), nu12 = nu13 0.28, nu23 0.4,
CTE [-1.0e-6, 26e-6, 26e-6], density 1580 kg/m^3. These are the inputs of the OpenSG-AI study cte_msg/benchmark_swiftcomp
(case R05, the same laminate as [0/0/90/90]). The 90 deg ply is the same material with `angle: 90.0`.

## Running

```bash
opensg crossply_0_90_thermal.yaml
```

It writes `crossply_0_90_thermal.out` and the mesh picture. About 1 s on one CPU.

## Expected numbers

Classical plate stiffness (order N11 N22 N12 M11 M22 M12 against e11 e22 2e12 k11 k22 2k12), the entries above
round-off:

| | A11 = A22 | A12 | A66 | B11 = -B22 | D11 = D22 | D12 | D66 |
|---|---|---|---|---|---|---|---|
| value | 1.8742125e7 N/m | 7.7484220e5 N/m | 1.3750000e6 N/m | -9.9842694e2 N | 9.7615233e-2 N m | 4.0356365e-3 N m | 7.1614583e-3 N m |

The Effective Thermal Stress Resultants per Unit Temperature Change:

| N11T | N22T | N12T | M11T | M22T | M12T |
|---|---|---|---|---|---|
| 2.8301866e1 N/(m K) | 2.8301866e1 N/(m K) | 0 | 2.6795578e-3 N/K | -2.6795578e-3 N/K | 0 |

The Effective Thermal Strains per Unit Temperature Change:

| alpha11 | alpha22 | 2alpha12 | kappa11T | kappa22T | 2kappa12T |
|---|---|---|---|---|---|
| 6.4178478e-6 1/K | 6.4178478e-6 1/K | 0 | 9.7107814e-2 1/(m K) | -9.7107814e-2 1/(m K) | 0 |

N12T, M12T and the twist terms print at round-off (1e-15 and below).

## Independent check: lamination theory

With the plane-stress reduced stiffness Q of each ply in the plate axes and its in-plane CTE a:

    A, B, D = sum over plies of Q (z_t - z_b), Q (z_t^2 - z_b^2) / 2, Q (z_t^3 - z_b^3) / 3
    NT = sum Q a (z_t - z_b),   MT = sum Q a (z_t^2 - z_b^2) / 2
    (alpha, kappaT) = ABD^-1 (NT, MT), with ABD = [[A, B], [B, D]]

Against the `.out`: A to 1.6e-8, B to 4.9e-9, D to 2.0e-9 of each block's largest entry, NT to 5.5e-9, MT to 2.0e-9,
the free strains to 7.0e-9 and the free curvatures to 2.6e-9 (the `.out` prints 8 digits). A Kirchhoff-Love plate
from a 1-D SG is exact against lamination theory once the elements are quadratic or higher.

Sign: OpenSG prints NT and MT as the integrals above (positive N11T here). SwiftComp prints the plate thermal
resultants with the opposite sign.
