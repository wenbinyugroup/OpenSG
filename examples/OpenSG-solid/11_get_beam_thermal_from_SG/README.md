# Bimetal strip: thermal stress resultants and free thermal curvature of the beam model

A thermostat bimetal strip, 10 mm wide and 1 mm thick, homogenized to the Euler-Bernoulli beam (`n_model: 1`,
`refined: 0`). With `cte` on its materials the beam model adds the thermal stress resultants F1T M1T M2T M3T per
unit temperature change and the free thermal strain and curvatures. The two layers expand differently, so a
uniform temperature change bends the strip about y2.

| file | what |
|---|---|
| `bimetal_strip_thermal.yaml` | the 2-D cross-section, origin at the centre: Invar 36 for y3 from -0.5 to 0 mm, cartridge brass from 0 to 0.5 mm, 20 x 4 quad4 elements |

Inputs (SI: Pa, m, CTE per K):

| material | E | nu | cte | density |
|---|---|---|---|---|
| Invar 36 | 141 GPa | 0 | 1.3e-6 | 8050 |
| cartridge brass | 110 GPa | 0 | 19.9e-6 | 8530 |

E, CTE and density are the handbook values used in the OpenSG-AI study cte_msg/benchmark_swiftcomp (case R10). The
Poisson ratios are set to 0 on purpose: then the axial stress is E (e11 - a dT) in each layer and the closed form
below is exact. With the real Poisson ratios (0.26, 0.375) the transverse mismatch adds 2.8 % to F1T and 2.2 % to
M2T (the benchmark case R10).

## Running

```bash
opensg bimetal_strip_thermal.yaml
```

It writes `bimetal_strip_thermal.out` (the 4x4 stiffness and compliance, the 6x6 mass matrix and the thermal blocks)
and the mesh picture. About 2 s on one CPU.

## Expected numbers

Euler-Bernoulli stiffness (order e11 k1 k2 k3), the entries above round-off:

| K11 = EA | K13 | K22 = GJ | K33 = EI2 | K44 = EI3 |
|---|---|---|---|---|
| 1.2550000e6 N | -3.8750000e1 N m | 1.9530183e-1 N m^2 | 1.0458333e-1 N m^2 | 1.0458333e1 N m^2 |

The Effective Thermal Stress Resultants per Unit Temperature Change:

| F1T | M1T | M2T | M3T |
|---|---|---|---|
| 1.1861500e1 N/K | 0 | 2.5071250e-3 N m/K | 0 (-9e-18) |

The Effective Thermal Strains per Unit Temperature Change:

| alpha11 | kappa1T | kappa2T | kappa3T |
|---|---|---|---|
| 1.0309525e-5 1/K | 0 | 2.7792374e-2 1/(m K) | 0 (-8e-19) |

Mass per unit length 8.29e-2 kg/m, with its centre 7.24e-6 m above the origin (M15 / M11).

## Independent check: the closed form for zero Poisson ratios

Per layer i of width b, modulus E_i, CTE a_i, between y3 = z_b and z_t:

    EA  = sum E_i b (z_t - z_b)             K13 = sum E_i b (z_t^2 - z_b^2) / 2
    EI2 = sum E_i b (z_t^3 - z_b^3) / 3     EI3 = sum E_i (z_t - z_b) b^3 / 12
    F1T = sum E_i a_i b (z_t - z_b)         M2T = sum E_i a_i b (z_t^2 - z_b^2) / 2
    (alpha11, kappa2T) = [[EA, K13], [K13, EI2]]^-1 (F1T, M2T)

EA = 1.255e6, K13 = -38.75, EI2 = 0.104583333, EI3 = 10.4583333, F1T = 11.8615, M2T = 2.507125e-3,
alpha11 = 1.03095255e-5, kappa2T = 2.77923740e-2. The `.out` agrees to 4.8e-8 or better on every one (EA, K13, F1T
and M2T in every printed digit). GJ has no closed form for this section and is not checked.

Sign: OpenSG prints F1T and M2T as the integrals above. SwiftComp prints the beam thermal resultants with the
opposite sign.
