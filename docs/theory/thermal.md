# Thermal expansion and heat conduction

Notation: $\varepsilon$ is a strain, $\Delta T$ the temperature change and $\langle\langle\cdot\rangle\rangle$ the
integral over the SG. The SG problem is that of {doc}`basics`.

## Thermal expansion

With a temperature change the material law is $\sigma = C(\Gamma - \alpha\,\Delta T)$, with the expansion column
$\alpha = [\alpha_{11}\ \alpha_{22}\ \alpha_{33}\ 2\alpha_{23}\ 2\alpha_{13}\ 2\alpha_{12}]^T$ turned to the SG axes
as the stiffness is (Yu 2025, Sec. 3.3.6). The free thermal strain enters the SG energy next to
$\Gamma_\varepsilon\bar\varepsilon$ and adds one column to the zeroth-order solve:

$$
D_{h\alpha} = \left\langle\!\left\langle (\Gamma_h S)^T C\, \alpha \right\rangle\!\right\rangle, \qquad
D_{\varepsilon\alpha} = \left\langle\!\left\langle \Gamma_\varepsilon^T C\, \alpha \right\rangle\!\right\rangle,
\qquad E\, V_\alpha = -D_{h\alpha} .
$$

The thermal stress resultants per unit temperature change are

$$
\beta = \frac{1}{\omega}\left( D_{\varepsilon\alpha} + D_{h\varepsilon}^T V_\alpha \right),
$$

and the reciprocal form $D_{\varepsilon\alpha} + V_0^T D_{h\alpha}$ gives the same $\beta$ to round-off, a check that
OpenSG reports.

| model | output |
|---|---|
| 3-D solid | $\beta$ and the effective expansion $\bar C^{-1}\beta$ |
| plate | the thermal resultants $N^T$, $M^T$ per unit temperature (Yu 2025, Sec. 5.4.5) and the thermal strains $\bar C^{-1}\beta$, with zero shear entries for Reissner-Mindlin |
| beam | $F_1^T, M_1^T, M_2^T, M_3^T$ and the thermal strains, with zero shear entries for Timoshenko |

Implementation: `sg_assembly.thermal_columns`, `sg_constitutive.thermal_entries`,
`sg_constitutive.thermal_reciprocity`.

## Heat conduction

For the 3-D solid model the effective conductivity follows from the same variational structure, with a scalar
temperature fluctuation $\theta = S V$ in place of $w$, the gradient $\nabla$ in place of $\Gamma_h$, the macro
temperature gradient $\bar g$ in place of $\bar\varepsilon$ and the conductivity $k$ in place of $C$:

$$
E_\theta = \left\langle\!\left\langle (\nabla S)^T k\, \nabla S \right\rangle\!\right\rangle, \quad
D_{hg} = \left\langle\!\left\langle (\nabla S)^T k \right\rangle\!\right\rangle, \quad
D_{gg} = \left\langle\!\left\langle k \right\rangle\!\right\rangle,
$$

$$
E_\theta V = -D_{hg}, \qquad \bar k = \frac{1}{\omega}\left( D_{gg} + V^T D_{hg} \right),
$$

with $\langle\theta\rangle = 0$ as the one constraint and $k$ turned to the SG axes as $M^T k M$ by the rotation $M$
of the element.

Implementation: `sg_assembly.conduction_system`, `sg_constitutive.conductivity_law`.

## Dehomogenization

A temperature change adds $V_\alpha\,\Delta T$ to the fluctuation and $-C\alpha\,\Delta T$ to the stress. A macro
temperature gradient gives the local gradient and the heat flux.

Implementation: `sg_dehom.temperature_fluctuations`.

## References

- Yu, W. (2025). *Multiscale structural mechanics: Top-down modeling of composite structures using mechanics of
  structure genome*. John Wiley & Sons, Hoboken, NJ. <https://doi.org/10.1002/9781119092704>
