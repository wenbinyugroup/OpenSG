# Basics of MSG

Notation: $\epsilon$ is the small parameter and $\varepsilon$ a strain. $\langle\cdot\rangle$ is the average and
$\langle\langle\cdot\rangle\rangle$ the integral over the SG. $C$ is the $6\times6$ material stiffness in Voigt order
11, 22, 33, 23, 13, 12.

## Structure genome and macroscopic model

MSG builds the constitutive law of a macroscopic model out of the original heterogeneous structure (Yu 2025,
Sec. 1.11). The original model is 3-D linear elasticity for an SG of solid elements (Bagla et al. 2026, Sec. 1) and a shell
model of the walls for an SG of shell elements ({doc}`shell`). The SG problem keeps one form for every macroscopic
model, and only $\Gamma_\varepsilon$, $\omega$ and the constraints change with the model (Bagla et al. 2025b, Sec. 4).

The SG is the smallest mathematical building block of the structure. Its dimension follows the heterogeneity and the
macroscopic model (Yu 2025, Sec. 1.11):

- 1-D: a line through the thickness of a laminate, for a plate or a 3-D solid,
- 2-D: a beam cross-section, a plate cell heterogeneous in one in-plane direction, or a fiber composite modeled as a
  3-D solid,
- 3-D: a block or unit cell, for a beam heterogeneous along its span, a plate heterogeneous in both in-plane
  directions, or a 3-D solid.

The fluctuation of the SG follows from the principle of minimum information loss: the energies of the original and
the macroscopic model should differ as little as possible. The variational asymptotic method (VAM) drops the small
terms of that energy, because the SG is much smaller than the wavelength of the macroscopic deformation (Yu 2025,
Secs. 1.11 and 7.3).

## Coordinates and displacement

A beam keeps the macro coordinate $x_1$ along its reference line. A plate keeps $x_1, x_2$, and a 3-D solid all three.
The SG uses the micro coordinates $y_i = x_i/\epsilon$: $y_3$ for a 1-D SG, $y_2, y_3$ for a 2-D SG and all three for
a 3-D SG (Yu 2025, Sec. 7.2).

The displacement inside the SG is that of the macroscopic model plus a fluctuation $\epsilon w_i$. For the 3-D solid

$$
u_i(x, y) = \bar u_i(x) + \epsilon\, w_i(x, y),
$$

and the plate and the beam add the rotations of their reference surface or line (Yu 2025, Sec. 7.2).

## Strain

The local strain $\Gamma = [\Gamma_{11}\ \Gamma_{22}\ \Gamma_{33}\ 2\Gamma_{23}\ 2\Gamma_{13}\ 2\Gamma_{12}]^T$ splits
into a fluctuation part, with $w = [w_1\ w_2\ w_3]^T$, and a macroscopic part. For a prismatic beam, a plate or a 3-D
solid, which carry no initial twist or curvature (Yu 2025, Sec. 7.2),

$$
\Gamma = \Gamma_h w + \Gamma_\varepsilon \bar\varepsilon + \epsilon\, \Gamma_l w .
$$ (eq-strain)

$\bar\varepsilon$ holds the macro strains of the model: 4 for the beam, 6 for the plate and the solid. Each model page
gives its $\bar\varepsilon$ and $\Gamma_\varepsilon$.

$\Gamma_h$ holds the derivatives with respect to $y_i$. For a 3-D SG (Yu 2025, Sec. 7.2)

$$
\Gamma_h =
\begin{bmatrix}
\partial_1 & 0 & 0 \\
0 & \partial_2 & 0 \\
0 & 0 & \partial_3 \\
0 & \partial_3 & \partial_2 \\
\partial_3 & 0 & \partial_1 \\
\partial_2 & \partial_1 & 0
\end{bmatrix},
\qquad \partial_i = \frac{\partial}{\partial y_i} .
$$

A 2-D SG drops the $\partial_1$ terms, and a 1-D SG also drops the $\partial_2$ terms.

Implementation: `sg_gamma._grad_rows` (the $\partial_i$ of the element basis, a 2-D SG in the $y_2, y_3$ slots and a
1-D SG in the $y_3$ slot) and the six rows in `sg_assembly._element_Ke_einsum`.

$\Gamma_l$ has the form of $\Gamma_h$ with $\partial/\partial y_i$ replaced by $\partial/\partial x_i$ for the macro
coordinates that the model keeps: $x_1$ for the beam, $x_1, x_2$ for the plate (Yu 2025, Sec. 7.2). It enters only
the first-order step of the refined models.

Implementation: `sg_gamma._operator_rows`, operator 1 ($\partial/\partial x_1$) and 2 ($\partial/\partial x_2$).

## Constraints

The fluctuation is unique only up to the rigid motions that the macroscopic model already carries. The constraints
make the macroscopic displacement the average displacement of the SG (Yu 2025, Sec. 4.11.3):

$$
\langle w_i \rangle = 0 .
$$

The beam adds a fourth constraint, which defines its twist ({doc}`beam`). When the SG is periodic in a direction, $w$
takes equal values on the matching boundaries ({doc}`constraints`).

## Homogenization

The strain energy density of the macroscopic model is (Yu 2025, Sec. 7.3)

$$
\frac{1}{2\omega} \left\langle\!\left\langle \Gamma^T C\, \Gamma \right\rangle\!\right\rangle .
$$

$\omega$ is the size of the SG along the macro coordinates that the model keeps, and 1 when the SG has none of them,
as for a beam cross-section or a laminate under a plate (Yu 2025, Sec. 7.3).

VAM keeps the leading terms of this energy, and the fluctuation solves the zeroth-order problem (Yu 2025, Sec. 7.3)

$$
\delta \left\langle\!\left\langle \tfrac12 \left(\Gamma_h w + \Gamma_\varepsilon \bar\varepsilon\right)^T C
\left(\Gamma_h w + \Gamma_\varepsilon \bar\varepsilon\right) \right\rangle\!\right\rangle = 0
$$

under the constraints, with $\bar\varepsilon$ held fixed.

## Discretization

Finite elements over the SG mesh give $w = S V$, with the shape functions $S$ and the nodal values $V$. Twice the
strain energy stored in the SG is (Yu 2025, Sec. 7.3)

$$
2U = V^T E\, V + 2 V^T D_{h\varepsilon} \bar\varepsilon + \bar\varepsilon^T D_{\varepsilon\varepsilon} \bar\varepsilon,
$$

with

$$
\begin{aligned}
E &= \left\langle\!\left\langle (\Gamma_h S)^T C\, (\Gamma_h S) \right\rangle\!\right\rangle, \\
D_{h\varepsilon} &= \left\langle\!\left\langle (\Gamma_h S)^T C\, \Gamma_\varepsilon \right\rangle\!\right\rangle, \\
D_{\varepsilon\varepsilon} &= \left\langle\!\left\langle \Gamma_\varepsilon^T C\, \Gamma_\varepsilon
\right\rangle\!\right\rangle .
\end{aligned}
$$

The minimum under the constraints is one linear system with one right-hand side per macro strain:

$$
E\, V_0 = -D_{h\varepsilon}, \qquad V = V_0\, \bar\varepsilon .
$$

$V_0$ is the zeroth-order fluctuation. The refined models add a first-order part $V_1$, driven by the derivatives of
$\bar\varepsilon$ through $\Gamma_l$ ({doc}`beam`, {doc}`plate`).

Implementation: `sg_assembly.solid_system` ($E$, $D_{h\varepsilon}$, $D_{\varepsilon\varepsilon}$), the solve in
`sg_homo.homo_solid`.

## Effective law

Substituting $V$ back gives the effective stiffness of the macroscopic model (Yu 2025, Sec. 7.3):

$$
\bar C = \frac{1}{\omega} \left( D_{\varepsilon\varepsilon} + V_0^T D_{h\varepsilon} \right).
$$ (eq-classical-law)

This is the classical law of every model: the Euler-Bernoulli beam, the Kirchhoff-Love plate and the Cauchy
continuum. An SG with prescribed boundary values ({doc}`constraints`) returns the symmetric part
$\tfrac12(\bar C + \bar C^T)$.

Implementation: `sg_constitutive.classical`.

## Dehomogenization

The macroscopic analysis gives the macro strains $\bar\varepsilon$, or the forces, which the compliance
$\bar C^{-1}$ turns into strains. Then (Yu 2025, Sec. 7.3)

$$
w = S V_0\, \bar\varepsilon, \qquad
\Gamma = \left(\Gamma_h S V_0 + \Gamma_\varepsilon\right) \bar\varepsilon, \qquad
\sigma = C\, \Gamma .
$$

The refined models add $V_1$ and the derivatives of $\bar\varepsilon$ ({doc}`beam`).

Implementation: `sg_dehom.dehom_solid`.

## Solid elements

The SG of `msg: solid` is meshed with Lagrange elements: lines of 2 to 5 nodes, triangles of 3 and 6 nodes,
quadrilaterals of 4 and 9 nodes, tetrahedra of 4 and 10 nodes and hexahedra of 8 nodes. The material stiffness of
each element is turned from the material axes to the SG axes, first by the ply angle about $y_3$, then by the
element frame (Yu 2025, Sec. 3.3.6).

Implementation: `sg_elements.ELEMENTS`, `sg_utilities.rotate_C`, `sg_utilities.rotate_C_with_matrix`.

## References

- Bagla, A., Ballard, M. K., and Yu, W. (2026). Multiscale modeling of composites with AI/ML framework using JAX. In
  *Proceedings of the ASME 2026 Aerospace Structures, Structural Dynamics, and Materials Conference (SSDM2026)*,
  Long Beach, CA, Paper SSDM2026-183233. <https://doi.org/10.1115/SSDM2026-183233>
- Bagla, A., Camarena, E., and Yu, W. (2025b). Timoshenko beam modeling of realistic wind turbine blades using
  mechanics of structure genome. In *Proceedings of the ASME 2025 International Mechanical Engineering Congress and
  Exposition (IMECE2025)*, Memphis, TN, Paper IMECE2025-167634. <https://doi.org/10.1115/IMECE2025-167634>
- Yu, W. (2025). *Multiscale structural mechanics: Top-down modeling of composite structures using mechanics of
  structure genome*. John Wiley & Sons, Hoboken, NJ. <https://doi.org/10.1002/9781119092704>
