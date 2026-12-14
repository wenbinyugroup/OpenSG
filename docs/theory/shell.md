# Shell walls (`msg: shell`)

Notation: $\varepsilon$ is a strain and $\langle\langle\cdot\rangle\rangle$ the integral over the SG. $(a_1, a_2, n)$
is the frame of a wall point, $\nabla_1, \nabla_2$ the derivatives along $a_1, a_2$, and $e_1$ the macro axis $x_1$.

## SG of shell walls

A thin-walled structure can be modeled by its walls instead of their thickness. The SG is meshed on the reference
surface of the walls, and the original model is a Reissner-Mindlin shell model of each wall, as in the thin-walled MSG
model of Deo and Yu (2020) and its Reissner-Mindlin form (Bagla et al. 2025a). The Timoshenko modeling of shell
structures follows Bagla et al. (2024).

| SG | elements | macroscopic model |
|---|---|---|
| cross-section contour | lines of 3 to 5 nodes | beam ($4\times4$, $6\times6$), 3D solid |
| segment or cell surface | triangles of 3 and 6 nodes, quadrilaterals of 4, 8 and 9 nodes | beam (periodic or aperiodic segment), 3D solid |

A line element is treated as a strip of the wall along $x_1$. The wall elements are those of {doc}`mitc`.

## Fluctuations and wall strains

Each node carries six fluctuations, $w_s = [w_1\ w_2\ w_3\ \omega_1\ \omega_2\ \omega_3]^T$: three displacements and
three rotations (here $\omega_i$ are rotations, not the SG size $\omega$). The wall strains are the six plate strains
and the two transverse shear strains (Bagla et al. 2025a):

$$
\Gamma_s = [e_{11}\ e_{22}\ 2e_{12}\ K_{11}\ K_{22}\ K_{12}+K_{21}\ 2\gamma_{13}\ 2\gamma_{23}]^T
= \Gamma_h w_s + \Gamma_\varepsilon \bar\varepsilon + \Gamma_l w_s' .
$$

## Wall law and reference surface

The layup of each wall is a 1D SG through its thickness. Its Reissner-Mindlin homogenization ({doc}`plate`) gives the
$8\times8$ wall law $\mathrm{blkdiag}(\bar C, G)$: the $A$, $B$ and $D$ blocks and the shear block $G$ of Yu et al.
(2003).

The yaml key `reference` places the mesh surface in the wall thickness $h$: the layup coordinate runs from
$-\mathrm{ref}\,h$ at the outer mold line (OML) to $(1-\mathrm{ref})\,h$ at the inner mold line (IML). `reference: 0`
(the default) puts the mesh on the OML, 0.5 on the mid-surface and 1 on the IML.

Implementation: `sg_homo.homo_shell`, `sg_utilities.layup_sg`, `sg_assembly.shell_C_ess`.

## Operators

$\Gamma_h$ takes the derivatives along the wall. With $w = [w_1\ w_2\ w_3]^T$ and $\theta = [\omega_1\ \omega_2\
\omega_3]^T$ the two vector parts of $w_s$:

$$
\begin{aligned}
e_{11} &= \nabla_1 (a_1\cdot w), &
K_{11} &= \nabla_1 (a_2\cdot\theta), &
2\gamma_{13} &= \nabla_1 (n\cdot w) + a_2\cdot\theta, \\
e_{22} &= \nabla_2 (a_2\cdot w), &
K_{22} &= -\nabla_2 (a_1\cdot\theta), &
2\gamma_{23} &= \nabla_2 (n\cdot w) - a_1\cdot\theta, \\
2e_{12} &= \nabla_2 (a_1\cdot w) + \nabla_1 (a_2\cdot w), &
K_{12}+K_{21} &= \nabla_2 (a_2\cdot\theta) - \nabla_1 (a_1\cdot\theta) . &&
\end{aligned}
$$

Implementation: `sg_gamma._shell_op_rows` (operator "h"), with the tying of {doc}`mitc` in `sg_gamma._shell_B`.

$\Gamma_l$ has the same rows with $\nabla_\alpha$ replaced by $(a_\alpha\cdot e_1)\,\partial/\partial x_1$ and the
rotation terms without a derivative dropped (beam model only).

Implementation: `sg_gamma._shell_op_rows` (operator "1").

$\Gamma_\varepsilon$ projects the macro strains on the wall. For the 3D solid, with $\bar\varepsilon$ written as the
symmetric strain tensor, the macro displacement carries no rotation of the wall normal:

$$
e_{\alpha\beta} = a_\alpha^T \bar\varepsilon\, a_\beta, \qquad K_{\alpha\beta} = 0, \qquad
2\gamma_{\alpha3} = n^T \bar\varepsilon\, a_\alpha .
$$

For the beam, with $\bar\varepsilon = [\gamma_{11}\ \kappa_1\ \kappa_2\ \kappa_3]^T$, $\kappa = [\kappa_1\ \kappa_2\
\kappa_3]^T$, the axial strain $\varepsilon_1 = \gamma_{11} + x_3\kappa_2 - x_2\kappa_3$ at the point
$(x_2, x_3)$ and $r(v) = x_2 v_3 - x_3 v_2$ for a vector $v$:

$$
\begin{aligned}
e_{\alpha\beta} &= (a_\alpha\cdot e_1)(a_\beta\cdot e_1)\,\varepsilon_1
  + \tfrac12\left[(a_\alpha\cdot e_1)\, r(a_\beta) + (a_\beta\cdot e_1)\, r(a_\alpha)\right]\kappa_1, \\
K_{11} &= (a_1\cdot e_1)(a_2\cdot\kappa), \qquad K_{22} = -(a_2\cdot e_1)(a_1\cdot\kappa), \\
K_{12}+K_{21} &= (a_2\cdot e_1)(a_2\cdot\kappa) - (a_1\cdot e_1)(a_1\cdot\kappa), \\
2\gamma_{\alpha3} &= (a_\alpha\cdot e_1)\left[ n_1\,\varepsilon_1 + r(n)\,\kappa_1 \right],
\end{aligned}
$$

with the factor 2 on $e_{12}$ as in $\Gamma_s$.

Implementation: `sg_gamma._shell_macro_rows`.

## Drilling rows

The Reissner-Mindlin wall has no stiffness for the rotation $n\cdot\theta$ about its normal. In the shell model of Yu
and Hodges (2004) this rotation is not an independent variable. OpenSG ties it to the in-plane rotation of the wall by
Lagrange rows, one per node $a$ of a surface element:

$$
\int_e \phi_a \left[ n\cdot\theta - \tfrac12\left(\nabla_1 (a_2\cdot w) - \nabla_2 (a_1\cdot w)\right)\right] dA = 0 .
$$

A line element of $n_l$ nodes has $n_l - 1$ rows weighted by the Legendre polynomials $P_0, \dots, P_{n_l-2}$ of the
contour coordinate. In the beam model the macro and $x_1$-derivative parts of the same expression enter the rows too.

Implementation: `sg_constraints.shell_constraint_rows`.

## Wall junctions

With the mesh on the OML the walls are not centered on the nodes, so where walls meet their mid-surfaces do not meet
at one point. At a kink, a thickness step or a web joint of a line-element SG, each wall end gets its own node on its
mid-surface, tied to the shared node by a rigid link with the offset $r$:

$$
w_{\mathrm{end}} = w_{\mathrm{shared}} + \theta_{\mathrm{shared}}\times r, \qquad
\theta_{\mathrm{end}} = \theta_{\mathrm{shared}} .
$$

The shear flow then passes from mid-surface to mid-surface.

Implementation: `sg_mesh.line_junctions`, `sg_constraints.rigid_link_rows`.

## Homogenization

The SG problem of {doc}`basics` holds with $w_s$, $\Gamma_s$ and the wall law in place of $w$, $\Gamma$ and $C$, and
with the drilling multipliers solved together with $V$. The constraints are $\langle w_i\rangle = 0$ on the
translations, the drilling rows and the junction links. The beam adds the first-order step of {doc}`beam` for the
Timoshenko law.

A segment that is not periodic along the beam axis (a tapered segment, or `aperiodic: 1`) is solved as the solid
segment of {doc}`beam` (Bagla et al. 2025b): each end is homogenized first and its $V_0$ and $V_1$ are prescribed on the end nodes of the
segment. Each end is solved as a short periodic strip of the segment's own elements (the end contour extruded along
$x_1$), so the end fields fit the element rule of the segment (MITC4+, MITC3+, MITC9). The drilling rows of the end
nodes are not written on the segment: their multipliers $\mu_0$, $\mu_1$ come from the end strips, scaled to the
segment's units, and act on the inside nodes next to the ends as the two-sided rows of the periodic route do. A
prismatic segment gives the law of the periodic route on both routes.

Implementation: `sg_homo.homo_shell`, `sg_mesh.segment_end_strips`, `sg_constraints.boundary_values`.

## Dehomogenization

Two steps (Yu et al. 2003). The macro strains give the wall strains and resultants at every wall point. The 1D SG of
each wall then gives the strain and stress through its thickness.

Implementation: `sg_dehom.dehom_shell`.

## References

- Bagla, A., Camarena, E., and Yu, W. (2025a). Theory of arbitrary shaped thin-walled composite beams. In
  *Proceedings of the American Society for Composites, 40th Technical Conference*, Dayton, OH.
- Bagla, A., Camarena, E., and Yu, W. (2025b). Timoshenko beam modeling of realistic wind turbine blades using
  mechanics of structure genome. In *Proceedings of the ASME 2025 International Mechanical Engineering Congress and
  Exposition (IMECE2025)*, Memphis, TN, Paper IMECE2025-167634. <https://doi.org/10.1115/IMECE2025-167634>
- Bagla, A., et al. (2024). Timoshenko modeling of shell structures (full entry to be added). In *Proceedings of the
  American Society for Composites, 39th Technical Conference*.
- Deo, A., and Yu, W. (2020). Thin-walled composite beam cross-sectional analysis using the mechanics of structure
  genome. *Thin-Walled Structures*, 152, 106663. <https://doi.org/10.1016/j.tws.2020.106663>
- Yu, W., and Hodges, D. H. (2004). A geometrically nonlinear shear deformation theory for composite shells.
  *Journal of Applied Mechanics*, 71(1), 1–9. <https://doi.org/10.1115/1.1640367>
- Yu, W., Hodges, D. H., and Volovoi, V. V. (2003). Asymptotically accurate 3D recovery from Reissner-like
  composite plate finite elements. *Computers & Structures*, 81(7), 439–454.
  <https://doi.org/10.1016/S0045-7949(03)00011-7>
