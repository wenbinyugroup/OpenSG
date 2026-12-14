# Shell walls (msg: shell)

A `msg: shell` SG is meshed on the reference surface of its walls. Each wall is a Reissner-Mindlin shell with six
dofs per node, $w_1, w_2, w_3, \omega_1, \omega_2, \omega_3$ (`sg_assembly.SHELL_NDOF`). Its strains at a point are
the eight wall strains $\lfloor e_{11}\ e_{22}\ 2e_{12}\ K_{11}\ K_{22}\ K_{12}+K_{21}\ 2\gamma_{13}\ 2\gamma_{23}
\rfloor^T$ (`sg_assembly:_shell_op_rows`).

## Wall law and the reference surface

Each section (one layup) is homogenized first as a 1-D layup SG with `homo_solid(lam, n_model=2, refined=1)`: the
Reissner-Mindlin plate law $\mathrm{blkdiag}(ABD, G)$ of {doc}`refined` (`sg_homo:homo_shell`,
`sg_utilities:layup_sg`, one 5-node element per ply). The wall law of an element is that 8 x 8 matrix
(`sg_assembly:shell_C_ess`).

The yaml key `reference` places the node surface in the wall thickness $h$: the layup coordinate $x_3$ runs from
$-\mathrm{ref}\,h$ at the OML to $(1-\mathrm{ref})\,h$ at the IML (`sg_utilities:layup_sg`). `reference: 0` (the
default, `sg_homo.REFERENCE_DEFAULT`) puts the nodes on the OML, 0.5 on the mid-surface, 1 on the IML (SPEC
UPDATE 19 and 20). On
an OML mesh the walls are not centered on the nodes, so where walls meet the mid-surfaces do not meet at one point:
the junction links below handle that.

## Drilling rows

The Reissner-Mindlin wall has no stiffness for the rotation $\omega\cdot n$ about the normal. OpenSG ties it to the
in-plane displacement gradient by Lagrange rows, never by a penalty (SPEC UPDATE 21, 28, 31). For a surface element
(`sg_constraints:_drill_surface`), one multiplier per node $a$:

$$
\int_e \phi_a\, \mathrm{DR}\, dA = 0,\qquad
\mathrm{DR} = \omega\cdot n - \tfrac12\left[(w\cdot a_2)_{,1} - (w\cdot a_1)_{,2}\right]
$$

For a line element of $n_l$ nodes (`sg_constraints:_drill_strip`, `_drill_beam`), $n_l - 1$ rows weighted by the
Legendre polynomials $P_0, \dots, P_{n_l-2}$ of the contour coordinate (`sg_constraints:_drill_weights`). In the beam
model the macro and $x_1$-derivative parts of DR enter as the right-hand side $g$ and the $C_l$ rows
(`_drill_beam`: $\mathrm{DR} = C_{33}\omega_3 + C_{3\beta}\omega_\beta - S/2$, SPEC UPDATE 21). The theory anchor is
W. Yu and D. H. Hodges, Journal of Applied Mechanics 71, 2004: in the nonlinear Reissner-Mindlin shell the virtual
rotation about the normal is not an independent variable.

## Transverse shear and membrane tying (MITC)

The element follows the input order, no forced raise (SPEC UPDATE 39 and 40). Assumed strains are sampled at tying
points and interpolated back to the Gauss points as covariant components (Chapelle and Bathe 2011, sec. 7.2.4,
p. 295, sec. 8.2, p. 326, {ref}`Chapelle and Bathe 2011 <ref-chapelle2011>`).

| nodes | `shear` | what is tied, where | source | code |
|---|---|---|---|---|
| 3-node triangle | `mitc3p` | transverse shear: MITC3+ with the cubic bubble $f_4 = 27rs(1-r-s)$ on the rotations, condensed on the element. Tying points A, B, C inside and D, E, F on the lines from the barycentre to the edge midpoints, $d = 1/10000$ | Lee, Lee and Bathe 2014, Eq. 7 and 8, Eq. 16 and 17, Fig. 2 (p. 13), Fig. 5 (p. 15), choice of d on p. 16 ({ref}`paper <ref-leeleebathe2014>`) | `sg_assembly:_mitc3p_tied`, `_mitc3p_bubble`, `_f4`, `_condense` |
| 4-node quad | `mitc4p` | transverse shear at A to D (the MITC4 points), membrane strains $e_{rr}$ at A (0, 1), B (0, -1), $e_{ss}$ at C (1, 0), D (-1, 0), $e_{rs}$ at E (0, 0), with the characteristic vectors $x_r, x_s, x_d$ | Ko, Lee and Bathe 2017, Eq. 6, Fig. 2 (p. 405), Eq. 9, Fig. 4 (p. 406), Eq. 17 and 27 (p. 408 and later) ({ref}`paper <ref-kolee2017>`) | `sg_assembly:_mitc4_cov`, `_mitc4p_membrane` |
| 8- and 9-node quad | `mitc9` | full MITC9: $e_{rz}$ at $r = \pm1/\sqrt3$, $s = -1, 0, 1$, $e_{sz}$ symmetric, $e_{rr}$ at $r = \pm1/\sqrt3$, $s = 0, \pm\sqrt{3/5}$, $e_{ss}$ symmetric, $e_{rs}$ at $r, s = \pm 1/\sqrt3$, for the membrane and the curvature rows | Bucalem and Bathe 1993, Fig. 2 (p. 3733) ({ref}`paper <ref-bucalem1993>`) | `sg_assembly:_mitc9_fields`, `_shell_tied_plane`, `_tying_table` |
| 6-node triangle | `none` | untied, used only when the input gives curved 6-node triangles | SPEC UPDATE 40 | `sg_assembly:_shell_B` |
| line, 3 to 5 nodes | `mitc_line` | $2\gamma_{23}$ only, at the $n_l - 1$ Gauss-Legendre points of the contour on the two strip edges, Lagrange interpolation of degree $n_l - 2$ | Bucalem and Bathe 1993 (MITC9/MITC16 pattern) | `sg_assembly:_line_tied_rows` |

For the quads the drilling part of the tied rotation columns is taken out and put back through the drilling
kinematics, so the tying does not mix $\omega\cdot n$ into the shear (`sg_assembly:_shell_drill_restore`,
SPEC UPDATE 28). The 6-node triangle MITC6 of Kim and Bathe 2009 (Fig. 1, p. 1452, {ref}`paper <ref-kimbathe2009>`) was
studied and is not used (SPEC UPDATE 38 to 40).

## Macro strains of a wall element

The wall strains caused by the macro strains are `sg_assembly:_shell_macro_rows`: for `n_model: 3` the six
$\bar\epsilon$ projected on the wall frame $(a_1, a_2, n)$, for `n_model: 1` the beam strains $\lfloor\gamma_{11}\
\kappa_1\ \kappa_2\ \kappa_3\rfloor$ through the position $(x_2, x_3)$ of the point. These are the rows of
$\Gamma_\epsilon$ for the wall. The law then follows the classical and Timoshenko steps of {doc}`formulation` and
{doc}`refined` with $V$ and the drilling multipliers $\mu$ together (`sg_homo:homo_shell`).

## Wall junction links (OML meshes)

At a kink, a thickness step or a web joint of a line-element SG, each wall end gets its own node on its wall
mid-surface, slid along its wall to the point under the meeting point of the mid-surfaces, and that node is tied
to the shared node by six rigid-link rows (SPEC UPDATE 34 and 36):

$$
w_{\mathrm{end}} = w_{\mathrm{shared}} + \omega_{\mathrm{shared}}\times r,\qquad
\omega_{\mathrm{end}} = \omega_{\mathrm{shared}}
$$

(`sg_mesh:line_junctions`, `sg_constraints:rigid_link_rows`). The shear flow then passes from wall mid-surface to
wall mid-surface. No junction dehomogenization is needed: the links are already in $V_0$ and $V_1$
(SPEC UPDATE 40).

## Shell dehomogenization

Two steps, as in Yu, Hodges and Volovoi 2003 (the recovery of 3-D fields from a Reissner-like law): the macro
strains give the wall strains and resultants at the contour points (`sg_dehom:_wall_fields`), then each wall point
is dehomogenized through its 1-D layup SG to the through-thickness strain and stress (`sg_dehom:dehom_shell`).
