# MITC shell elements

Notation: $(r, s)$ are the parametric coordinates of an element and $t$ its thickness direction. $e_{rt}, e_{st}$
are the covariant transverse shear strains and $e_{rr}, e_{ss}, e_{rs}$ the covariant in-plane strains. A superscript
names the tying point where a strain is sampled. The MITC elements carry the Timoshenko modeling of shell
structures of Bagla et al. (2024).

## Locking and tying

A shell element whose strains are computed directly from its displacement interpolation becomes far too stiff as the
wall gets thin: the transverse shear and membrane strains cannot vanish where the thin-shell limit needs them to
(shear and membrane locking). The MITC (mixed interpolation of tensorial components) elements avoid it by sampling the
covariant strain components at tying points and interpolating them back over the element with a lower-order field
(Chapelle and Bathe 2011, Secs. 7.2.4 and 8.2). The tied components are turned back to the wall strains $\Gamma_s$ of
{doc}`shell` at the Gauss points.

| element | rule | tied components |
|---|---|---|
| 3-node triangle | MITC3+ | transverse shear, with a bubble on the rotations |
| 4-node quadrilateral | MITC4+ | transverse shear and membrane |
| 8- and 9-node quadrilateral | MITC9 | transverse shear, membrane and bending |
| 6-node triangle | none | untied |
| line of 3 to 5 nodes | MITC line | $2\gamma_{23}$ |

Implementation: `sg_gamma._shell_B` (the rule of each element from `sg_elements.ELEMENTS`).

## MITC3+

The rotations carry a cubic bubble $f_4 = 27\, r s (1 - r - s)$ with two extra rotation unknowns, condensed on the
element (Lee et al. 2014). The transverse shear is tied at $A = (1/6, 2/3)$, $B = (2/3, 1/6)$, $C = (1/6, 1/6)$ and at
$D$, $E$, $F$ at the distance $d = 10^{-4}$ from the centroid on the lines to the edge midpoints:

$$
\begin{aligned}
e_{rt} &= \tfrac23\left(e_{rt}^B - \tfrac12 e_{st}^B\right) + \tfrac13\left(e_{rt}^C + e_{st}^C\right)
  + \tfrac13\,\hat c\,(3s - 1), \\
e_{st} &= \tfrac23\left(e_{st}^A - \tfrac12 e_{rt}^A\right) + \tfrac13\left(e_{rt}^C + e_{st}^C\right)
  + \tfrac13\,\hat c\,(1 - 3r), \\
\hat c &= \left(e_{rt}^F - e_{rt}^D\right) - \left(e_{st}^F - e_{st}^E\right).
\end{aligned}
$$

Implementation: `sg_gamma._mitc3p_tied`, `sg_gamma._mitc3p_bubble`, `sg_gamma._condense`.

## MITC4+

The transverse shear is that of MITC4, tied at the edge midpoints $A = (0, 1)$, $B = (0, -1)$, $C = (1, 0)$,
$D = (-1, 0)$ (Ko et al. 2017):

$$
e_{rt} = \tfrac12(1 + s)\, e_{rt}^A + \tfrac12(1 - s)\, e_{rt}^B, \qquad
e_{st} = \tfrac12(1 + r)\, e_{st}^C + \tfrac12(1 - r)\, e_{st}^D .
$$

The membrane strains are tied too: $e_{rr}$ at $A$ and $B$, $e_{ss}$ at $C$ and $D$, $e_{rs}$ at the center
$E = (0, 0)$. Their interpolation weights depend on the distortion of the element through its characteristic
vectors $x_r$, $x_s$ and $x_d$ (Ko et al. 2017).

Implementation: `sg_gamma._mitc4_cov`, `sg_gamma._mitc4p_membrane`.

## MITC9

The 8- and 9-node quadrilaterals use the full MITC9 tying for the transverse shear, the membrane and the bending
strains (Bucalem and Bathe 1993):

| component | tying points | assumed field |
|---|---|---|
| $e_{rt}$ | $r = \pm 1/\sqrt3$, $s = -1, 0, 1$ | $1, r, s, rs, s^2, rs^2$ |
| $e_{st}$ | $s = \pm 1/\sqrt3$, $r = -1, 0, 1$ | $1, s, r, rs, r^2, r^2 s$ |
| $e_{rr}$ | $r = \pm 1/\sqrt3$, $s = 0, \pm\sqrt{3/5}$ | $1, r, s, rs, s^2, rs^2$ |
| $e_{ss}$ | $s = \pm 1/\sqrt3$, $r = 0, \pm\sqrt{3/5}$ | $1, s, r, rs, r^2, r^2 s$ |
| $e_{rs}$ | $r, s = \pm 1/\sqrt3$ | $1, r, s, rs$ |

Implementation: `sg_gamma._shell_tied_shear`, `sg_gamma._shell_tied_plane`.

For the quadrilaterals the part of the tied shear that comes from the rotation about the normal is replaced by the
drilling kinematics of {doc}`shell`, so the tying does not mix that rotation into the shear.

Implementation: `sg_gamma._shell_drill_restore`.

## Line elements

A line element of $n_l$ nodes is a strip of the wall along $x_1$. Its $2\gamma_{23}$ is sampled at the $n_l - 1$
Gauss-Legendre points of the contour coordinate on both strip edges and interpolated back by Lagrange polynomials of
degree $n_l - 2$, the pattern of the higher-order MITC elements (Bucalem and Bathe 1993).

Implementation: `sg_gamma._line_tied_rows`.

## References

- Bagla, A., et al. (2024). Timoshenko modeling of shell structures (full entry to be added). In *Proceedings of the
  American Society for Composites, 39th Technical Conference*.
- Bucalem, M. L., and Bathe, K. J. (1993). Higher-order MITC general shell elements. *International Journal for
  Numerical Methods in Engineering*, 36(21), 3729–3754. <https://doi.org/10.1002/nme.1620362109>
- Chapelle, D., and Bathe, K. J. (2011). *The finite element analysis of shells: Fundamentals* (2nd ed.). Springer,
  Berlin. <https://doi.org/10.1007/978-3-642-16408-8>
- Ko, Y., Lee, P. S., and Bathe, K. J. (2017). A new MITC4+ shell element. *Computers & Structures*, 182, 404–418.
  <https://doi.org/10.1016/j.compstruc.2016.11.004>
- Lee, Y., Lee, P. S., and Bathe, K. J. (2014). The MITC3+ shell element and its performance. *Computers &
  Structures*, 138, 12–23. <https://doi.org/10.1016/j.compstruc.2014.02.005>
