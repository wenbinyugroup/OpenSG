# Constraints, periodic and aperiodic SGs

## Lagrange rows only

The fluctuation is defined up to the rigid motions the macro model already carries. MSG removes them by
constraints on $w$: $\langle w_i\rangle = 0$ for the solid (Yu, MSG, Eq. 4.140, p. 203) and the beam constraints of
Eq. 6.61 (sec. 6.3, p. 292). OpenSG imposes every constraint as Lagrange rows, never by a penalty and never by a
null-space method (SPEC UPDATE 21, 23, 26, 29):

$$
\begin{bmatrix} E & C\\ C^T & 0\end{bmatrix}\begin{bmatrix} V\\ \lambda\end{bmatrix}
= \begin{bmatrix} -D_{h\epsilon}\\ g\end{bmatrix}
$$

| model | rows of $C$ | code |
|---|---|---|
| beam (`n_model: 1`) | $\langle w_1\rangle, \langle w_2\rangle, \langle w_3\rangle$ and the twist $\langle x_2 w_3 - x_3 w_2\rangle$ in its weak form $\int (w_2 \partial_3\phi - w_3\partial_2\phi)$ | `sg_constraints:rigid_body_rows` (`Psi`, `Dc`) |
| plate, solid (`n_model` 2, 3) | $\langle w_1\rangle, \langle w_2\rangle, \langle w_3\rangle$ | the first 3 columns of the same |
| shell walls | the same rigid rows on the translations, plus the drilling rows and the junction links ({doc}`shell`) | `sg_constraints:rigid_rows`, `sg_constraints:shell_constraint_rows`, `sg_constraints:rigid_link_rows` |

The weight of each node is $\int \phi_a\, dV$ (`sg_constraints:_rigid_body_ops`). The direct solver factors the
indefinite KKT matrix (`sg_solvers.direct:kkt_upper`), the CG solvers work on the projection
$P = I - Q Q^T$ onto the rows ({doc}`units_solvers`).

## Periodicity per direction pair

Each macro direction of the model is checked as a pair of opposite faces (`sg_constraints:detect_periodicity`,
`check_direction`): the beam the $x_1$ pair, the plate $x_1$ and $x_2$, the solid $x_1, x_2, x_3$
(`sg_constraints:macro_axes`, SPEC UPDATE 25).

- **Periodic pair.** Every node of the high face has a partner on the low face within 1e-6 of the SG extent. The
  pair is tied by master-slave renumbering (`sg_constraints:periodic_remap`): the slave dofs take the number of
  their master, no transformation matrix. This is the periodic fluctuation of Yu, MSG, p. 204, for which the
  second constraint of Eq. 4.140 holds by itself. A face node off its image by more than the tolerance but at most
  the shortest element edge h is moved onto it and tied, for at most 2 % of the face nodes, and listed in the
  `.ech` file (SPEC UPDATE 9 and 25).
- **Aperiodic pair** (tapered SG, or `aperiodic: 1`). The two faces are cut from the 3-D mesh with their node
  numbers (`sg_mesh:solid_end_faces`), each is homogenized by `homo_solid` as a 2-D SG, and its fluctuation
  columns are put on those nodes as Dirichlet values (`sg_constraints:boundary_values`, `dirichlet_lift`,
  `restore_dirichlet`). The interior then has no rigid mode left, so no Lagrange row is added. Shell segments use
  the end cross-sections the same way (`sg_mesh:segment_end_sections`, `sg_homo:homo_shell`).

The aperiodic route is the elastic law along $x_1$ only: thermal and conduction SGs, and aperiodic directions other
than $x_1$, are refused with a message (`sg_homo:homo_solid`).
