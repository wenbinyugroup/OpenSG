# Constraints and periodicity

Notation: $w$ is the fluctuation, $V$ its nodal values and $\langle\cdot\rangle$ the average over the SG.

## Constraint rows

The fluctuation is defined up to the rigid motions that the macroscopic model already carries. The constraints remove
them (Yu 2025, Secs. 4.11.3 and 6.3.1). OpenSG imposes every constraint as a Lagrange row, so the solve is the
saddle-point system

$$
\begin{bmatrix} E & C_c \\ C_c^T & 0 \end{bmatrix}
\begin{bmatrix} V \\ \lambda \end{bmatrix}
= \begin{bmatrix} -D_{h\varepsilon} \\ g \end{bmatrix},
$$

with the rows $C_c$, their right-hand side $g$ (zero except for the beam drilling rows) and the multipliers $\lambda$.

| model | rows |
|---|---|
| beam | $\langle w_1\rangle$, $\langle w_2\rangle$, $\langle w_3\rangle$ and the twist $\langle w_{2\vert3} - w_{3\vert2}\rangle$ |
| plate, 3D solid | $\langle w_1\rangle$, $\langle w_2\rangle$, $\langle w_3\rangle$ |
| shell walls | the same rows on the translations, the drilling rows and the junction links ({doc}`shell`) |

The weight of node $a$ in an average is $\int \phi_a\, dV$.

Implementation: `sg_constraints.rigid_body_rows`, `sg_constraints.rigid_rows`,
`sg_constraints.shell_constraint_rows`, `sg_constraints.rigid_link_rows`.

## Periodic pairs

Each macro direction of the model is checked as a pair of opposite faces of the SG: $x_1$ for the beam, $x_1$ and
$x_2$ for the plate, $x_1$, $x_2$ and $x_3$ for the solid, each within the dimension of the SG.

- **Periodic pair.** Every node of one face has a partner on the other face within $10^{-6}$ of the SG size. Both
  nodes share one set of unknowns, so $w$ takes equal values on the matching boundaries (Yu 2025, Sec. 4.11.3). A
  face node off its image by more than the tolerance but at most the shortest element edge is moved onto it, for at
  most 2 % of the face nodes, and listed in the `.ech` file.
- **Aperiodic pair** (a tapered SG, or `aperiodic: 1`). Each end face is homogenized as an SG of one dimension less,
  and its fluctuation is prescribed on the face nodes. The interior then has no rigid motion left, so no constraint
  row is added ({doc}`beam`).

**Unique dofs before assembly (the map $R$).** The usual route assembles the stiffness $K$ of every node and then
reduces it with a transformation matrix $T$, $K_r = T^T K T$: the full $K$ is built and stored, and two sparse matrix
products follow. OpenSG reduces the mesh instead of the matrix. The periodicity check gives every node a master
node: a node of one face maps to its partner on the opposite face, and an edge or corner node on two or three pairs is
followed through each pair to one master. This map $R$ (node $\to$ unique node) rewrites the element connectivity
before any assembly, so every element scatters its stiffness and its operator columns straight into the unique dofs.
The assembled system has the size of the solve from the start, the periodicity holds exactly with no constraint row
and no penalty, and the full $K$ is never formed. The same element batches and kernels serve the periodic and the
non-periodic SG, only the connectivity differs. After the solve, the values on the unique dofs are copied back to
every node through $R$ for the output and the dehomogenization.

An aperiodic pair is accepted along $x_1$ only, and for the elastic law only: thermal and conduction SGs are refused.

Implementation: `sg_constraints.detect_periodicity`, `sg_constraints.periodic_remap`,
`sg_constraints.expand_columns`, `sg_constraints.boundary_values`.

## References

- Yu, W. (2025). *Multiscale structural mechanics: Top-down modeling of composite structures using mechanics of
  structure genome*. John Wiley & Sons, Hoboken, NJ. <https://doi.org/10.1002/9781119092704>
