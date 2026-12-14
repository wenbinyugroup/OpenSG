# Classical formulation: beam, plate and solid SGs

## Fluctuation and strain

The displacement of the original structure is the macro displacement plus a fluctuation $w = \lfloor w_1\ w_2\
w_3 \rfloor^T$ over the SG (Yu, MSG, sec. 4.11.3, Eq. 4.137, p. 203, and Ch. 7, Eq. 7.25, p. 315). Dropping the
terms of order $\epsilon$, the 3-D strain $\Gamma = \lfloor \Gamma_{11}\ \Gamma_{22}\ \Gamma_{33}\ 2\Gamma_{23}\
2\Gamma_{13}\ 2\Gamma_{12} \rfloor^T$ is

$$
\Gamma = \Gamma_h w + \Gamma_\epsilon \bar\epsilon + \epsilon\,\Gamma_l w
$$

(Yu, MSG, Eq. 7.25, p. 315.)

with $\bar\epsilon$ the strains of the macro model:

| macro model | $\bar\epsilon$ | H |
|---|---|---|
| beam (`n_model: 1`) | $\lfloor \epsilon_{11}\ \kappa_{11}\ \kappa_{12}\ \kappa_{13} \rfloor^T$ | 4 |
| plate (`n_model: 2`) | $\lfloor \epsilon_{11}\ \epsilon_{22}\ 2\epsilon_{12}\ \kappa_{11}\ \kappa_{22}\ \kappa_{12}+\kappa_{21} \rfloor^T$ | 6 |
| solid (`n_model: 3`) | $\lfloor \epsilon_{11}\ \epsilon_{22}\ \epsilon_{33}\ 2\epsilon_{23}\ 2\epsilon_{13}\ 2\epsilon_{12} \rfloor^T$ | 6 |

(Yu, MSG, sec. 7.2, p. 315.) OpenSG treats prismatic SGs: $\sqrt{g_1} = \sqrt{g_2} = 1$ and $\Gamma_R = 0$
(Eq. 7.26 and 7.34, p. 315 to 317).

## The operators

$\Gamma_h$ takes the derivatives of $w$ along the SG coordinates $y_k$. For a 3-D SG

$$
\Gamma_h = \begin{bmatrix}
\partial_1 & 0 & 0\\ 0 & \partial_2 & 0\\ 0 & 0 & \partial_3\\
0 & \partial_3 & \partial_2\\ \partial_3 & 0 & \partial_1\\ \partial_2 & \partial_1 & 0
\end{bmatrix},\qquad \partial_k = \frac{\partial}{\partial y_k}
$$

(Yu, MSG, Eq. 4.150, p. 205, and Eq. 7.26, p. 315.)

A 2-D SG drops the $y_1$ derivatives (Eq. 7.27) and a 1-D SG also the $y_2$ derivatives (Eq. 7.28, p. 315).
In the code the rows of $\Gamma_h S$ are the gradient rows of the element basis: `sg_assembly:_grad_rows` and
`sg_assembly:_operator_rows` (operator `"h"`), inside the element residual `sg_assembly:_element_residual_single_case`.

$\Gamma_\epsilon$ maps the macro strains to the 3-D strain. Solid: the 6 x 6 identity. Beam
(Yu, MSG, Eq. 6.73, p. 293, and Eq. 7.29, p. 316, with $\epsilon y_\alpha \to x_\alpha$):

$$
\Gamma_\epsilon = \begin{bmatrix}
1 & 0 & x_3 & -x_2\\ 0&0&0&0\\ 0&0&0&0\\ 0&0&0&0\\ 0 & x_2 & 0 & 0\\ 0 & -x_3 & 0 & 0
\end{bmatrix}
$$

Plate (Eq. 7.30, p. 316): rows 1, 2 and 6 carry $\epsilon_{11}, \epsilon_{22}, 2\epsilon_{12}$ plus $x_3$ times the
curvatures. Code: `sg_assembly:_macro_Ge` (the macro strain rows per quadrature point, all three models).

$\Gamma_l$ has the form of $\Gamma_h$ with $\partial/\partial y_k$ replaced by $\partial/\partial x_k$ for the macro
coordinates the model keeps: beam $x_1$ (Eq. 6.73 and 7.33, p. 293 and 317), plate $x_1, x_2$ (Eq. 7.32, p. 316).
It enters the refined models only ({doc}`refined`). Code: operators `"1"` and `"2"` of `sg_assembly:_operator_rows`,
products in `sg_assembly:gamma_l_columns`.

## Variational statement and its discrete form

The fluctuation of the classical model minimizes the strain energy of the SG (Yu, MSG, Eq. 7.49, p. 319):

$$
\delta \left\langle\!\left\langle \tfrac12 (\Gamma_h w + \Gamma_\epsilon\bar\epsilon)^T C
(\Gamma_h w + \Gamma_\epsilon\bar\epsilon) \right\rangle\!\right\rangle = 0
$$

subject to the constraints of {doc}`constraints`. With $w = S V$ (Eq. 7.50, p. 320) the energy is

$$
U = \tfrac12 \left( V^T E V + 2 V^T D_{h\epsilon}\bar\epsilon + \bar\epsilon^T D_{\epsilon\epsilon}\bar\epsilon \right)
$$

(Eq. 7.51, p. 320.)

$$
E = \langle\langle (\Gamma_h S)^T C (\Gamma_h S) \rangle\rangle,\quad
D_{h\epsilon} = \langle\langle (\Gamma_h S)^T C \Gamma_\epsilon \rangle\rangle,\quad
D_{\epsilon\epsilon} = \langle\langle \Gamma_\epsilon^T C \Gamma_\epsilon \rangle\rangle
$$

(Eq. 7.52, p. 320.)

The book writes $E$ for $D_{hh}$. In the code:

| symbol | code | function |
|---|---|---|
| $E = D_{hh}$ | element tangents `J` (assembled csr for `direct`, element by element for the CG solvers) | `sg_assembly:calculate_RHS_and_Ke_batch_periodic`, `sg_assembly:solid_system`, `sg_solvers.direct:assemble_csr` |
| $D_{h\epsilon}$ | `S["Dhe"]` (n, H) | `sg_assembly:compute_homogenized_constants`, `sg_assembly:solid_system` |
| $D_{\epsilon\epsilon}$ | `S["D_bar"]` (H, H) | the same |
| $\omega$ | `omega`, the SG length, area or volume over the macro directions | `sg_mesh:sg_measure`, Yu, MSG, p. 318 |

## V0 and the classical law

Minimizing $U$ gives (Eq. 7.53 and 7.54, p. 320)

$$
E V = -D_{h\epsilon}\bar\epsilon, \qquad V = V_0\bar\epsilon
$$

and the effective law (Eq. 7.55, p. 320)

$$
\bar C = \frac{1}{\omega}\left( D_{\epsilon\epsilon} + V_0^T D_{h\epsilon} \right)
$$

Code: the solve `X = solve(-Dhe)` in `sg_homo:homo_solid` (one factorization for every later solve,
`sg_solvers:make_solver`) and the law `sg_constitutive:classical` = `(D_bar + V0^T Dhe) / omega`. The same law for
the beam is Yu, MSG, Eq. 6.79 to 6.81 (p. 294), for the solid Eq. 4.154 to 4.156 (p. 205). The law is symmetric
to round-off. An SG with Dirichlet boundary values ({doc}`constraints`) symmetrizes it, $\frac12(\bar C + \bar C^T)$,
because $E V_0 = -D_{h\epsilon}$ holds on the free rows only (`sg_homo:homo_solid`).

## Solid elements

The elements of `msg: solid` are the standard Lagrange elements of the basix library: line (2 to 5 nodes),
triangle and quadrilateral (linear and quadratic), tetrahedron and hexahedron (`sg_mesh:fe_tables`,
`sg_mesh:to_basix_order`). Per element $e$ and quadrature point $q$ with weight $W_q$:

$$
J_q = \sum_n x_n \otimes \frac{\partial \phi_n}{\partial \xi},\quad
\frac{\partial \phi_n}{\partial y} = J_q^{-T}\frac{\partial \phi_n}{\partial \xi},\quad
dV_q = |\det J_q| W_q
$$

$$
K_e = \sum_q B_q^T C_e B_q\, dV_q, \qquad
R_e = \sum_q B_q^T C_e (\Gamma_\epsilon)_q\, dV_q
$$

with $B_q$ the $\Gamma_h S$ rows of the element. Code: `sg_assembly:_grad_rows` ($B_q$),
`sg_assembly:_element_Ke_einsum` ($K_e$ in one einsum, the default, SPEC Interfaces A),
`sg_assembly:_element_residual_single_case` ($R_e$), `sg_assembly:_solid_omega`. The quadrature has degree 2 for linear and 6 for
higher-order elements, and degree $2p+2$ for the refined plate (`sg_mesh:fe_tables`, `hi`). Mixed meshes run one batch per element type
(`sg_mesh:build_batches`), and the SG dimension is fixed once there (SPEC UPDATE 19).

The element stiffness $C_e$ is the material stiffness turned to the SG axes: first the ply angle about $y_3$
(`sg_utilities:rotate_C`), then the element frame (`sg_utilities:rotate_C_with_matrix`, the Voigt transform of
Yu, MSG, sec. 3.3.6, Eq. 3.131).

## Dehomogenization

With $\bar\epsilon$ from the macro analysis (Yu, MSG, Eq. 7.57 to 7.61, p. 321):

$$
w = S V_0 \bar\epsilon, \qquad \Gamma = (\Gamma_h S V_0 + \Gamma_\epsilon)\bar\epsilon, \qquad \sigma = C\Gamma
$$

A load case of kind `force` is turned into $\bar\epsilon = \bar C^{-1} F$ first (`sg_dehom:macro_states`). The
refined models add $V_1$ and the strain derivatives (Timoshenko: Eq. 6.84, p. 296). Code: `sg_dehom:dehom_solid`,
`sg_dehom:_batch_fields`, and for walls `sg_dehom:dehom_shell` ({doc}`shell`).
