# Plate model (`n_model: 2`)

Notation: $\epsilon$ is the small parameter and $\varepsilon$ a strain. $\langle\langle\cdot\rangle\rangle$ is the
integral over the SG and $(\cdot)_{,\alpha}$ the derivative along $x_\alpha$, $\alpha = 1, 2$. The SG problem is that
of {doc}`basics`.

## SG and macro strains

The plate keeps the macro coordinates $x_1, x_2$ of its reference surface, with $x_3$ through the thickness. Its SG
is a 1-D line through a laminate, a 2-D cell heterogeneous in $y_2$, or a 3-D cell heterogeneous in $y_1$ and $y_2$
(Yu 2025, Sec. 1.11). $\omega$ is 1 for a 1-D SG, the length along $y_2$ for a 2-D SG and the area in $(y_1, y_2)$
for a 3-D SG (Yu 2025, Sec. 7.3).

| model | macro strains | law |
|---|---|---|
| Kirchhoff-Love | $\bar\varepsilon = [\varepsilon_{11}\ \varepsilon_{22}\ 2\varepsilon_{12}\ \kappa_{11}\ \kappa_{22}\ 2\kappa_{12}]^T$ | $6\times6$ |
| Reissner-Mindlin | adds $\gamma = [2\gamma_{13}\ 2\gamma_{23}]^T$ | $8\times8$ |

$\varepsilon_{\alpha\beta}$ are the in-plane strains and $\kappa_{\alpha\beta}$ the curvatures of the reference
surface, with $2\kappa_{12} = \kappa_{12} + \kappa_{21}$ (Yu 2025, Sec. 7.2).

## Operators

The macro strains give $\Gamma_{\alpha\beta} = \varepsilon_{\alpha\beta} + x_3\kappa_{\alpha\beta}$ in the three
in-plane rows, with $x_3 = \epsilon y_3$ (Yu 2025, Sec. 7.2):

$$
\Gamma_\varepsilon =
\begin{bmatrix}
1 & 0 & 0 & x_3 & 0 & 0 \\
0 & 1 & 0 & 0 & x_3 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 \\
0 & 0 & 1 & 0 & 0 & x_3
\end{bmatrix}.
$$

Implementation: `sg_gamma._macro_Ge` (`n_model` 2, $x_3$ the last coordinate of the SG).

$\Gamma_h$ is that of {doc}`basics` for the dimension of the SG. $\Gamma_l$ carries the derivatives along $x_1$ and
$x_2$ (Yu 2025, Sec. 7.2):

$$
\Gamma_l =
\begin{bmatrix}
\partial/\partial x_1 & 0 & 0 \\
0 & \partial/\partial x_2 & 0 \\
0 & 0 & 0 \\
0 & 0 & \partial/\partial x_2 \\
0 & 0 & \partial/\partial x_1 \\
\partial/\partial x_2 & \partial/\partial x_1 & 0
\end{bmatrix}.
$$

Implementation: `sg_gamma._operator_rows`, operators 1 and 2.

The constraints are $\langle w_i\rangle = 0$, and $w$ is periodic in each in-plane direction that the SG spans
({doc}`constraints`).

## Kirchhoff-Love law

The zeroth-order problem of {doc}`basics` gives the $6\times6$ law that relates the stress resultants
$N = [N_{11}\ N_{22}\ N_{12}]^T$ and moment resultants $M = [M_{11}\ M_{22}\ M_{12}]^T$ to the macro strains
(Yu 2025, Sec. 5.6.1):

$$
\begin{bmatrix} N \\ M \end{bmatrix} =
\begin{bmatrix} A & B \\ B^T & D \end{bmatrix}
\begin{bmatrix} \varepsilon \\ \kappa \end{bmatrix},
\qquad \bar C = \begin{bmatrix} A & B \\ B^T & D \end{bmatrix}
= \frac{1}{\omega}\left( D_{\varepsilon\varepsilon} + V_0^T D_{h\varepsilon} \right).
$$

$A$ is the extension, $D$ the bending and $B$ the extension-bending coupling block.

## Reissner-Mindlin law

The energy correct to the second order is brought to the Reissner-Mindlin form with the least loss of energy, so no
shear correction factor is used (Yu 2005, Yu 2025, Sec. 5.6.2). The first-order fluctuations $V_{11}, V_{12}$ solve
one system per macro direction with the same $E$:

$$
E\,[V_{11}\ V_{12}] = -[\bar D_1\ \bar D_2], \qquad
\bar D_\alpha = D_{hl\alpha} V_0 - D_{hl\alpha}^T V_0 - D_{l\alpha\varepsilon} ,
$$

where $D_{hl\alpha}$ and $D_{l\alpha\varepsilon}$ are the blocks of the beam page with $\Gamma_l$ restricted to
$\partial/\partial x_\alpha$. With $\bar\varepsilon = R - D_1\gamma_{,1} - D_2\gamma_{,2}$, where $D_1, D_2$ are constant $6\times2$ matrices, the second-order energy
blocks $H_{11}, H_{12}, H_{22}$ leave a remainder in $R_{,1}, R_{,2}$ that cannot be made zero for a general
laminate, and the shear stiffness $G$ is chosen to make it smallest (Yu 2025, Sec. 5.6.2).

OpenSG fits $G$ by the least-squares construction of Yu et al. (2002, 2003). The unknowns are the three entries of the
symmetric compliance $X = G^{-1}$ and two $2\times6$ matrices $c_1, c_2$ of in-plane constants added to $V_{11},
V_{12}$, 27 unknowns in all. The 144 entries of

$$
\begin{bmatrix}
H_{11} + \bar C D_1 X D_1^T \bar C + c_1^T S_1 + S_1^T c_1 & H_{12} + \bar C D_1 X D_2^T \bar C + c_1^T S_2 + S_1^T c_2 \\
\cdot & H_{22} + \bar C D_2 X D_2^T \bar C + c_2^T S_2 + S_2^T c_2
\end{bmatrix}
$$

are driven to zero in the least-squares sense with equal weights. $S_\alpha$ are the in-plane translation parts of
$\bar D_\alpha$. A non-positive $X$ is refused. The law is $\mathrm{blkdiag}(\bar C, G)$, $8\times8$.

The least-squares construction is for a laminate, a 1-D SG. OpenSG also applies it to 2-D and 3-D SGs, a route not
yet validated for SGs heterogeneous in plane. Yu (2005) later refined this fit. An aperiodic plate SG runs the
Kirchhoff-Love model only.

Implementation: `sg_constitutive.rm_first_order_rhs`, `sg_constitutive.rm_H_blocks`,
`sg_constitutive.rm_reduction`, `sg_constitutive.rm_plate_law`.

## Dehomogenization

The Kirchhoff-Love route uses the zeroth-order recovery of {doc}`basics`. The Reissner-Mindlin route adds the
first-order fluctuations $[V_{11}\ V_{12}]$ with their in-plane constants, driven by the gradients of the macro
strains (Yu et al. 2003).

Implementation: `sg_constitutive.rm_v1bar`, `sg_dehom.dehom_solid`.

## References

- Yu, W. (2005). Mathematical construction of a Reissner-Mindlin plate theory for composite laminates.
  *International Journal of Solids and Structures*, 42(26), 6680–6699.
  <https://doi.org/10.1016/j.ijsolstr.2005.02.049>
- Yu, W. (2025). *Multiscale structural mechanics: Top-down modeling of composite structures using mechanics of
  structure genome*. John Wiley & Sons, Hoboken, NJ. <https://doi.org/10.1002/9781119092704>
- Yu, W., Hodges, D. H., and Volovoi, V. V. (2002). Asymptotic construction of Reissner-like composite plate theory
  with accurate strain recovery. *International Journal of Solids and Structures*, 39(20), 5185–5203.
  <https://doi.org/10.1016/S0020-7683(02)00410-9>
- Yu, W., Hodges, D. H., and Volovoi, V. V. (2003). Asymptotically accurate 3-D recovery from Reissner-like
  composite plate finite elements. *Computers & Structures*, 81(7), 439–454.
  <https://doi.org/10.1016/S0045-7949(03)00011-7>
