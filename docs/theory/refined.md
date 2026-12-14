# Refined models: Timoshenko beam and Reissner-Mindlin plate

`refined: 1` adds the next order of the fluctuation, $V = V_0 + V_1$, driven by the macro derivatives through
$\Gamma_l$ (Yu, MSG, sec. 6.3.3, Eq. 6.83 and 6.84, p. 296, sec. 5.6.2, p. 267 to 270).

## Timoshenko beam

With $D_{hl} = \langle\langle (\Gamma_h S)^T C (\Gamma_l S)\rangle\rangle$,
$D_{ll} = \langle\langle (\Gamma_l S)^T C (\Gamma_l S)\rangle\rangle$,
$D_{l\epsilon} = \langle\langle (\Gamma_l S)^T C \Gamma_\epsilon\rangle\rangle$ (p. 296), the second-order energy
in $V_1$ is (Eq. 6.86, p. 296)

$$
2U^*_{1D} = V_1^T E V_1 + 2 V_1^T D_S \bar\epsilon', \qquad
D_S = D_{hl}V_0 - D_{hl}^T V_0 - D_{l\epsilon}
$$

and $V_1 = V_{1S}\bar\epsilon'$ is solved with the same constraints by Lagrange multipliers (Eq. 6.87). The energy
up to second order is $2U = \bar\epsilon^T A \bar\epsilon + 2\bar\epsilon^T B \bar\epsilon' + \bar\epsilon'^T C
\bar\epsilon' + 2\bar\epsilon^T D\bar\epsilon''$ with (Eq. 6.88 to 6.90, p. 296 and 297)

$$
A = V_0^T D_{h\epsilon} + D_{\epsilon\epsilon},\quad B = V_0^T D_{hl} V_0 + D_{l\epsilon}^T V_0,\quad
C = V_{1S}^T \bar D_S + V_0^T D_{ll} V_0
$$

The change to the Timoshenko strains $\bar\epsilon = \bar\epsilon_t + Q\gamma'$ (Eq. 6.91 and 6.92, p. 297) and the
equilibrium equations give (Eq. 6.99, p. 298)

$$
G_s = \left( Q^T A^{-1} C A^{-1} Q \right)^{-1},\qquad Y = B^T A^{-1} Q G_s,\qquad X = A + Y G_s^{-1} Y^T
$$

assembled into the 6 x 6 law in the order eps11 gam12 gam13 kappa1 kappa2 kappa3.

| step | code |
|---|---|
| $D_{hl}V_0$, $D_{hl}^T V_0$, $D_{l\epsilon}$, $V_0^T D_{ll} V_0$ | `sg_assembly:gamma_l_columns` (operator "1" of `kernel_columns`) |
| right-hand side $-D_S$ made orthogonal to the rigid modes $\Psi$ | `sg_constitutive:timoshenko_rhs` |
| $V_{1S}$, projected so that $D_c^T V_1 = 0$ | `sg_constitutive:timoshenko` |
| $B$, symmetric $C$, then $G_s$, $Y$, $X$ (Eq. 6.99) | `sg_constitutive:timoshenko_from_blocks` |
| aperiodic (tapered) SG, $V_0$ and $V_1$ with Dirichlet ends | `sg_constitutive:tapered_timoshenko` |

In `timoshenko_from_blocks` the matrix `Q_base` has the two nonzero rows $(0, -1)$ and $(1, 0)$ for
$\kappa_{12}, \kappa_{13}$, the $Q$ of Eq. 6.92.

## Reissner-Mindlin plate

The plate route follows Yu, MSG, sec. 5.6.2 (p. 267 to 270), and the discrete form of W. Yu, D. H. Hodges and
V. V. Volovoi 2002 ({ref}`Yu, Hodges and Volovoi 2002 <ref-yu2002>`). With the two macro directions, the first-order fluctuations $V_{11}$,
$V_{12}$ solve

$$
E\,[V_{11}\ V_{12}] = -[\bar D_1\ \bar D_2],\qquad
\bar D_\alpha = D_{hl\alpha}V_0 - D_{hl\alpha}^T V_0 - D_{l\alpha\epsilon}
$$

(`sg_constitutive:rm_first_order_rhs`, solve in `sg_homo:homo_solid`). The second-order energy blocks are
$H_{11}, H_{12}, H_{22}$ (`sg_constitutive:rm_H_blocks`), the $B, C, D$ of Eq. 5.203 (p. 269). With
$\bar\epsilon = R - D_1\gamma_{,1} - D_2\gamma_{,2}$ (Eq. 5.205) the remainder

$$
U^* = R_{,1}^T \mathcal B R_{,1} + 2R_{,1}^T \mathcal C R_{,2} + R_{,2}^T \mathcal D R_{,2},\quad
\mathcal B = B + A D_1 G_s^{-1} D_1^T A,\ \dots
$$

(Eq. 5.210 and 5.211, p. 269.)

cannot be made zero for a general laminate, and MSG chooses $G_s$ to make it smallest (p. 270).

**The least-squares fit as implemented** (`sg_constitutive:rm_reduction`). The unknowns are the three entries of
the symmetric compliance $X = G_s^{-1}$ and two 2 x 6 matrices $c_1, c_2$ of in-plane kernel constants added to
$V_{11}, V_{12}$, 27 unknowns in all. The 144 entries of the 12 x 12 block matrix

$$
\begin{bmatrix} H_{11} + AD_1XD_1^TA + c_1^TS_1 + S_1^Tc_1 & H_{12} + AD_1XD_2^TA + c_1^TS_2 + S_1^Tc_2\\
\cdot & H_{22} + AD_2XD_2^TA + c_2^TS_2 + S_2^Tc_2 \end{bmatrix}
$$

are driven to zero in the least-squares sense, with equal weights, through an SVD of the column-scaled 144 x 27
matrix with the cut-off `LS_RCOND`. $S_\alpha$ are the in-plane translation parts of $\bar D_\alpha$
(`rm_H_blocks`). The law is $\mathrm{blkdiag}(A, G_s)$, 8 x 8 (`sg_constitutive:rm_plate_law`), and a non-positive
$X$ is refused. The returned $V_1 = [\bar V_{11}\ \bar V_{12}]$ carries the kernel constants
(`sg_constitutive:rm_v1bar`). Since SPEC UPDATE 41 the fit runs in the units of the solve (unit-free).
