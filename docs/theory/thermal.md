# Thermal expansion and heat conduction

## Thermal expansion

The material law with a temperature change $\Delta T$ is $\sigma = C(\epsilon - \alpha\Delta T)$ (Yu, MSG,
sec. 3.3.6, Eq. 3.130), with $\alpha$ the CTE column $\lfloor \alpha_{11}\ \alpha_{22}\ \alpha_{33}\ 2\alpha_{23}\
2\alpha_{13}\ 2\alpha_{12} \rfloor^T$ turned to the SG axes as the stiffness is (Eq. 3.128 and 3.132,
`sg_constitutive:rotate_cte`, `rotate_cte_with_matrix`). The MSG sections of the book (sec. 4.11.3 and Ch. 7) carry
no thermal term. OpenSG adds it in the same discrete form: the free thermal strain $\alpha\Delta T$ enters the
energy of Eq. 7.51 next to $\Gamma_\epsilon\bar\epsilon$, which adds one more column to the classical solve,

$$
D_{h\alpha} = \langle\langle (\Gamma_h S)^T C \alpha \rangle\rangle,\quad
D_{\epsilon\alpha} = \langle\langle \Gamma_\epsilon^T C \alpha \rangle\rangle,\quad
E V_\alpha = -D_{h\alpha}
$$

and the thermal stress resultants per unit temperature

$$
\beta = \frac{1}{\omega}\left( D_{\epsilon\alpha} + D_{h\epsilon}^T V_\alpha \right)
$$

(`sg_assembly:thermal_columns`, `sg_assembly:thermal_direct`, `sg_constitutive:thermal_entries`, the column is
scaled by the largest $|\alpha|$ and scaled back). The reciprocity $D_{\epsilon\alpha} + V_0^T D_{h\alpha}$ gives
the same $\beta$ to round-off, and its relative difference is kept as `reciprocity`
(`sg_constitutive:thermal_reciprocity`).

| model | output | code |
|---|---|---|
| solid | $\beta$ and the effective CTE $\bar C^{-1}\beta$ | `thermal_entries` (`cte_eff`, `beta_eff`) |
| plate | $N^T, M^T$ per unit temperature (the $N_T, M_T$ of Yu, MSG, sec. 5.4.5, Eq. 5.58 to 5.60) and the thermal strains $\bar C^{-1}\beta$ | `thermal_const_law("plate")`, RM: `"plate_rm"` with $Q^T = 0$ |
| beam | $F_1^T, M_1^T, M_2^T, M_3^T$ and the thermal strains | `thermal_const_law("beam_eb")`, Timoshenko: `"beam_timo"` with zero shear entries |

## Heat conduction

For `n_model: 3` and a `conductivity` in every material, OpenSG computes the effective conductivity by the same
variational structure with a scalar temperature fluctuation $\theta = S V$ and the macro temperature gradient
$\bar g$ in place of $\bar\epsilon$. The book has no conduction chapter (a search of its text for "conductivity"
finds none), so the formula is stated here as implemented:

$$
E_\theta = \langle\langle (\nabla S)^T k\, \nabla S\rangle\rangle,\quad
D_{hg} = \langle\langle (\nabla S)^T k \rangle\rangle,\quad
D_{gg} = \langle\langle k \rangle\rangle,\quad
E_\theta V = -D_{hg},\quad
\bar k = \frac{1}{\omega}\left( D_{gg} + V^T D_{hg}\right)
$$

with $\langle\theta\rangle = 0$ as the one Lagrange row (`sg_assembly:_conduction_elements`,
`sg_assembly:conduction_system`, `sg_constitutive:conductivity_law`, solve in `sg_homo:homo_solid`). The
conductivity tensor is turned to the SG axes as $M^T k M$ (`sg_utilities:_conductivity_ess`).

## Thermal dehomogenization

A load case with `dT` adds $V_\alpha\Delta T$ to the fluctuation and $-C\alpha\Delta T$ to the stress, and a case with
`grad` gives the local temperature gradient and heat flux (`sg_dehom:temperature_fluctuations`,
`sg_dehom:_batch_heat`).
