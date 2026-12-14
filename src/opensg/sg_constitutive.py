"""sg_constitutive.py -- constitutive-law algebra of the SG from block products (no solve, no assembly).

D_bar_hh:          macro-strain energy block (H, H)
Dhe_uh:            macro columns of the fluctuation equations (n, H)
V0_uh:             fluctuation columns of the classical solve (n, H)
omega:             SG measure the law is divided by (float)
kind:              thermal law kind, "plate" | "plate_rm" | "beam_eb" | "beam_timo" (str)
const_law_hh:      constitutive law (H, H)
beta_h:            thermal stress resultants per unit temperature (H,)
row_h, col_h:      temperature row and column of the reduction (H,)
DhlV0_uh:          beam D_hl V0 (n, 4)
DhlTV0_uh:         beam D_hl^T V0 (n, 4)
Dle_uh:            beam l-e block (n, 4)
Psi_ur, Dc_ur:     beam rigid-body rows (n, 4)
V1s_raw_uh:        beam first-order solution before its projection (n, 4)
D_eff_hh:          Euler-Bernoulli law (4, 4)
V0DllV0_hh:        beam V0^T D_ll V0 (4, 4)
DhlTV0Dle_uh:      beam DhlTV0 + Dle (n, 4)
B_tim_hh, C_tim_hh:  beam coupling and symmetric energy blocks of the Timoshenko reduction (4, 4)
Dhl1V0_uh, Dhl1TV0_uh, Dhl2V0_uh, Dhl2TV0_uh:  plate D_hla V0 and D_hla^T V0 (n, 6)
Dl1e_uh, Dl2e_uh:  plate l-e blocks (n, 6)
Dl11V0_uh, Dl12V0_uh, Dl22V0_uh:  plate D_lab V0 (n, 6)
D1bar_uh, D2bar_uh:  right-hand sides of the plate first-order warping (n, 6)
V11_uh, V12_uh:    plate first-order warping (n, 6)
A6_hh:             classical plate law [N11 N22 N12 M11 M22 M12] (6, 6)
H11_hh, H12_hh, H22_hh:  plate second-order energy blocks (6, 6)
S1_th, S2_th:      plate constraint couplings (2, 6)
c1_th, c2_th:      kernel constants of the least-squares solution (2, 6)
V1_uh:             first-order fluctuation columns (n, 4) beam, (n, 12) plate
L:                 length of a tapered SG along its beam axis, or the length unit of the solve (float)
n_model:           macro model, 1 beam, 2 plate, 3 solid (int)
refined:           0 classical, 1 refined (int)
X_uh:              classical solve, the thermal column last when there is one (n, H) or (n, H + 1)
thermal_cols:      thermal columns of sg_assembly.thermal_columns {a_ref, Dha, Dea} (dict)
Dgg_ss, Dhg_us:    conduction blocks of sg_assembly.conduction_system (3, 3), (m, 3)
V_us:              temperature fluctuation columns (m, 3)
material:          material block of the SG, with `cte` of 1, 3 or 6 values (dict)
a_s:               CTE column a11 a22 a33 2a23 2a13 2a12 (6,)
angle:             ply angle about y3 in degrees, fiber at +angle (float)
R_f:               element frame, flattened direction cosines (9,)
k_v:               conductivity as the yaml gives it, k11 | k11 k22 k33 | k11 k22 k33 k23 k13 k12 (1,), (3,) or (6,)
k_ss:              conductivity tensor (3, 3)
R_ij:              direction cosines, column j the material axis j in the global axes (..., 3, 3)
angle_e:           ply angle of each element in degrees (E,)
sg:                SG, the density of each material, a shell SG also its sections (sg_types.SG)
points_vd:         nodes in the macro axes (V, d)
cells:             elements, node lists in gmsh order (E, N)
normal_ed:         shell wall normal e3, None for a solid SG (E, d)
sec_e:             shell section of each element (E,)
ref:               shell wall reference, 0 OML, 0.5 mid-surface, 1 IML (float)
B_aa:              compliance block in the user axes x2, x3 (2, 2)
thickness:         plate thickness (float)
x:                 a length or a modulus the solve is scaled by (float)
res:               result dict of a solve in the scaled units (dict)
E:                 stiffness unit of the solve (float)
row_length:        length power of each fluctuation row, 1 a displacement, 0 a rotation (float or (n,))
"""
import numpy as np

import jax
import jax.numpy as jnp
from opensg.sg_errors import InputError, MeshError


LS_RCOND = 1e-12          # truncated-SVD cutoff of the U* least squares
PRINCIPAL_RTOL = 1e-10    # two principal mass inertias are equal when they differ by less than this x (i22 + i33)
MASS_GAUSS_Q8 = 4         # Gauss-Legendre points per direction on the 8-node quad (the rule basix gives the 9-node quad)

_D1_SG = np.zeros((6, 2))
_D1_SG[3, 0] = _D1_SG[5, 1] = 1.0
_D2_SG = np.zeros((6, 2))
_D2_SG[4, 1] = _D2_SG[5, 0] = 1.0


def classical(D_bar_hh, Dhe_uh, V0_uh, omega=1.0):
    """Classical constitutive law of the SG.

    Parameters
    ----------
    D_bar_hh : array, shape (H, H)
        Macro-strain energy block.
    Dhe_uh : array, shape (n, H)
        Macro columns of the fluctuation equations.
    V0_uh : array, shape (n, H)
        Classical fluctuation columns.
    omega : float
        SG measure.

    Returns
    -------
    jax.Array, shape (H, H)
        (D_bar + V0^T Dhe) / omega.
    """
    V0Dhe_hh = jnp.einsum('ni,nj->ij', jnp.asarray(V0_uh), jnp.asarray(Dhe_uh))
    return (D_bar_hh + V0Dhe_hh) / omega


@jax.jit
def timoshenko_rhs(DhlV0_uh, DhlTV0_uh, Dle_uh, Psi_ur, Dc_ur):
    """Right-hand side of the beam first-order solve, orthogonal to the rigid-body rows.

    Parameters
    ----------
    DhlV0_uh, DhlTV0_uh : jax.Array, shape (n, 4)
        D_hl V0 and D_hl^T V0.
    Dle_uh : jax.Array, shape (n, 4)
        l-e block.
    Psi_ur, Dc_ur : jax.Array, shape (n, 4)
        Rigid-body rows.

    Returns
    -------
    bb_uh : jax.Array, shape (n, 4)
        Projected right-hand side.
    DhlTV0Dle_uh : jax.Array, shape (n, 4)
        DhlTV0 + Dle.
    """
    DhlTV0Dle_uh = DhlTV0_uh + Dle_uh
    b_raw_uh = DhlV0_uh - DhlTV0Dle_uh
    PsiTDc_inv_rr = jnp.linalg.inv(Psi_ur.T @ Dc_ur)
    bb_uh = (Dc_ur @ (PsiTDc_inv_rr @ (Psi_ur.T @ b_raw_uh))) - b_raw_uh
    return bb_uh, DhlTV0Dle_uh


@jax.jit
def timoshenko_from_blocks(D_eff_hh, B_tim_hh, C_tim_hh):
    """Timoshenko beam law from the Euler-Bernoulli law and the two first-order blocks.

    Parameters
    ----------
    D_eff_hh : jax.Array, shape (4, 4)
        Euler-Bernoulli law.
    B_tim_hh : jax.Array, shape (4, 4)
        Coupling block.
    C_tim_hh : jax.Array, shape (4, 4)
        Symmetric energy block.

    Returns
    -------
    jax.Array, shape (6, 6)
        Timoshenko law in the order [eps11 gam12 gam13 kap1 kap2 kap3].
    """
    A_inv_hh = jnp.linalg.inv(D_eff_hh)
    Q_base_ht = jnp.array([[0.0, 0.0], [0.0, 0.0], [0.0, -1.0], [1.0, 0.0]],
                          dtype=jnp.float64)       # the 2 shears in the 4 classical modes
    Q_tim_ht = A_inv_hh @ Q_base_ht
    G_inv_tt = Q_tim_ht.T @ (C_tim_hh - B_tim_hh.T @ A_inv_hh @ B_tim_hh) @ Q_tim_ht
    G_tim_tt = jnp.linalg.inv(G_inv_tt)
    Y_tim_ht = B_tim_hh.T @ Q_tim_ht @ G_tim_tt
    A_tim_hh = D_eff_hh + Y_tim_ht @ G_inv_tt @ Y_tim_ht.T

    D_tim_ss = jnp.zeros((6, 6), dtype=jnp.float64)
    D_tim_ss = D_tim_ss.at[0, 3:6].set(A_tim_hh[0, 1:4])
    D_tim_ss = D_tim_ss.at[0, 1:3].set(Y_tim_ht[0, :])
    D_tim_ss = D_tim_ss.at[0, 0].set(A_tim_hh[0, 0])
    D_tim_ss = D_tim_ss.at[3:6, 3:6].set(A_tim_hh[1:4, 1:4])
    D_tim_ss = D_tim_ss.at[3:6, 1:3].set(Y_tim_ht[1:4, :])
    D_tim_ss = D_tim_ss.at[3:6, 0].set(A_tim_hh[1:4, 0])
    D_tim_ss = D_tim_ss.at[1:3, 1:3].set(G_tim_tt)
    D_tim_ss = D_tim_ss.at[1:3, 3:6].set(Y_tim_ht.T[:, 1:4])
    D_tim_ss = D_tim_ss.at[1:3, 0].set(Y_tim_ht.T[:, 0])
    return D_tim_ss


@jax.jit
def timoshenko(V1s_raw_uh, V0_uh, D_eff_hh, V0DllV0_hh, DhlV0_uh, DhlTV0Dle_uh, Psi_ur, Dc_ur):
    """Timoshenko beam law of a periodic SG from the projected first-order solution.

    Parameters
    ----------
    V1s_raw_uh : jax.Array, shape (n, 4)
        First-order solution before its projection.
    V0_uh : jax.Array, shape (n, 4)
        Classical fluctuation columns.
    D_eff_hh : jax.Array, shape (4, 4)
        Euler-Bernoulli law.
    V0DllV0_hh : jax.Array, shape (4, 4)
        V0^T D_ll V0.
    DhlV0_uh, DhlTV0Dle_uh : jax.Array, shape (n, 4)
        D_hl V0 and DhlTV0 + Dle.
    Psi_ur, Dc_ur : jax.Array, shape (n, 4)
        Rigid-body rows.

    Returns
    -------
    D_tim_ss : jax.Array, shape (6, 6)
        Timoshenko law [eps11 gam12 gam13 kap1 kap2 kap3].
    B_tim_hh, C_tim_hh : jax.Array, shape (4, 4)
        Coupling and symmetric energy blocks.
    V1s_uh : jax.Array, shape (n, 4)
        Projected first-order solution.
    """
    DcTPsi_inv_rr = jnp.linalg.inv(Dc_ur.T @ Psi_ur)
    V1s_uh = V1s_raw_uh - (Psi_ur @ (DcTPsi_inv_rr @ (Dc_ur.T @ V1s_raw_uh)))
    B_tim_hh = DhlTV0Dle_uh.T @ V0_uh
    C_raw_hh = V0DllV0_hh + V1s_uh.T @ (DhlV0_uh + DhlTV0Dle_uh)
    C_tim_hh = 0.5 * (C_raw_hh + C_raw_hh.T)
    return timoshenko_from_blocks(D_eff_hh, B_tim_hh, C_tim_hh), B_tim_hh, C_tim_hh, V1s_uh


def rm_first_order_rhs(Dhl1V0_uh, Dhl1TV0_uh, Dl1e_uh, Dhl2V0_uh, Dhl2TV0_uh, Dl2e_uh):
    """Right-hand sides of the plate first-order warping.

    Parameters
    ----------
    Dhl1V0_uh, Dhl1TV0_uh, Dl1e_uh : array, shape (n, 6)
        D_hl1 V0, D_hl1^T V0 and the l1-e block.
    Dhl2V0_uh, Dhl2TV0_uh, Dl2e_uh : array, shape (n, 6)
        The same for direction 2.

    Returns
    -------
    D1bar_uh, D2bar_uh : array, shape (n, 6)
        Right-hand sides of directions 1 and 2.
    """
    D1bar_uh = (Dhl1V0_uh - Dhl1TV0_uh) - Dl1e_uh
    D2bar_uh = (Dhl2V0_uh - Dhl2TV0_uh) - Dl2e_uh
    return D1bar_uh, D2bar_uh


def _kernel(n_u):
    """Rigid translations of the reduced dofs.

    Parameters
    ----------
    n_u : int
        Number of dofs, 3 per node.

    Returns
    -------
    numpy.ndarray, shape (n_u, 3)
        One column per translation.
    """
    kernel_ud = np.zeros((n_u, 3))
    kernel_ud[0::3, 0] = kernel_ud[1::3, 1] = kernel_ud[2::3, 2] = 1.0
    return kernel_ud


def rm_H_blocks(V0_uh, Dl11V0_uh, Dl12V0_uh, Dl22V0_uh, D1bar_uh, D2bar_uh, V11_uh, V12_uh):
    """Second-order energy blocks and constraint couplings of the refined plate.

    Parameters
    ----------
    V0_uh : array, shape (n, 6)
        Classical fluctuation columns.
    Dl11V0_uh, Dl12V0_uh, Dl22V0_uh : array, shape (n, 6)
        D_lab V0.
    D1bar_uh, D2bar_uh : array, shape (n, 6)
        Right-hand sides of the first-order warping.
    V11_uh, V12_uh : array, shape (n, 6)
        First-order warping.

    Returns
    -------
    H11_hh, H12_hh, H22_hh : array, shape (6, 6)
        Second-order energy blocks.
    S1_th, S2_th : array, shape (2, 6)
        Constraint couplings.
    """
    H11_hh = V0_uh.T @ Dl11V0_uh + D1bar_uh.T @ V11_uh
    H12_hh = V0_uh.T @ Dl12V0_uh + 0.5 * (D1bar_uh.T @ V12_uh + V11_uh.T @ D2bar_uh)
    H22_hh = V0_uh.T @ Dl22V0_uh + D2bar_uh.T @ V12_uh
    kernel_ud = _kernel(D1bar_uh.shape[0])
    S1_th = (kernel_ud.T @ D1bar_uh)[:2]
    S2_th = (kernel_ud.T @ D2bar_uh)[:2]
    return H11_hh, H12_hh, H22_hh, S1_th, S2_th


def rm_reduction(A6_hh, H11_hh, H12_hh, H22_hh, S1_th, S2_th):
    """Least-squares reduction of the refined plate energy to the transverse-shear law.

    Parameters
    ----------
    A6_hh : array, shape (6, 6)
        Classical plate law.
    H11_hh, H12_hh, H22_hh : array, shape (6, 6)
        Second-order energy blocks.
    S1_th, S2_th : array, shape (2, 6)
        Constraint couplings.

    Returns
    -------
    G_tt : numpy.ndarray, shape (2, 2)
        Transverse-shear law.
    X_tt : numpy.ndarray, shape (2, 2)
        Transverse-shear compliance, the inverse of G_tt.
    ev_min : float
        Smallest eigenvalue of X_tt.
    Ustar_rel : float
        Relative residual of the least squares.
    c1_th, c2_th : numpy.ndarray, shape (2, 6)
        Kernel constants.
    """
    H11_hh = 0.5 * (H11_hh + H11_hh.T)
    H22_hh = 0.5 * (H22_hh + H22_hh.T)
    H_kk = np.block([[H11_hh, H12_hh], [H12_hh.T, H22_hh]])
    AD1_ht = A6_hh @ _D1_SG
    AD2_ht = A6_hh @ _D2_SG

    def blocks(X_tt, c1_th, c2_th, with_H=True):
        """Residual matrix of one trial solution.

        Parameters
        ----------
        X_tt : numpy.ndarray, shape (2, 2)
            Trial compliance.
        c1_th, c2_th : numpy.ndarray, shape (2, 6)
            Trial kernel constants.
        with_H : bool
            Add the energy blocks.

        Returns
        -------
        numpy.ndarray, shape (12, 12)
            Residual matrix.
        """
        h11, h12, h22 = (H11_hh, H12_hh, H22_hh) if with_H else (0.0, 0.0, 0.0)
        B_hh = h11 + AD1_ht @ X_tt @ AD1_ht.T + c1_th.T @ S1_th + S1_th.T @ c1_th
        C_hh = h12 + AD1_ht @ X_tt @ AD2_ht.T + c1_th.T @ S2_th + S1_th.T @ c2_th
        D_hh = h22 + AD2_ht @ X_tt @ AD2_ht.T + c2_th.T @ S2_th + S2_th.T @ c2_th
        return np.block([[B_hh, C_hh], [C_hh.T, D_hh]])

    # 144 equations, equal weights, 27 unknowns, columns formed without H
    b0_x = -H_kk.ravel()
    cols = []
    for j in range(27):
        p_y = np.zeros(27)
        p_y[j] = 1.0
        Xj_tt = np.array([[p_y[0], p_y[1]], [p_y[1], p_y[2]]])
        cols.append(blocks(Xj_tt, p_y[3:15].reshape(2, 6),
                           p_y[15:27].reshape(2, 6), with_H=False).ravel())
    A_xy = np.stack(cols, axis=1)
    cs_y = np.linalg.norm(A_xy, axis=0)
    cs_y = np.where(cs_y == 0, 1.0, cs_y)
    U_xy, sig_y, Vt_yy = np.linalg.svd(A_xy / cs_y, full_matrices=False)
    ok_y = sig_y > LS_RCOND * sig_y[0]
    sig_inv_y = np.where(ok_y, 1.0 / np.where(ok_y, sig_y, 1.0), 0.0)
    sol_y = (Vt_yy.T @ (sig_inv_y * (U_xy.T @ b0_x))) / cs_y
    X_tt = np.array([[sol_y[0], sol_y[1]], [sol_y[1], sol_y[2]]])
    c1_th = sol_y[3:15].reshape(2, 6)
    c2_th = sol_y[15:27].reshape(2, 6)
    res_kk = blocks(X_tt, c1_th, c2_th)
    Ustar_rel = np.linalg.norm(res_kk) / (np.linalg.norm(H_kk) + 1e-30)
    ev_min = float(np.linalg.eigvalsh(X_tt).min())
    G_tt = np.linalg.inv(X_tt)
    return G_tt, X_tt, ev_min, Ustar_rel, c1_th, c2_th


def rm_v1bar(V11_uh, V12_uh, c1_th, c2_th):
    """First-order warping plus the in-plane kernel constants.

    Parameters
    ----------
    V11_uh, V12_uh : array, shape (n, 6)
        First-order warping.
    c1_th, c2_th : array, shape (2, 6)
        Kernel constants of rm_reduction.

    Returns
    -------
    V11bar_uh, V12bar_uh : numpy.ndarray, shape (n, 6)
        Warping with the constants added.
    """
    kernel_ud = _kernel(V11_uh.shape[0])
    c1_dh = np.zeros((3, 6))
    c1_dh[:2] = c1_th
    c2_dh = np.zeros((3, 6))
    c2_dh[:2] = c2_th
    return V11_uh + kernel_ud @ c1_dh, V12_uh + kernel_ud @ c2_dh


THERMAL_LABELS = {
    "plate": (("N11T", "N22T", "N12T", "M11T", "M22T", "M12T"),
              ("alpha11", "alpha22", "2alpha12", "kappa11T", "kappa22T",
               "2kappa12T")),
    "plate_rm": (("N11T", "N22T", "N12T", "M11T", "M22T", "M12T", "Q1T",
                  "Q2T"),
                 ("alpha11", "alpha22", "2alpha12", "kappa11T", "kappa22T",
                  "2kappa12T", "gamma13T", "gamma23T")),
    "beam_eb": (("F1T", "M1T", "M2T", "M3T"),
                ("alpha11", "kappa1T", "kappa2T", "kappa3T")),
    "beam_timo": (("F1T", "F2T", "F3T", "M1T", "M2T", "M3T"),
                  ("alpha11", "gamma12T", "gamma13T", "kappa1T", "kappa2T",
                   "kappa3T")),
}


def thermal_reciprocity(row_h, col_h):
    """Relative difference of the temperature row and column.

    Parameters
    ----------
    row_h, col_h : array, shape (H,)
        Temperature row and column of the reduction.

    Returns
    -------
    float
        ``|row - col| / |row|``.
    """
    return float(np.linalg.norm(np.asarray(row_h, float) - np.asarray(col_h, float))
                 / max(np.linalg.norm(np.asarray(row_h, float)), 1e-300))


def thermal_const_law(kind, const_law_hh, beta_h, reciprocity):
    """Thermal resultants and free thermal strains of the SG.

    Parameters
    ----------
    kind : str
        "plate", "plate_rm", "beam_eb" or "beam_timo".
    const_law_hh : array, shape (H, H)
        Constitutive law.
    beta_h : array, shape (H,)
        Thermal stress resultants per unit temperature.
    reciprocity : float
        Value of thermal_reciprocity.

    Returns
    -------
    dict
        model (str), resultants (H,), strains (H,) = const_law^-1 beta, resultant_labels (H,) str,
        strain_labels (H,) str, reciprocity (float).
    """
    beta_h = np.asarray(beta_h, float)
    res_labels, strain_labels = THERMAL_LABELS[kind]
    return {"model": kind, "resultants": beta_h,
            "strains": np.linalg.solve(np.asarray(const_law_hh, float), beta_h),
            "resultant_labels": res_labels, "strain_labels": strain_labels,
            "reciprocity": float(reciprocity)}


def rm_plate_law(A6_hh, H11_hh, H12_hh, H22_hh, S1_th, S2_th, V11_uh, V12_uh):
    """Reissner-Mindlin plate law and first-order fluctuation columns.

    Parameters
    ----------
    A6_hh : array, shape (6, 6)
        Classical plate law.
    H11_hh, H12_hh, H22_hh : array, shape (6, 6)
        Second-order energy blocks.
    S1_th, S2_th : array, shape (2, 6)
        Constraint couplings.
    V11_uh, V12_uh : array, shape (n, 6)
        First-order warping.

    Returns
    -------
    ABDG_hh : numpy.ndarray, shape (8, 8)
        [A6 0, 0 G] law.
    V1_uh : numpy.ndarray, shape (n, 12)
        [V11bar V12bar].

    Raises
    ------
    MeshError
        The transverse-shear compliance is not positive definite.
    """
    G_tt, _, ev_min, _, c1_th, c2_th = rm_reduction(A6_hh, H11_hh, H12_hh, H22_hh, S1_th, S2_th)
    if not ev_min > 0.0:
        raise MeshError("the transverse-shear compliance of this plate SG is not positive definite "
                        "(smallest eigenvalue %.3e): no Reissner-Mindlin law" % ev_min)
    ABDG_hh = np.zeros((8, 8))
    ABDG_hh[:6, :6], ABDG_hh[6:, 6:] = A6_hh, G_tt
    return ABDG_hh, np.hstack(rm_v1bar(V11_uh, V12_uh, c1_th, c2_th))


def tapered_timoshenko(D_eff_hh, V0_uh, V1_uh, DhlV0_uh, DhlTV0Dle_uh, V0DllV0_hh, L):
    """Timoshenko beam law of a tapered SG.

    Parameters
    ----------
    D_eff_hh : array, shape (4, 4)
        Euler-Bernoulli law per unit length.
    V0_uh, V1_uh : array, shape (n, 4)
        Dirichlet solutions.
    DhlV0_uh, DhlTV0Dle_uh : array, shape (n, 4)
        D_hl V0 and DhlTV0 + Dle.
    V0DllV0_hh : array, shape (4, 4)
        V0^T D_ll V0.
    L : float
        Length of the SG along the beam axis.

    Returns
    -------
    jax.Array, shape (6, 6)
        Timoshenko law [eps11 gam12 gam13 kap1 kap2 kap3].
    """
    C_tim_hh = V0DllV0_hh + V1_uh.T @ (DhlV0_uh + DhlTV0Dle_uh)
    return timoshenko_from_blocks(D_eff_hh, DhlTV0Dle_uh.T @ V0_uh / L, 0.5 * (C_tim_hh + C_tim_hh.T) / L)


def thermal_entries(n_model, refined, const_law_hh, Dhe_uh, X_uh, thermal_cols, omega):
    """Thermal entries of the result dict.

    Parameters
    ----------
    n_model : int
        1 beam, 2 plate, 3 solid.
    refined : int
        0 classical, 1 refined.
    const_law_hh : array, shape (H, H)
        Constitutive law.
    Dhe_uh : array, shape (n, H)
        Macro columns of the fluctuation equations.
    X_uh : array, shape (n, H + 1)
        Classical solve with the thermal column last, (n, H) when every cte is zero.
    thermal_cols : dict
        sg_assembly.thermal_columns, a_ref (float), Dha (n, 1) or None, Dea (H,).
    omega : float
        SG measure.

    Returns
    -------
    dict
        Solid: beta_eff (6,), cte_eff (6,). Plate and beam: thermal, the dict of thermal_const_law.
    """
    n_h = Dhe_uh.shape[1]
    beta_h, reciprocity = np.zeros(n_h), 0.0
    if thermal_cols["Dha"] is not None:
        row_h = thermal_cols["Dea"] + Dhe_uh.T @ X_uh[:, n_h]
        col_h = thermal_cols["Dea"] + X_uh[:, :n_h].T @ thermal_cols["Dha"][:, 0]
        beta_h, reciprocity = thermal_cols["a_ref"] * np.asarray(row_h) / omega, thermal_reciprocity(row_h, col_h)
    if n_model == 3:
        return dict(beta_eff=beta_h, cte_eff=np.linalg.solve(const_law_hh, beta_h))
    if n_model == 2:
        if refined:
            return dict(thermal=thermal_const_law("plate_rm", const_law_hh, np.concatenate([beta_h, [0.0, 0.0]]),
                                                  reciprocity))
        return dict(thermal=thermal_const_law("plate", const_law_hh, beta_h, reciprocity))
    if refined:
        return dict(thermal=thermal_const_law("beam_timo", const_law_hh,
                                              np.array([beta_h[0], 0.0, 0.0, beta_h[1], beta_h[2], beta_h[3]]),
                                              reciprocity))
    return dict(thermal=thermal_const_law("beam_eb", const_law_hh, beta_h, reciprocity))


def conductivity_law(Dgg_ss, Dhg_us, V_us, omega):
    """Effective conductivity of the SG.

    Parameters
    ----------
    Dgg_ss : array, shape (3, 3)
        Gradient block.
    Dhg_us : array, shape (m, 3)
        Gradient columns of the fluctuation equations.
    V_us : array, shape (m, 3)
        Temperature fluctuation columns.
    omega : float
        SG measure.

    Returns
    -------
    array, shape (3, 3)
        k_eff = (Dgg + V^T Dhg) / omega.
    """
    return (Dgg_ss + V_us.T @ Dhg_us) / omega


# ---- thermal and conduction properties of one material

def cte_column(material):
    """CTE column of one material.

    Parameters
    ----------
    material : dict
        Material block with `cte` of 1, 3 or 6 values.

    Returns
    -------
    numpy.ndarray, shape (6,)
        a11 a22 a33 2a23 2a13 2a12.

    Raises
    ------
    InputError
        `cte` does not hold 1, 3 or 6 values.
    """
    cte_v = np.atleast_1d(np.asarray(material["cte"], float)).ravel()
    if cte_v.size == 1:
        return np.array([cte_v[0], cte_v[0], cte_v[0], 0.0, 0.0, 0.0])
    if cte_v.size == 3:
        return np.array([cte_v[0], cte_v[1], cte_v[2], 0.0, 0.0, 0.0])
    if cte_v.size == 6:
        return cte_v.copy()
    raise InputError("cte needs 1, 3 or 6 values, got %d" % cte_v.size)


def rotate_cte(a_s, angle):
    """CTE column turned by the ply angle about y3, the strain twin of rotate_C.

    Parameters
    ----------
    a_s : array, shape (6,)
        CTE column in the ply axes.
    angle : float
        Ply angle in degrees.

    Returns
    -------
    numpy.ndarray, shape (6,)
        R_eps a, a itself at angle 0.
    """
    if float(angle) == 0.0:
        return np.asarray(a_s, float)
    theta = np.deg2rad(float(angle))
    c, s = np.cos(theta), np.sin(theta)
    cs = c * s
    R_eps_ss = np.array([
        [c ** 2, s ** 2, 0, 0, 0, -cs],
        [s ** 2, c ** 2, 0, 0, 0, cs],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, c, s, 0],
        [0, 0, 0, -s, c, 0],
        [2 * cs, -2 * cs, 0, 0, 0, c ** 2 - s ** 2]])
    return R_eps_ss @ np.asarray(a_s, float)


def rotate_cte_with_matrix(a_s, R_f):
    """CTE column from the element frame to the SG frame.

    Parameters
    ----------
    a_s : array, shape (6,)
        CTE column in the element frame.
    R_f : array, shape (9,)
        Element frame, flattened direction cosines.

    Returns
    -------
    jax.Array, shape (6,)
        CTE column in the SG frame.
    """
    M_dd = jnp.asarray(R_f).reshape(3, 3)
    a_s = jnp.asarray(a_s)
    eps_dd = jnp.array([[a_s[0], 0.5 * a_s[5], 0.5 * a_s[4]],
                        [0.5 * a_s[5], a_s[1], 0.5 * a_s[3]],
                        [0.5 * a_s[4], 0.5 * a_s[3], a_s[2]]])
    g_dd = M_dd.T @ eps_dd @ M_dd
    return jnp.array([g_dd[0, 0], g_dd[1, 1], g_dd[2, 2],
                      2 * g_dd[1, 2], 2 * g_dd[0, 2], 2 * g_dd[0, 1]])


def conductivity_tensor(k_v):
    """Conductivity tensor from the values the yaml gives.

    Parameters
    ----------
    k_v : array_like, shape (1,), (3,) or (6,)
        k11, or k11 k22 k33, or k11 k22 k33 k23 k13 k12.

    Returns
    -------
    numpy.ndarray, shape (3, 3)
        Conductivity tensor.

    Raises
    ------
    InputError
        Not 1, 3 or 6 finite numbers.
    """
    k_v = np.atleast_1d(np.asarray(k_v, float)).ravel()
    if k_v.size not in (1, 3, 6) or not np.all(np.isfinite(k_v)):
        raise InputError("conductivity needs 1, 3 or 6 finite numbers, got %r" % (k_v.tolist(),))
    k_w = {1: np.r_[k_v[0], k_v[0], k_v[0], 0.0, 0.0, 0.0], 3: np.r_[k_v, 0.0, 0.0, 0.0], 6: k_v}[k_v.size]
    return np.array([[k_w[0], k_w[5], k_w[4]], [k_w[5], k_w[1], k_w[3]], [k_w[4], k_w[3], k_w[2]]])


def rotate_conductivity(k_ss, angle):
    """Conductivity tensor turned by the ply angle about y3.

    Parameters
    ----------
    k_ss : array, shape (3, 3)
        Conductivity tensor in the ply axes.
    angle : float
        Ply angle in degrees.

    Returns
    -------
    numpy.ndarray, shape (3, 3)
        Q k Q^T.
    """
    c, s = np.cos(np.deg2rad(float(angle))), np.sin(np.deg2rad(float(angle)))
    Q_ss = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return Q_ss @ k_ss @ Q_ss.T


def voigt_rotation(R_ij):
    """Voigt stress transformation K of direction cosines, material axes to global axes.

    Parameters
    ----------
    R_ij : numpy.ndarray, shape (..., 3, 3)
        Direction cosines, column j the material axis j in the global axes.

    Returns
    -------
    numpy.ndarray, shape (..., 6, 6)
        K, global stress = K material stress, global strain = K(R^T)^T material strain, C global = K C K^T.
    """
    r11, r12, r13 = R_ij[..., 0, 0], R_ij[..., 0, 1], R_ij[..., 0, 2]
    r21, r22, r23 = R_ij[..., 1, 0], R_ij[..., 1, 1], R_ij[..., 1, 2]
    r31, r32, r33 = R_ij[..., 2, 0], R_ij[..., 2, 1], R_ij[..., 2, 2]
    rows = [[r11 ** 2, r12 ** 2, r13 ** 2, 2 * r12 * r13, 2 * r11 * r13, 2 * r11 * r12],
            [r21 ** 2, r22 ** 2, r23 ** 2, 2 * r22 * r23, 2 * r21 * r23, 2 * r21 * r22],
            [r31 ** 2, r32 ** 2, r33 ** 2, 2 * r32 * r33, 2 * r31 * r33, 2 * r31 * r32],
            [r21 * r31, r22 * r32, r23 * r33, r22 * r33 + r23 * r32, r21 * r33 + r23 * r31, r21 * r32 + r22 * r31],
            [r11 * r31, r12 * r32, r13 * r33, r12 * r33 + r13 * r32, r11 * r33 + r13 * r31, r11 * r32 + r12 * r31],
            [r11 * r21, r12 * r22, r13 * r23, r12 * r23 + r13 * r22, r11 * r23 + r13 * r21, r11 * r22 + r12 * r21]]
    return np.stack([np.stack(row, -1) for row in rows], -2)


def ply_rotation(angle_e):
    """Direction cosines of plies turned about y3, fiber at +angle.

    Parameters
    ----------
    angle_e : array_like, shape (E,)
        Ply angles in degrees.

    Returns
    -------
    numpy.ndarray, shape (E, 3, 3)
        Direction cosines.
    """
    t_e = np.deg2rad(np.asarray(angle_e, float))
    c, s, z, o = np.cos(t_e), np.sin(t_e), np.zeros_like(t_e), np.ones_like(t_e)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def _mass_tables(k_dim, n_node, cells):
    """Basis tables of the mass integrals for one element type.

    Parameters
    ----------
    k_dim : int
        Element dimension.
    n_node : int
        Nodes per element.
    cells : list or array, shape (E, n_node)
        Elements in gmsh order.

    Returns
    -------
    phi_qn : numpy.ndarray, shape (Q, n_node)
        Basis values.
    dphi_dxi_qnp : numpy.ndarray, shape (Q, n_node, k_dim)
        Parametric basis gradients.
    W_q : numpy.ndarray, shape (Q,)
        Quadrature weights.
    cells_en : numpy.ndarray, shape (E, n_node)
        Elements in the node order of phi_qn.
    """
    from opensg.sg_elements import element, shell_basis
    from opensg.sg_mesh import fe_tables, to_basix_order
    if element(k_dim, n_node)["basix"] is None:             # no solid basis (serendipity quad): the shell basis
        xi_g, w_g = np.polynomial.legendre.leggauss(MASS_GAUSS_Q8)
        phi_qn, dphi_dxi_qnp = shell_basis(n_node, np.array([(a, b) for b in xi_g for a in xi_g]))
        return phi_qn, dphi_dxi_qnp, np.outer(w_g, w_g).ravel(), np.asarray(cells)
    phi_qn, dphi_dxi_qnp, W_q = (np.asarray(a) for a in fe_tables(k_dim, n_node, hi=True))
    return phi_qn, dphi_dxi_qnp, W_q, np.asarray(to_basix_order(jnp.asarray(cells), k_dim, n_node))


def mass_law(n_model, omega, sg, points_vd, cells, normal_ed=None, sec_e=None, ref=0.0):
    """Mass matrix and mass properties of the SG.

    Parameters
    ----------
    n_model : int
        1 beam, 2 plate, 3 solid.
    omega : float
        SG measure.
    sg : SG
        SG, materials with density, a shell SG also its sections.
    points_vd : array, shape (V, d)
        Nodes in the macro axes.
    cells : list, shape (E, N)
        Elements, node lists in gmsh order.
    normal_ed : array, shape (E, d), optional
        Shell wall normal e3, None for a solid SG.
    sec_e : array, shape (E,), optional
        Shell section of each element.
    ref : float
        Shell wall reference, 0 OML, 0.5 mid-surface, 1 IML.

    Returns
    -------
    dict
        Beam: mass (6, 6) about the SG origin, mass_center (2,) x2 x3, mass_per_length, i11, i22, i33 principal
        about the mass center, angle of the principal axes from x2 in degrees, principal_equal (bool),
        gyration_radius (floats).
        Plate: mass (6, 6), mass_center (float, x3), mass_per_area, i11 (floats).
        Solid: density (float).
    """
    x_vd = np.asarray(points_vd, float)
    n_d = x_vd.shape[1]
    materials = sg.materials
    if normal_ed is None:
        rho_e = np.array([float(materials[int(m)].get("density", materials[int(m)].get("rho", 0.0)) or 0.0)
                          for m in np.asarray(sg.mat_id)])
    else:
        rho_of = {str(m["name"]): float(m.get("density", 0.0) or 0.0) for m in materials}
        walls = []
        for s in sg.sections:
            t_l = np.array([float(p[1]) for p in s["layup"]])
            walls.append((np.concatenate([[0.0], np.cumsum(t_l)]) - float(ref) * t_l.sum(),
                          np.array([rho_of[str(p[0])] for p in s["layup"]])))
    zeta_g, w_zeta_g = np.polynomial.legendre.leggauss(2)
    mass, S_d, I_dd = 0.0, np.zeros(n_d), np.zeros((n_d, n_d))
    n_node_e = np.array([len(c) for c in cells])
    for n_node in sorted(set(n_node_e.tolist())):
        idx_e = np.flatnonzero(n_node_e == n_node)
        k_dim = n_d if normal_ed is None else n_d - 1
        phi_qn, dphi_dxi_qnp, W_q, cells_en = _mass_tables(k_dim, n_node, [cells[i] for i in idx_e])
        x_end = x_vd[cells_en]
        J_eqpd = np.einsum("qnk,end->eqkd", dphi_dxi_qnp, x_end)
        dA_eq = W_q * np.sqrt(np.linalg.det(np.einsum("eqkd,eqld->eqkl", J_eqpd, J_eqpd)))
        x_eqd = np.einsum("qn,end->eqd", phi_qn, x_end)
        if normal_ed is None:
            pts, wts = [x_eqd], [rho_e[idx_e, None] * dA_eq]
        else:
            n_ed, s_e, pts, wts = np.asarray(normal_ed, float)[idx_e], np.asarray(sec_e)[idx_e], [], []
            if k_dim == 2:                                  # surface: the normal at each point, on the side of e3
                n_eqd = np.cross(J_eqpd[:, :, 0, :], J_eqpd[:, :, 1, :])
                n_eqd = n_eqd / np.linalg.norm(n_eqd, axis=2, keepdims=True)
                n_eqd = n_eqd * np.where(np.einsum("eqd,ed->eq", n_eqd, n_ed) < 0.0, -1.0, 1.0)[:, :, None]
            else:
                n_eqd = n_ed[:, None, :]
            for s in np.unique(s_e):
                on_e = s_e == s
                faces_z, rho_l = walls[s]
                for j in range(len(rho_l)):
                    for zeta, w_zeta in zip(zeta_g, w_zeta_g):
                        z = 0.5 * (faces_z[j] + faces_z[j + 1]) + 0.5 * (faces_z[j + 1] - faces_z[j]) * zeta
                        pts.append(x_eqd[on_e] + z * n_eqd[on_e])
                        wts.append(rho_l[j] * 0.5 * (faces_z[j + 1] - faces_z[j]) * w_zeta * dA_eq[on_e])
        for p_eqd, w_eq in zip(pts, wts):
            mass += w_eq.sum()
            S_d += np.einsum("eq,eqd->d", w_eq, p_eqd)
            I_dd += np.einsum("eq,eqi,eqj->ij", w_eq, p_eqd, p_eqd)
    mass, S_d, I_dd = mass / omega, S_d / omega, I_dd / omega
    if n_model == 3:
        return {"density": mass}
    M_ss = np.zeros((6, 6))
    M_ss[0, 0] = M_ss[1, 1] = M_ss[2, 2] = mass
    if n_model == 2:
        s3, i = S_d[-1], I_dd[-1, -1]
        M_ss[0, 4] = M_ss[4, 0] = s3
        M_ss[1, 3] = M_ss[3, 1] = -s3
        M_ss[3, 3] = M_ss[4, 4] = i
        mc = s3 / mass if mass else 0.0
        return {"mass": M_ss, "mass_center": mc, "mass_per_area": mass, "i11": i - mass * mc * mc}
    s2, s3 = S_d[-2], S_d[-1]
    i22, i33, i23 = I_dd[-1, -1], I_dd[-2, -2], I_dd[-2, -1]
    M_ss[0, 4] = M_ss[4, 0] = s3
    M_ss[0, 5] = M_ss[5, 0] = -s2
    M_ss[1, 3] = M_ss[3, 1] = -s3
    M_ss[2, 3] = M_ss[3, 2] = s2
    M_ss[3, 3], M_ss[4, 4], M_ss[5, 5] = i22 + i33, i22, i33
    M_ss[4, 5] = M_ss[5, 4] = -i23
    mc_a = np.array([s2, s3]) / mass if mass else np.zeros(2)
    a22, a33, a23 = i22 - mass * mc_a[1] ** 2, i33 - mass * mc_a[0] ** 2, i23 - mass * mc_a[0] * mc_a[1]
    equal = bool(np.hypot(a33 - a22, 2.0 * a23) <= PRINCIPAL_RTOL * (i22 + i33))   # difference of the principal pair
    with np.errstate(divide="ignore"):
        theta = 0.5 * np.arctan(2.0 * a23 / (a33 - a22)) if a23 and not equal else 0.0   # SwiftComp's branch, +-45 deg
    cs, sn, ang = np.cos(theta), np.sin(theta), float(np.degrees(theta))
    return {"mass": M_ss, "mass_center": mc_a, "mass_per_length": mass, "i11": a22 + a33,
            "i22": cs * cs * a22 - 2.0 * sn * cs * a23 + sn * sn * a33,
            "i33": sn * sn * a22 + 2.0 * sn * cs * a23 + cs * cs * a33,
            "angle": ang + 180.0 if ang < -1e-9 else abs(ang), "principal_equal": equal,
            "gyration_radius": np.sqrt((a22 + a33) / mass) if mass else 0.0}


# ---- quantities derived from the law for the .out (VABS manual and Yu's MSG book definitions)

def _principal(B_aa):
    """Principal stiffnesses of a 2 x 2 compliance block and the turn of its principal axes about x1.

    Parameters
    ----------
    B_aa : array, shape (2, 2)
        Compliance block in the user axes x2, x3.

    Returns
    -------
    tuple
        k22, k33 (float), stiffness along the turned axes y2, y3, angle (float), degrees in [0, 180), 0 when the
        user axes are principal to PRINCIPAL_RTOL.
    """
    b22, b33, b23 = B_aa[0, 0], B_aa[1, 1], B_aa[0, 1]
    theta = 0.0
    if abs(2.0 * b23) > PRINCIPAL_RTOL * (abs(b22) + abs(b33)):
        with np.errstate(divide="ignore"):
            theta = 0.5 * np.arctan(2.0 * b23 / (b22 - b33))
    cs, sn, ang = np.cos(theta), np.sin(theta), float(np.degrees(theta))
    return (1.0 / (cs * cs * b22 + 2.0 * sn * cs * b23 + sn * sn * b33),
            1.0 / (sn * sn * b22 - 2.0 * sn * cs * b23 + cs * cs * b33), ang + 180.0 if ang < 0.0 else ang)


def beam_section_properties(const_law_hh):
    """Classical law, tension and shear centres and principal stiffnesses of a beam law.

    Parameters
    ----------
    const_law_hh : array, shape (4, 4) or (6, 6)
        Euler-Bernoulli law [F1 M1 M2 M3] or Timoshenko law [F1 F2 F3 M1 M2 M3].

    Returns
    -------
    dict
        classical_hh (4, 4) the Euler-Bernoulli law (the inverse of the [1 4 5 6] block of the Timoshenko compliance),
        tension_center (2,) [x2, x3], EA, GJ, EI22, EI33 (float), bending_angle (float, degrees). Timoshenko law
        also shear_center (2,) [x2, x3], GA22, GA33 (float), shear_angle (float, degrees).
    """
    C_hh = np.asarray(const_law_hh, float)
    S_hh = np.linalg.inv(C_hh)
    ext = [0, 3, 4, 5] if C_hh.shape[0] == 6 else [0, 1, 2, 3]
    S4_hh = S_hh[np.ix_(ext, ext)]
    # tension centre: an axial force there gives no bending curvature
    x2, x3 = np.linalg.solve(np.array([[-S4_hh[2, 3], S4_hh[2, 2]], [-S4_hh[3, 3], S4_hh[3, 2]]]),
                             -S4_hh[2:4, 0])
    v_h = np.array([1.0, 0.0, x3, -x2])
    EI22, EI33, bend_ang = _principal(S4_hh[2:4, 2:4])
    out = {"classical_hh": np.linalg.inv(S4_hh) if C_hh.shape[0] == 6 else C_hh, "tension_center": np.array([x2, x3]),
           "EA": 1.0 / (v_h @ S4_hh @ v_h), "GJ": 1.0 / S4_hh[1, 1], "EI22": EI22, "EI33": EI33,
           "bending_angle": bend_ang}
    if C_hh.shape[0] == 6:
        # shear centre: a transverse shear force there gives no twist
        s2, s3 = -S_hh[3, 2] / S_hh[3, 3], S_hh[3, 1] / S_hh[3, 3]
        V_hs = np.zeros((6, 2))
        V_hs[1, 0] = V_hs[2, 1] = 1.0
        V_hs[3] = [-s3, s2]
        GA22, GA33, shear_ang = _principal(V_hs.T @ S_hh @ V_hs)
        out.update({"shear_center": np.array([s2, s3]), "GA22": GA22, "GA33": GA33, "shear_angle": shear_ang})
    return out


def plate_engineering_constants(const_law_hh, thickness):
    """In-plane and flexural engineering constants of a plate law.

    Parameters
    ----------
    const_law_hh : array, shape (6, 6) or (8, 8)
        Plate law, [N11 N22 N12 M11 M22 M12] first.
    thickness : float
        Plate thickness h.

    Returns
    -------
    dict
        in_plane, flexural (dict): E1, E2, G12, nu12, eta121 = a13 / a33, eta122 = a23 / a33 (float), from a = h S[:3, :3] and
        d = h^3 / 12 S[3:6, 3:6] with S the inverse of the [N, M] block.
    """
    S_hh = np.linalg.inv(np.asarray(const_law_hh, float)[:6, :6])
    out = {}
    for key, a_ss in (("in_plane", thickness * S_hh[:3, :3]), ("flexural", thickness ** 3 / 12.0 * S_hh[3:, 3:])):
        out[key] = {"E1": 1.0 / a_ss[0, 0], "E2": 1.0 / a_ss[1, 1], "G12": 1.0 / a_ss[2, 2],
                    "nu12": -a_ss[0, 1] / a_ss[0, 0], "eta121": a_ss[0, 2] / a_ss[2, 2],
                    "eta122": a_ss[1, 2] / a_ss[2, 2]}
    return out


# ---- internal units of the solve: lengths over the SG size, stiffness over the largest modulus

_STRAIN_LENGTH = {(1, 4): (0, 1, 1, 1), (1, 6): (0, 0, 0, 1, 1, 1), (2, 6): (0, 0, 0, 1, 1, 1),
                  (2, 8): (0, 0, 0, 1, 1, 1, 0, 0), (3, 6): (0, 0, 0, 0, 0, 0)}   # 1 for a curvature (1/length)


def unit_scale(x):
    """Power of 2 nearest to a length or a modulus.

    Parameters
    ----------
    x : float
        Length or modulus.

    Returns
    -------
    float
        2^round(log2 x), 1.0 for x <= 0 or not finite.
    """
    x = float(x)
    return 2.0 ** round(np.log2(x)) if x > 0.0 and np.isfinite(x) else 1.0


def scale_back(res, n_model, L, E, row_length=1.0):
    """Result of a solve in units L and E back to the input units.

    Parameters
    ----------
    res : dict
        const_law (H, H), V0 (n, H) or None, V1 (n, H) or (n, 2H) or None, beta_eff (6,) or None,
        thermal (dict of thermal_const_law) or None.
    n_model : int
        1 beam, 2 plate, 3 solid.
    L : float
        Length unit of the solve.
    E : float
        Stiffness unit of the solve.
    row_length : float or array, shape (n,)
        Length power of each fluctuation row, 1 a displacement, 0 a rotation.

    Returns
    -------
    dict
        res, the same keys and shapes, changed in place.
    """
    a_pow = 3 - n_model
    law_hh = np.asarray(res["const_law"])
    p_h = np.array(_STRAIN_LENGTH[(n_model, law_hh.shape[0])], float)
    res["const_law"] = law_hh * (E * L ** (a_pow + p_h[:, None] + p_h[None, :]))
    row_pow = np.asarray(row_length, float).reshape(-1, 1) if np.ndim(row_length) else float(row_length)
    if res.get("V0") is not None:
        V0_uh = np.asarray(res["V0"])
        p0_h = np.array(_STRAIN_LENGTH[(n_model, V0_uh.shape[1])], float)
        res["V0"] = V0_uh * L ** (row_pow + p0_h[None, :])
        if res.get("V1") is not None:
            V1_uh = np.asarray(res["V1"])
            res["V1"] = V1_uh * L ** (row_pow + 1.0 + np.tile(p0_h, V1_uh.shape[1] // len(p0_h))[None, :])
    if res.get("beta_eff") is not None:
        res["beta_eff"] = np.asarray(res["beta_eff"]) * E
    if res.get("thermal") is not None:
        thermal = dict(res["thermal"])
        pt_h = np.array(_STRAIN_LENGTH[(n_model, len(thermal["resultants"]))], float)
        thermal["resultants"] = np.asarray(thermal["resultants"]) * (E * L ** (a_pow + pt_h))
        thermal["strains"] = np.asarray(thermal["strains"]) * L ** -pt_h
        res["thermal"] = thermal
    return res
