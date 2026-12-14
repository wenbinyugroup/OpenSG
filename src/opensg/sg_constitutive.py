"""sg_constitutive.py -- constitutive-law algebra of the SG from block products (no solve, no assembly).

D_bar:          macro-strain energy block (H, H)
Dhe:            macro columns of the fluctuation equations (n, H)
V0:             fluctuation columns of the classical solve (n, H)
omega:          SG measure the law is divided by (float)
kind:           thermal law kind, "plate" | "plate_rm" | "beam_eb" | "beam_timo" (str)
const_law:      constitutive law of the thermal reduction (H, H)
beta:           thermal stress resultants per unit temperature (H,)
row, col:       temperature row and column of the reduction (H,)
DhlV0, DhlTV0:  beam D_hl @ V0 and D_hl.T @ V0 (n, 4)
Dle:            beam l-e block (n, 4)
Psi, Dc:        beam rigid-body rows (n, 4)
V1s_raw:        beam first-order solution before its projection (n, 4)
D_eff:          Euler-Bernoulli constitutive law (4, 4)
V0DllV0:        beam V0^T D_ll V0 (4, 4)
DhlTV0Dle:      beam DhlTV0 + Dle (n, 4)
B_tim, C_tim:   beam coupling and symmetric energy blocks of the Timoshenko reduction (4, 4)
Dhl1V0, Dhl1TV0:  plate D_hl1 @ V0 and D_hl1.T @ V0, the same with 2 (n, 6)
Dl1e, Dl2e:     plate l-e blocks (n, 6)
Dl11V0, Dl12V0, Dl22V0:  plate D_lab @ V0 (n, 6)
D1bar, D2bar:   right-hand sides of the plate first-order warping (n, 6)
V11, V12:       plate first-order warping (n, 6)
A6:             classical plate law [N11 N22 N12 M11 M22 M12] (6, 6)
H11, H12, H22:  plate second-order energy blocks (6, 6)
S1, S2:         plate constraint couplings (2, 6)
c1, c2:         kernel constants of the least-squares solution (2, 6)
V1:             first-order fluctuation columns (n, 4) beam, (n, 12) plate
L:              length of a tapered SG along its beam axis (float)
n_model:        macro model, 1 beam, 2 plate, 3 solid (int)
refined:        0 classical, 1 refined (int)
X:              classical solve, the thermal column last when there is one (n, H) or (n, H + 1)
th:             thermal columns of sg_assembly.thermal_columns {a_ref, Dha, Dea} (dict)
Dgg, Dhg:       conduction blocks of sg_assembly.conduction_system (3, 3), (m, 3)
V:              temperature fluctuation columns (m, 3)
m:              material block of the SG dict, with `cte` of 1, 3 or 6 values (dict)
a:              CTE column a11 a22 a33 2a23 2a13 2a12 (6,)
t:              ply angle about y3 in degrees, fiber at +t (float)
R_flat:         element frame, flattened direction cosines (9,)
v:              conductivity as the yaml gives it, 1, 3 or 6 values k11 k22 k33 k23 k13 k12 (k,)
k:              conductivity tensor (3, 3)
sg:             SG dict, the density of each material (0 when not given), a shell SG also its sections (dict)
points:         nodes in the macro axes, beam x2 x3 the last two columns, plate x3 the last column (V, d)
cells:          elements, node lists in gmsh order (E, N)
normal:         shell wall normal e3 in the axes of points, None for a solid SG (E, d)
sec:            shell section of each element (E,)
ref:            shell wall reference, 0 OML, 0.5 mid-surface, 1 IML (float)
x:              a length or a modulus the solve is scaled by (float)
res:            result dict of a solve in the scaled units, const_law, V0, V1, beta_eff, thermal (dict)
L, E:           length unit (the SG size) and stiffness unit (a power of 2) of the solve (float)
row_length:     length power of each fluctuation row, 1 a displacement, 0 a rotation (float or (n,))
"""
import numpy as np

import jax
import jax.numpy as jnp


LS_RCOND = 1e-12          # truncated-SVD cutoff of the U* least squares
PRINCIPAL_RTOL = 1e-10    # two principal mass inertias are equal when they differ by less than this x (i22 + i33)
MASS_GAUSS_Q8 = 4         # Gauss-Legendre points per direction on the 8-node quad (the rule basix gives the 9-node quad)

_D1_SG = np.zeros((6, 2))
_D1_SG[3, 0] = _D1_SG[5, 1] = 1.0
_D2_SG = np.zeros((6, 2))
_D2_SG[4, 1] = _D2_SG[5, 0] = 1.0


def classical(D_bar, Dhe, V0, omega=1.0):
    """In:  D_bar, Dhe, V0, omega.  Out: (H, H) (D_bar + V0^T Dhe) / omega."""
    D1 = jnp.einsum('ni,nj->ij', jnp.asarray(V0), jnp.asarray(Dhe))
    return (D_bar + D1) / omega


@jax.jit
def timoshenko_rhs(DhlV0, DhlTV0, Dle, Psi, Dc):
    """In:  DhlV0, DhlTV0, Dle, Psi, Dc.
    Out: bb (n, 4) right-hand side of V1 orthogonal to the rigid-body rows, DhlTV0Dle (n, 4)."""
    DhlTV0Dle = DhlTV0 + Dle
    b_unproj = DhlV0 - DhlTV0Dle
    inv_Dc_T_Psi = jnp.linalg.inv(Psi.T @ Dc)
    bb = (Dc @ (inv_Dc_T_Psi @ (Psi.T @ b_unproj))) - b_unproj
    return bb, DhlTV0Dle


@jax.jit
def timoshenko_from_blocks(D_eff, B_tim, C_tim):
    """In:  D_eff, B_tim, C_tim (symmetric).  Out: (6, 6) Timoshenko law [eps11 gam12 gam13 kap1 kap2 kap3]."""
    Ainv = jnp.linalg.inv(D_eff)
    Q_base = jnp.array([[0.0, 0.0], [0.0, 0.0], [0.0, -1.0], [1.0, 0.0]],
                       dtype=jnp.float64)       # the 2 shears in the 4 classical modes
    Q_tim = Ainv @ Q_base
    Ginv = Q_tim.T @ (C_tim - B_tim.T @ Ainv @ B_tim) @ Q_tim
    G_tim = jnp.linalg.inv(Ginv)
    Y_tim = B_tim.T @ Q_tim @ G_tim
    A_tim = D_eff + Y_tim @ Ginv @ Y_tim.T

    Deff = jnp.zeros((6, 6), dtype=jnp.float64)
    Deff = Deff.at[0, 3:6].set(A_tim[0, 1:4])
    Deff = Deff.at[0, 1:3].set(Y_tim[0, :])
    Deff = Deff.at[0, 0].set(A_tim[0, 0])
    Deff = Deff.at[3:6, 3:6].set(A_tim[1:4, 1:4])
    Deff = Deff.at[3:6, 1:3].set(Y_tim[1:4, :])
    Deff = Deff.at[3:6, 0].set(A_tim[1:4, 0])
    Deff = Deff.at[1:3, 1:3].set(G_tim)
    Deff = Deff.at[1:3, 3:6].set(Y_tim.T[:, 1:4])
    Deff = Deff.at[1:3, 0].set(Y_tim.T[:, 0])
    return Deff


@jax.jit
def timoshenko(V1s_raw, V0, D_eff, V0DllV0, DhlV0, DhlTV0Dle, Psi, Dc):
    """In:  V1s_raw, V0, D_eff, V0DllV0, DhlV0, DhlTV0Dle, Psi, Dc.
    Out: Deff (6, 6) Timoshenko law [eps11 gam12 gam13 kap1 kap2 kap3], B_tim (4, 4), C_tim (4, 4), V1s (n, 4)."""
    inv_DcT_Psi = jnp.linalg.inv(Dc.T @ Psi)
    V1s = V1s_raw - (Psi @ (inv_DcT_Psi @ (Dc.T @ V1s_raw)))
    B_tim = DhlTV0Dle.T @ V0
    C_tim_unsym = V0DllV0 + V1s.T @ (DhlV0 + DhlTV0Dle)
    C_tim = 0.5 * (C_tim_unsym + C_tim_unsym.T)
    return timoshenko_from_blocks(D_eff, B_tim, C_tim), B_tim, C_tim, V1s


def rm_first_order_rhs(Dhl1V0, Dhl1TV0, Dl1e, Dhl2V0, Dhl2TV0, Dl2e):
    """In:  Dhl1V0, Dhl1TV0, Dl1e, Dhl2V0, Dhl2TV0, Dl2e.  Out: D1bar, D2bar (n, 6)."""
    D1bar = (Dhl1V0 - Dhl1TV0) - Dl1e
    D2bar = (Dhl2V0 - Dhl2TV0) - Dl2e
    return D1bar, D2bar


def _kernel(n):
    """In:  n.  Out: (n, 3) rigid translations of the reduced dofs."""
    kernel = np.zeros((n, 3))
    kernel[0::3, 0] = kernel[1::3, 1] = kernel[2::3, 2] = 1.0
    return kernel


def rm_H_blocks(V0, Dl11V0, Dl12V0, Dl22V0, D1bar, D2bar, V11, V12):
    """In:  V0, Dl11V0, Dl12V0, Dl22V0, D1bar, D2bar, V11, V12.  Out: H11, H12, H22 (6, 6), S1, S2 (2, 6)."""
    H11 = V0.T @ Dl11V0 + D1bar.T @ V11
    H12 = V0.T @ Dl12V0 + 0.5 * (D1bar.T @ V12 + V11.T @ D2bar)
    H22 = V0.T @ Dl22V0 + D2bar.T @ V12
    kernel = _kernel(D1bar.shape[0])
    S1 = (kernel.T @ D1bar)[:2]
    S2 = (kernel.T @ D2bar)[:2]
    return H11, H12, H22, S1, S2


def rm_reduction(A6, H11, H12, H22, S1, S2):
    """In:  A6, H11, H12, H22, S1, S2.
    Out: G (2, 2), X = G^-1 (2, 2), ev_min of X, Ustar_rel relative residual, c1, c2 (2, 6)."""
    H11 = 0.5 * (H11 + H11.T)
    H22 = 0.5 * (H22 + H22.T)
    H_tt = np.block([[H11, H12], [H12.T, H22]])
    AD1 = A6 @ _D1_SG
    AD2 = A6 @ _D2_SG

    def blocks(X, c1, c2, with_H=True):
        h11, h12, h22 = (H11, H12, H22) if with_H else (0.0, 0.0, 0.0)
        Bs = h11 + AD1 @ X @ AD1.T + c1.T @ S1 + S1.T @ c1
        Cs = h12 + AD1 @ X @ AD2.T + c1.T @ S2 + S1.T @ c2
        Ds = h22 + AD2 @ X @ AD2.T + c2.T @ S2 + S2.T @ c2
        return np.block([[Bs, Cs], [Cs.T, Ds]])

    # 144 equations, equal weights, 27 unknowns, columns formed without H
    b0 = -H_tt.ravel()
    cols = []
    for j in range(27):
        pj = np.zeros(27)
        pj[j] = 1.0
        Xj = np.array([[pj[0], pj[1]], [pj[1], pj[2]]])
        cols.append(blocks(Xj, pj[3:15].reshape(2, 6),
                           pj[15:27].reshape(2, 6), with_H=False).ravel())
    Amat = np.stack(cols, axis=1)
    cs = np.linalg.norm(Amat, axis=0)
    cs = np.where(cs == 0, 1.0, cs)
    U, sig, Vt = np.linalg.svd(Amat / cs, full_matrices=False)
    ok = sig > LS_RCOND * sig[0]
    sig_inv = np.where(ok, 1.0 / np.where(ok, sig, 1.0), 0.0)
    sol = (Vt.T @ (sig_inv * (U.T @ b0))) / cs
    X = np.array([[sol[0], sol[1]], [sol[1], sol[2]]])
    c1 = sol[3:15].reshape(2, 6)
    c2 = sol[15:27].reshape(2, 6)
    res = blocks(X, c1, c2)
    Ustar_rel = np.linalg.norm(res) / (np.linalg.norm(H_tt) + 1e-30)
    ev_min = float(np.linalg.eigvalsh(X).min())
    G = np.linalg.inv(X)
    return G, X, ev_min, Ustar_rel, c1, c2


def rm_v1bar(V11, V12, c1, c2):
    """In:  V11, V12, c1, c2.  Out: V11bar, V12bar (n, 6), V1 plus the in-plane kernel constants."""
    kernel = _kernel(V11.shape[0])
    c1_ks = np.zeros((3, 6))
    c1_ks[:2] = c1
    c2_ks = np.zeros((3, 6))
    c2_ks[:2] = c2
    return V11 + kernel @ c1_ks, V12 + kernel @ c2_ks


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


def thermal_reciprocity(row, col):
    """In:  row, col.  Out: float |row - col| / |row|."""
    return float(np.linalg.norm(np.asarray(row, float) - np.asarray(col, float))
                 / max(np.linalg.norm(np.asarray(row, float)), 1e-300))


def thermal_const_law(kind, const_law, beta, reciprocity):
    """In:  kind, const_law, beta, reciprocity.
    Out: dict model, resultants (H,), strains (H,) = const_law^-1 beta, resultant_labels, strain_labels, reciprocity."""
    beta = np.asarray(beta, float)
    lr, ls = THERMAL_LABELS[kind]
    return {"model": kind, "resultants": beta,
            "strains": np.linalg.solve(np.asarray(const_law, float), beta),
            "resultant_labels": lr, "strain_labels": ls,
            "reciprocity": float(reciprocity)}


def rm_plate_law(A6, H11, H12, H22, S1, S2, V11, V12):
    """In:  A6, H11, H12, H22, S1, S2, V11, V12
    Out: ABDG (8, 8) = [A6 0, 0 G] Reissner-Mindlin law, V1 (n, 12) = [V11bar V12bar]"""
    G, _, ev_min, _, c1, c2 = rm_reduction(A6, H11, H12, H22, S1, S2)
    if not ev_min > 0.0:
        raise ValueError("the transverse-shear compliance of this plate SG is not positive definite "
                         "(smallest eigenvalue %.3e): no Reissner-Mindlin law" % ev_min)
    ABDG = np.zeros((8, 8))
    ABDG[:6, :6], ABDG[6:, 6:] = A6, G
    return ABDG, np.hstack(rm_v1bar(V11, V12, c1, c2))


def tapered_timoshenko(D_eff, V0, V1, DhlV0, DhlTV0Dle, V0DllV0, L):
    """In:  D_eff (4, 4) per unit length, V0, V1 (n, 4) Dirichlet solutions, DhlV0, DhlTV0Dle, V0DllV0, L length
    Out: (6, 6) Timoshenko law of a tapered SG"""
    C_tim = V0DllV0 + V1.T @ (DhlV0 + DhlTV0Dle)
    return timoshenko_from_blocks(D_eff, DhlTV0Dle.T @ V0 / L, 0.5 * (C_tim + C_tim.T) / L)


def thermal_entries(n_model, refined, const_law, Dhe, X, th, omega):
    """In:  n_model, refined, const_law, Dhe, X (n, H + 1) classical solve with the thermal column last,
         th of sg_assembly.thermal_columns (Dha None: every cte zero, X has H columns), omega
    Out: {cte_eff, beta_eff} solid, {thermal} plate and beam"""
    H = Dhe.shape[1]
    beta, rec = np.zeros(H), 0.0
    if th["Dha"] is not None:
        row, col = th["Dea"] + Dhe.T @ X[:, H], th["Dea"] + X[:, :H].T @ th["Dha"][:, 0]
        beta, rec = th["a_ref"] * np.asarray(row) / omega, thermal_reciprocity(row, col)
    if n_model == 3:
        return dict(beta_eff=beta, cte_eff=np.linalg.solve(const_law, beta))
    if n_model == 2:
        if refined:
            return dict(thermal=thermal_const_law("plate_rm", const_law, np.concatenate([beta, [0.0, 0.0]]), rec))
        return dict(thermal=thermal_const_law("plate", const_law, beta, rec))
    if refined:
        return dict(thermal=thermal_const_law("beam_timo", const_law,
                                              np.array([beta[0], 0.0, 0.0, beta[1], beta[2], beta[3]]), rec))
    return dict(thermal=thermal_const_law("beam_eb", const_law, beta, rec))


def conductivity_law(Dgg, Dhg, V, omega):
    """In:  Dgg (3, 3), Dhg (m, 3), V (m, 3) temperature fluctuation columns, omega.  Out: k_eff (3, 3)"""
    return (Dgg + V.T @ Dhg) / omega


# ---- thermal and conduction properties of one material

def cte_column(m):
    """In:  m.  Out: a (6,)."""
    v = np.atleast_1d(np.asarray(m["cte"], float)).ravel()
    if v.size == 1:
        return np.array([v[0], v[0], v[0], 0.0, 0.0, 0.0])
    if v.size == 3:
        return np.array([v[0], v[1], v[2], 0.0, 0.0, 0.0])
    if v.size == 6:
        return v.copy()
    raise ValueError("cte needs 1, 3 or 6 values, got %d" % v.size)


def rotate_cte(a, t):
    """In:  a, t.  Out: (6,) R_eps a, the strain twin of rotate_C (a itself at t = 0)."""
    if float(t) == 0.0:
        return np.asarray(a, float)
    th = np.deg2rad(float(t))
    c, s = np.cos(th), np.sin(th)
    cs = c * s
    R_eps = np.array([
        [c ** 2, s ** 2, 0, 0, 0, -cs],
        [s ** 2, c ** 2, 0, 0, 0, cs],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, c, s, 0],
        [0, 0, 0, -s, c, 0],
        [2 * cs, -2 * cs, 0, 0, 0, c ** 2 - s ** 2]])
    return R_eps @ np.asarray(a, float)


def rotate_cte_with_matrix(a, R_flat):
    """In:  a in the element frame, R_flat.  Out: (6,) in the SG frame, g = M^T e M."""
    M = jnp.asarray(R_flat).reshape(3, 3)
    a = jnp.asarray(a)
    e = jnp.array([[a[0], 0.5 * a[5], 0.5 * a[4]],
                   [0.5 * a[5], a[1], 0.5 * a[3]],
                   [0.5 * a[4], 0.5 * a[3], a[2]]])
    g = M.T @ e @ M
    return jnp.array([g[0, 0], g[1, 1], g[2, 2],
                      2 * g[1, 2], 2 * g[0, 2], 2 * g[0, 1]])


def conductivity_tensor(v):
    """In: v.  Out: (3, 3) conductivity tensor."""
    v = np.atleast_1d(np.asarray(v, float)).ravel()
    if v.size not in (1, 3, 6) or not np.all(np.isfinite(v)):
        raise ValueError("conductivity needs 1, 3 or 6 finite numbers, got %r" % (v.tolist(),))
    v = {1: np.r_[v[0], v[0], v[0], 0.0, 0.0, 0.0], 3: np.r_[v, 0.0, 0.0, 0.0], 6: v}[v.size]
    return np.array([[v[0], v[5], v[4]], [v[5], v[1], v[3]], [v[4], v[3], v[2]]])


def rotate_conductivity(k, t):
    """In:  k (3, 3), t.  Out: (3, 3) Q k Q^T, Q the rotation by t about y3 (k itself at t = 0)."""
    c, s = np.cos(np.deg2rad(float(t))), np.sin(np.deg2rad(float(t)))
    Q = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return Q @ k @ Q.T


def _mass_tables(k, nn, cells):
    """In:  k element dimension, nn nodes, cells (E, nn) gmsh order.
    Out: phi (Q, N), dphi (Q, N, k), W (Q,), cells (E, nn) in the node order of phi."""
    from opensg.sg_mesh import fe_tables, shell_basis, to_basix_order
    if (k, nn) == (2, 8):                                   # serendipity quad: the shell basis, gmsh order
        g, w = np.polynomial.legendre.leggauss(MASS_GAUSS_Q8)
        phi, dphi = shell_basis(8, np.array([(a, b) for b in g for a in g]))
        return phi, dphi, np.outer(w, w).ravel(), np.asarray(cells)
    phi, dphi, W = (np.asarray(a) for a in fe_tables(k, nn, hi=True))
    return phi, dphi, W, np.asarray(to_basix_order(jnp.asarray(cells), k, nn))


def mass_law(n_model, omega, sg, points, cells, normal=None, sec=None, ref=0.0):
    """In:  n_model, omega, sg, points, cells, and for a shell SG normal, sec, ref.
    Out: beam  {mass (6, 6) about the SG origin, mass_center (2,) x2 x3, mass_per_length, i11, i22, i33 principal
               about the mass center, angle of the principal axes from x2 in degrees (0 when principal_equal),
               principal_equal (i22 = i33 within PRINCIPAL_RTOL: any axes are principal), gyration_radius},
         plate {mass (6, 6), mass_center (x3), mass_per_area, i11 (= i22) about the mass center},
         solid {density}.
    Volume integrals of rho, rho x, rho x x over the SG divided by omega, on the isoparametric element geometry
    (quadrature of degree 2p + 2), the shell wall integrated through its plies (2 Gauss points per ply in z) along
    the element normal (line elements) or the surface normal at each quadrature point (surface elements)."""
    x = np.asarray(points, float)
    d = x.shape[1]
    mats = sg["materials"]
    if normal is None:
        rho_e = np.array([float(mats[int(m)].get("density", mats[int(m)].get("rho", 0.0)) or 0.0)
                          for m in np.asarray(sg["mat_id"])])
    else:
        rho_of = {str(m["name"]): float(m.get("density", 0.0) or 0.0) for m in mats}
        walls = []
        for s in sg["sections"]:
            t = np.array([float(p[1]) for p in s["layup"]])
            walls.append((np.concatenate([[0.0], np.cumsum(t)]) - float(ref) * t.sum(),
                          np.array([rho_of[str(p[0])] for p in s["layup"]])))
    gz, wz = np.polynomial.legendre.leggauss(2)
    m, S, I = 0.0, np.zeros(d), np.zeros((d, d))
    lens = np.array([len(c) for c in cells])
    for nn in sorted(set(lens.tolist())):
        idx = np.flatnonzero(lens == nn)
        k = d if normal is None else d - 1
        phi, dphi, W, cb = _mass_tables(k, nn, [cells[i] for i in idx])
        X = x[cb]                                                                           # (E, N, d)
        J = np.einsum("qnk,end->eqkd", dphi, X)
        dA = W * np.sqrt(np.linalg.det(np.einsum("eqkd,eqld->eqkl", J, J)))                # (E, Q)
        xq = np.einsum("qn,end->eqd", phi, X)
        if normal is None:
            pts, w = [xq], [rho_e[idx, None] * dA]
        else:
            n_e, s_e, pts, w = np.asarray(normal, float)[idx], np.asarray(sec)[idx], [], []
            if k == 2:                                      # surface: the normal at each point, on the side of e3
                n_q = np.cross(J[:, :, 0, :], J[:, :, 1, :])
                n_q = n_q / np.linalg.norm(n_q, axis=2, keepdims=True)
                n_q = n_q * np.where(np.einsum("eqd,ed->eq", n_q, n_e) < 0.0, -1.0, 1.0)[:, :, None]
            else:
                n_q = n_e[:, None, :]
            for s in np.unique(s_e):
                on = s_e == s
                z, r = walls[s]
                for j in range(len(r)):
                    for g, wg in zip(gz, wz):
                        zq = 0.5 * (z[j] + z[j + 1]) + 0.5 * (z[j + 1] - z[j]) * g
                        pts.append(xq[on] + zq * n_q[on])
                        w.append(r[j] * 0.5 * (z[j + 1] - z[j]) * wg * dA[on])
        for p, wq in zip(pts, w):
            m += wq.sum()
            S += np.einsum("eq,eqd->d", wq, p)
            I += np.einsum("eq,eqi,eqj->ij", wq, p, p)
    m, S, I = m / omega, S / omega, I / omega
    if n_model == 3:
        return {"density": m}
    M = np.zeros((6, 6))
    M[0, 0] = M[1, 1] = M[2, 2] = m
    if n_model == 2:
        s3, i = S[-1], I[-1, -1]
        M[0, 4] = M[4, 0] = s3
        M[1, 3] = M[3, 1] = -s3
        M[3, 3] = M[4, 4] = i
        c = s3 / m if m else 0.0
        return {"mass": M, "mass_center": c, "mass_per_area": m, "i11": i - m * c * c}
    s2, s3 = S[-2], S[-1]
    i22, i33, i23 = I[-1, -1], I[-2, -2], I[-2, -1]
    M[0, 4] = M[4, 0] = s3
    M[0, 5] = M[5, 0] = -s2
    M[1, 3] = M[3, 1] = -s3
    M[2, 3] = M[3, 2] = s2
    M[3, 3], M[4, 4], M[5, 5] = i22 + i33, i22, i33
    M[4, 5] = M[5, 4] = -i23
    c = np.array([s2, s3]) / m if m else np.zeros(2)
    a22, a33, a23 = i22 - m * c[1] ** 2, i33 - m * c[0] ** 2, i23 - m * c[0] * c[1]
    equal = bool(np.hypot(a33 - a22, 2.0 * a23) <= PRINCIPAL_RTOL * (i22 + i33))   # difference of the principal pair
    with np.errstate(divide="ignore"):
        th = 0.5 * np.arctan(2.0 * a23 / (a33 - a22)) if a23 and not equal else 0.0   # SwiftComp's branch, +-45 deg
    cs, sn, ang = np.cos(th), np.sin(th), float(np.degrees(th))
    return {"mass": M, "mass_center": c, "mass_per_length": m, "i11": a22 + a33,
            "i22": cs * cs * a22 - 2.0 * sn * cs * a23 + sn * sn * a33,
            "i33": sn * sn * a22 + 2.0 * sn * cs * a23 + cs * cs * a33,
            "angle": ang + 180.0 if ang < -1e-9 else abs(ang), "principal_equal": equal,
            "gyration_radius": np.sqrt((a22 + a33) / m) if m else 0.0}


# ---- internal units of the solve: lengths over the SG size, stiffness over the largest modulus

_STRAIN_LENGTH = {(1, 4): (0, 1, 1, 1), (1, 6): (0, 0, 0, 1, 1, 1), (2, 6): (0, 0, 0, 1, 1, 1),
                  (2, 8): (0, 0, 0, 1, 1, 1, 0, 0), (3, 6): (0, 0, 0, 0, 0, 0)}   # 1 for a curvature (1/length)


def unit_scale(x):
    """In:  x > 0 (a length or a modulus).  Out: the power of 2 nearest to x (exact in floating point), 1.0 for x <= 0."""
    x = float(x)
    return 2.0 ** round(np.log2(x)) if x > 0.0 and np.isfinite(x) else 1.0


def scale_back(res, n_model, L, E, row_length=1.0):
    """In:  res of a solve in units L (length) and E (stiffness), n_model, L, E, row_length length power of each
         fluctuation row (1 a displacement, 0 a rotation), scalar or (n,)
    Out: res in the input units: law_ij x E L^(3 - n_model + p_i + p_j), V0 x L^(row + p_j), V1 x L^(row + 1 + p_j),
         beta and thermal resultants x E L^(3 - n_model + p), thermal strains x L^-p (p = 1 for a curvature)"""
    a = 3 - n_model
    law = np.asarray(res["const_law"])
    p = np.array(_STRAIN_LENGTH[(n_model, law.shape[0])], float)
    res["const_law"] = law * (E * L ** (a + p[:, None] + p[None, :]))
    row = np.asarray(row_length, float).reshape(-1, 1) if np.ndim(row_length) else float(row_length)
    if res.get("V0") is not None:
        V0 = np.asarray(res["V0"])
        p0 = np.array(_STRAIN_LENGTH[(n_model, V0.shape[1])], float)
        res["V0"] = V0 * L ** (row + p0[None, :])
        if res.get("V1") is not None:
            V1 = np.asarray(res["V1"])
            res["V1"] = V1 * L ** (row + 1.0 + np.tile(p0, V1.shape[1] // len(p0))[None, :])
    if res.get("beta_eff") is not None:
        res["beta_eff"] = np.asarray(res["beta_eff"]) * E
    if res.get("thermal") is not None:
        th = dict(res["thermal"])
        pt = np.array(_STRAIN_LENGTH[(n_model, len(th["resultants"]))], float)
        th["resultants"] = np.asarray(th["resultants"]) * (E * L ** (a + pt))
        th["strains"] = np.asarray(th["strains"]) * L ** -pt
        res["thermal"] = th
    return res
