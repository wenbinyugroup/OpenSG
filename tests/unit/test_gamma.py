"""test_gamma.py -- exact checks of the MSG strain operators of sg_gamma, without a mesh reader or a solver.

Inputs: none (element tables of sg_elements and sg_mesh, fields and closed forms built here)
"""
import struct

import numpy as np
import pytest

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from opensg import sg_constitutive as C  # noqa: E402
from opensg import sg_gamma as G  # noqa: E402
from opensg import sg_mesh as M  # noqa: E402
from opensg.sg_elements import ELEMENTS  # noqa: E402

assert struct.calcsize("P") == 8
SOLID = [k for k, e in ELEMENTS.items() if e["basix"] is not None]
SURFACE = [(nn, e["tying"]) for (dim, nn), e in ELEMENTS.items() if dim == 2 and e["shell_rule"]]
LINE = [nn for (dim, nn), e in ELEMENTS.items() if dim == 1 and e["tying"]]
PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))     # Voigt order xx yy zz yz xz xy


def _ref_nodes(n_sg, nn):
    """Parametric nodes in the column order of fe_tables, from sum_n dphi_n X_n = I at the quadrature points."""
    _, dphi_qnp, _ = M.fe_tables(n_sg, nn, hi=True)
    dphi_qnp = np.asarray(dphi_qnp)
    Q, N, p = dphi_qnp.shape
    A_kn = dphi_qnp.transpose(0, 2, 1).reshape(Q * p, N)
    X_np = np.linalg.lstsq(A_kn, np.tile(np.eye(p), (Q, 1)), rcond=None)[0]
    return X_np - X_np.min(0)


def _solid_geometry(n_sg, nn, seed):
    """Distorted element: affine image of the parametric nodes, every node moved by up to 3 % of the size."""
    rng = np.random.default_rng(seed)
    X_np = _ref_nodes(n_sg, nn)
    M_pp = np.eye(n_sg) + 0.3 * rng.standard_normal((n_sg, n_sg))
    return X_np @ M_pp + 0.03 * rng.uniform(-1.0, 1.0, X_np.shape)


def _pad(x_nd):
    """SG coordinates in the last n_sg slots of (x1, x2, x3)."""
    return np.hstack([np.zeros((len(x_nd), 3 - x_nd.shape[1])), x_nd])


def _strain(dx, dy, dz, u_n3):
    """Voigt strain at the quadrature points from the operator rows, the pattern of the solid kernel."""
    d_q3n = np.stack([np.asarray(dx), np.asarray(dy), np.asarray(dz)], 1)
    g_qij = np.einsum("qjn,ni->qij", d_q3n, u_n3)                  # du_i / dx_j
    return np.stack([g_qij[:, i, j] + (g_qij[:, j, i] if i != j else 0.0) for i, j in PAIRS], 1)


def _voigt(F_ij):
    """Voigt strain of a constant displacement gradient."""
    return np.array([F_ij[i, j] + (F_ij[j, i] if i != j else 0.0) for i, j in PAIRS])


@pytest.mark.parametrize("n_sg, nn", SOLID)
def test_solid_rigid_and_uniform(n_sg, nn):
    """Every solid element: a rigid motion in the SG span gives zero strain, a uniform gradient is reproduced."""
    phi_qn, dphi_qnp, _ = M.fe_tables(n_sg, nn)
    x_nd = _solid_geometry(n_sg, nn, nn + 10 * n_sg)
    y_n3 = _pad(x_nd)
    dx, dy, dz, det_J_q, _ = G._grad_rows(jnp.asarray(x_nd), dphi_qnp)
    assert np.all(np.asarray(det_J_q) > 0.0) or np.all(np.asarray(det_J_q) < 0.0)
    rng = np.random.default_rng(nn)
    span = np.zeros(3, bool)
    span[3 - n_sg:] = True
    W_33 = rng.standard_normal((3, 3))
    W_33 = (W_33 - W_33.T) * np.outer(span, span)                  # rotation inside the SG span
    u_n3 = y_n3 @ W_33.T + rng.standard_normal(3)
    assert np.abs(_strain(dx, dy, dz, u_n3)).max() <= 1e-13 * np.abs(u_n3).max()
    F_33 = rng.standard_normal((3, 3))
    u_n3 = y_n3 @ F_33.T + rng.standard_normal(3)
    eps_qs = _strain(dx, dy, dz, u_n3)
    np.testing.assert_allclose(eps_qs, np.broadcast_to(_voigt(F_33 * span[None, :]), eps_qs.shape),
                               rtol=0.0, atol=1e-13 * np.abs(F_33).max())
    for op, axis in ((1, 0), (2, 1)):                               # value along the macro derivative x1 | x2
        c_3 = rng.standard_normal(3)
        rows = G._operator_rows(op, dx, dy, dz, phi_qn)
        eps_qs = _strain(*rows, np.tile(c_3, (nn, 1)))
        F_33 = np.zeros((3, 3))
        F_33[:, axis] = c_3
        np.testing.assert_allclose(eps_qs, np.broadcast_to(_voigt(F_33), eps_qs.shape), rtol=0.0, atol=1e-14)


def _macro_field(n_model, k):
    """Macro displacement of the beam [g11 k1 k2 k3] or the plate [e11 e22 2e12 k11 k22 2k12] at x = (x1, x2, x3)."""
    if n_model == 1:
        def u(x):
            x1, x2, x3 = x
            return jnp.array([x1 * k[0] + x1 * (x3 * k[2] - x2 * k[3]),
                              -x1 * x3 * k[1] - 0.5 * x1 * x1 * k[3],
                              x1 * x2 * k[1] + 0.5 * x1 * x1 * k[2]])
        return u

    def u(x):
        x1, x2, x3 = x
        return jnp.array([x1 * k[0] + 0.5 * x2 * k[2] + x3 * (x1 * k[3] + 0.5 * x2 * k[5]),
                          0.5 * x1 * k[2] + x2 * k[1] + x3 * (0.5 * x1 * k[5] + x2 * k[4]),
                          -0.5 * (x1 * x1 * k[3] + x1 * x2 * k[5] + x2 * x2 * k[4])])
    return u


@pytest.mark.parametrize("n_model, n_sg", [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (3, 3)])
def test_macro_Ge_is_the_strain_of_the_macro_field(n_model, n_sg):
    """The macro strain map equals the strain of the Euler-Bernoulli beam, Kirchhoff plate or uniform 3-D field."""
    nn = {1: 3, 2: 9, 3: 10}[n_sg]
    phi_qn, _, _ = M.fe_tables(n_sg, nn)
    x_nd = _solid_geometry(n_sg, nn, 7)
    Ge_qsh = np.asarray(G._macro_Ge(jnp.asarray(x_nd), phi_qn, n_model, n_sg))
    y_q3 = _pad(np.asarray(phi_qn) @ x_nd)
    if n_model == 1:
        y_q3[:, 0] = 0.0                                          # the beam strain is taken at x1 = 0
    if n_model == 3:
        np.testing.assert_array_equal(Ge_qsh, np.broadcast_to(np.eye(6), Ge_qsh.shape))
        return
    for k_h in np.eye(Ge_qsh.shape[2]):
        grad = jax.jacfwd(_macro_field(n_model, jnp.asarray(k_h)))
        eps_qs = np.array([_voigt(np.asarray(grad(jnp.asarray(y_3)))) for y_3 in y_q3])
        np.testing.assert_allclose(Ge_qsh @ k_h, eps_qs, rtol=0.0, atol=1e-14)


def _rigid_shell(x_n3, th_3, c_3):
    """Shell dofs [w1 w2 w3 om1 om2 om3] of a rigid motion."""
    return np.hstack([np.cross(th_3, x_n3) + c_3, np.tile(th_3, (len(x_n3), 1))]).ravel()


def _surface(nn, warp):
    """Surface element on a skewed parametric map, x3 = warp (r^2 - s^2 + r s)."""
    r_n, s_n = np.array(ELEMENTS[(2, nn)]["xi_ref"]).T
    return np.stack([r_n + 0.3 * s_n, 0.8 * s_n + 0.1 * r_n, warp * (r_n * r_n - s_n * s_n + r_n * s_n)], 1)


def _strip(nl, warp):
    """Line element strip: a curved contour in (x2, x3) by a depth 0.7 along the beam axis x1."""
    t_k = np.linspace(-1.0, 1.0, nl)
    p_k2 = np.stack([t_k, 0.2 + warp * t_k * t_k], 1)
    return np.vstack([np.hstack([np.full((nl, 1), -0.35), p_k2]), np.hstack([np.full((nl, 1), 0.35), p_k2[::-1]])])


def _shell_rows(x_n3, nn, shear, line):
    """Strain rows _shell_B "h" of one element at its Gauss points, with the points of _shell_points."""
    if line:
        r_l = np.polynomial.legendre.leggauss(nn)[0]
        xi_q2 = np.array([(a, b) for b in (-1 / np.sqrt(3), 1 / np.sqrt(3)) for a in r_l])
        phi_qn, dphi_qnp = (jnp.asarray(a) for a in M.strip_basis(nn, xi_q2))
        e3_3 = jnp.array([0.0, 0.0, 1.0])
    else:
        t = M.shell_tables(nn)
        phi_qn, dphi_qnp = t["phi_qn"], t["dphi_dxi_qnp"]
        e3_3 = jnp.array([0.0, 0.0, 1.0])
    x_n3 = jnp.asarray(x_n3)
    pts = G._shell_points(x_n3, e3_3, phi_qn, dphi_qnp, (0, 1, 2))
    return np.asarray(G._shell_B(None, pts, x_n3, e3_3, phi_qn, (0, 1, 2), shear)), pts


@pytest.mark.parametrize("nn, shear, line", [(nn, s, False) for nn, s in SURFACE] + [(nn, "mitc_line", True)
                                                                                    for nn in LINE])
def test_shell_rigid_motion(nn, shear, line):
    """Every shell element with its tying rule: a rigid motion gives zero strain on a flat and on a curved element."""
    rng = np.random.default_rng(nn)
    for warp in (0.0, 0.25):
        x_n3 = _strip(nn, warp) if line else _surface(nn, warp)
        B_qsk, _ = _shell_rows(x_n3, nn, shear, line)
        u_k = _rigid_shell(x_n3, rng.standard_normal(3), rng.standard_normal(3))
        assert np.abs(B_qsk @ u_k).max() <= 1e-13 * np.abs(B_qsk).max() * np.abs(u_k).max()


@pytest.mark.parametrize("nn, shear", SURFACE)
def test_shell_uniform_membrane_strain(nn, shear):
    """Every surface element with its tying rule on a flat parallelogram: a uniform in-plane strain is reproduced in
    the element frame, curvature and transverse shear stay zero."""
    rng = np.random.default_rng(nn)
    x_n3 = _surface(nn, 0.0)
    B_qsk, pts = _shell_rows(x_n3, nn, shear, False)
    E_33 = np.zeros((3, 3))
    E_33[:2, :2] = rng.standard_normal((2, 2))
    E_33 = 0.5 * (E_33 + E_33.T)
    u_k = np.hstack([x_n3 @ E_33.T, np.zeros((nn, 3))]).ravel()
    a1_q3, a2_q3 = np.asarray(pts[3]), np.asarray(pts[4])
    e_qs = np.zeros((len(a1_q3), 8))
    e_qs[:, 0] = np.einsum("qi,ij,qj->q", a1_q3, E_33, a1_q3)
    e_qs[:, 1] = np.einsum("qi,ij,qj->q", a2_q3, E_33, a2_q3)
    e_qs[:, 2] = 2.0 * np.einsum("qi,ij,qj->q", a1_q3, E_33, a2_q3)
    np.testing.assert_allclose(B_qsk @ u_k, e_qs, rtol=0.0, atol=1e-13)


def _iso_C(E, nu):
    """Isotropic stiffness, Voigt xx yy zz yz xz xy, engineering shear."""
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    C_ss = np.zeros((6, 6))
    C_ss[:3, :3] = lam
    C_ss[np.arange(3), np.arange(3)] += 2 * mu
    C_ss[np.arange(3, 6), np.arange(3, 6)] = mu
    return C_ss


def _classical_law(n_sg, nn, elems_end, C_ss, n_model):
    """Classical law D_ee + D_he^T V0 of a solid SG, dense, V0 from a least-squares solve (rigid modes free)."""
    phi_qn, dphi_qnp, W_q = M.fe_tables(n_sg, nn)
    pts_all = np.round(np.concatenate(elems_end), 12)
    nodes, inv = np.unique(pts_all, axis=0, return_inverse=True)
    conn_en = inv.reshape(len(elems_end), nn)
    H = 4 if n_model == 1 else 6
    K_uu, F_uh, D_hh = np.zeros((3 * len(nodes),) * 2), np.zeros((3 * len(nodes), H)), np.zeros((H, H))
    for x_nd, c_n in zip(elems_end, conn_en):
        dx, dy, dz, det_J_q, _ = G._grad_rows(jnp.asarray(x_nd), dphi_qnp)
        Ge_qsh = np.asarray(G._macro_Ge(jnp.asarray(x_nd), phi_qn, n_model, n_sg))
        d_q3n = np.stack([np.asarray(dx), np.asarray(dy), np.asarray(dz)], 1)
        B_qsk = np.zeros((len(W_q), 6, nn, 3))
        for s, (i, j) in enumerate(PAIRS):
            B_qsk[:, s, :, i] += d_q3n[:, j]
            if i != j:
                B_qsk[:, s, :, j] += d_q3n[:, i]
        B_qsk = B_qsk.reshape(len(W_q), 6, 3 * nn)
        w_q = np.asarray(det_J_q) * np.asarray(W_q)
        dof_k = (3 * c_n[:, None] + np.arange(3)).ravel()
        K_uu[np.ix_(dof_k, dof_k)] += np.einsum("qsk,st,qtl,q->kl", B_qsk, C_ss, B_qsk, w_q)
        F_uh[dof_k] += np.einsum("qsk,st,qth,q->kh", B_qsk, C_ss, Ge_qsh, w_q)
        D_hh += np.einsum("qsh,st,qtg,q->hg", Ge_qsh, C_ss, Ge_qsh, w_q)
    V0_uh = -np.linalg.lstsq(K_uu, F_uh, rcond=None)[0]
    return D_hh + F_uh.T @ V0_uh


def _grid(n_sg, nn, lo_d, hi_d, n_d):
    """Elements of a box split n_d times along each axis, affine images of the parametric element."""
    X_np = _ref_nodes(n_sg, nn)
    X_np = X_np / X_np.max(0)
    edges = [np.linspace(lo, hi, n + 1) for lo, hi, n in zip(lo_d, hi_d, n_d)]
    out = []
    for idx in np.ndindex(*n_d):
        a_d = np.array([edges[k][i] for k, i in enumerate(idx)])
        b_d = np.array([edges[k][i + 1] for k, i in enumerate(idx)])
        out.append(a_d + X_np * (b_d - a_d))
    return out


def test_isotropic_plate_ABD():
    """Homogeneous isotropic plate, 1-D SG of two 3-node line elements: A, D and zero B at round-off."""
    E, nu, h = 70e3, 0.3, 2.0
    law_hh = _classical_law(1, 3, _grid(1, 3, [-h / 2], [h / 2], [2]), _iso_C(E, nu), 2)
    Q_33 = E / (1 - nu * nu) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    ref_hh = np.zeros((6, 6))
    ref_hh[:3, :3], ref_hh[3:, 3:] = h * Q_33, h ** 3 / 12 * Q_33
    np.testing.assert_allclose(law_hh, ref_hh, rtol=0.0, atol=1e-12 * np.abs(ref_hh).max())


def test_isotropic_rectangle_EA_EI():
    """Homogeneous isotropic rectangle b x t, 2-D SG of 3 x 2 9-node quads: EA, EI2, EI3 and their zero couplings at
    round-off (GJ of a rectangle is a series, not checked here)."""
    E, nu, b, t = 70e3, 0.3, 3.0, 1.0
    law_hh = _classical_law(2, 9, _grid(2, 9, [-b / 2, -t / 2], [b / 2, t / 2], [3, 2]), _iso_C(E, nu), 1)
    ref = {(0, 0): E * b * t, (2, 2): E * b * t ** 3 / 12, (3, 3): E * t * b ** 3 / 12}
    tol = 1e-12 * E * b * t
    for (i, j), v in ref.items():
        assert abs(law_hh[i, j] - v) <= 1e-12 * abs(v)
    off_hh = law_hh.copy()
    for (i, j) in ref:
        off_hh[i, j] = 0.0
    off_hh[1, 1] = 0.0
    assert np.abs(off_hh).max() <= tol


def test_voigt_rotation_is_the_tensor_rotation():
    """sg_constitutive.voigt_rotation: K turns Voigt stress as R s R^T, K(R^T)^T turns engineering strain as R e R^T,
    ply_rotation turns the fiber to +angle about x3."""
    rng = np.random.default_rng(3)
    R_ij = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    s_ij, e_ij = (0.5 * (a + a.T) for a in rng.standard_normal((2, 3, 3)))
    s_v = np.array([s_ij[i, j] for i, j in PAIRS])
    np.testing.assert_allclose(C.voigt_rotation(R_ij) @ s_v, [(R_ij @ s_ij @ R_ij.T)[i, j] for i, j in PAIRS],
                               rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(C.voigt_rotation(R_ij.T).T @ _voigt(e_ij), _voigt(R_ij @ e_ij @ R_ij.T),
                               rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(C.ply_rotation([30.0])[0] @ [1.0, 0.0, 0.0], [np.sqrt(3) / 2, 0.5, 0.0], atol=1e-15)
