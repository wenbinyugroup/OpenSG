"""sg_gamma.py -- MSG strain operators of solid and shell elements and the shell tying, fixed unless the theory changes.

x_nd:            element node coordinates (N, d), shell (N, 3)
phi_qn:          basis values at the quadrature points (Q, N)
dphi_dxi_qnp:    parametric basis gradients (Q, N, p)
n_model:         1 beam, 2 plate, 3 solid (int)
n_sg:            SG dimension (int)
op:              operator, None or 0 the SG derivatives "h", 1 the macro derivative along x1, solid also 2 along x2
e3:              wall normal of a shell element (3,)
e1:              fiber direction of a surface element from the yaml orientation (3,)
perm:            axes (beam axis, cross-section axis 1, cross-section axis 2), (0, 1, 2) for surface SGs (3,)
shear:           element rule, "mitc9" | "mitc4p" | "mitc3p" | "none" | "mitc_line" (str)
pts:             frame, metric and points of a shell element at its Gauss points, from _shell_points (tuple)
C_ss:            wall law of a shell element [ABD, G] (8, 8)
"""
from functools import partial

import numpy as np

import jax
import jax.numpy as jnp

from opensg.sg_elements import ELEMENTS, shell_basis
from opensg.sg_errors import InputError
from opensg.sg_mesh import strip_basis


# ---- solid

def _operator_rows(op, dx, dy, dz, phi_qn):
    """Rows of the operator op: gradient (dx, dy, dz), "1" (phi, 0, 0) or "2" (0, phi, 0).

    Parameters
    ----------
    op : int, traced int or None
        None or 0 gradient, 1 value along x1, 2 value along x2.
    dx, dy, dz : jax.Array, shape (Q, N)
        Gradient rows.
    phi_qn : jax.Array, shape (Q, N)
        Basis values.

    Returns
    -------
    tuple of 3 jax.Array, each shape (Q, N)
        Rows of the three displacement components.
    """
    if op is None:
        return dx, dy, dz
    phi = jnp.broadcast_to(phi_qn, dx.shape).astype(dx.dtype)
    w = jax.nn.one_hot(op, 3, dtype=dx.dtype)
    return w[0] * dx + w[1] * phi, w[0] * dy + w[2] * phi, w[0] * dz


def _grad_rows(x_nd, dphi_dxi_qnp):
    """Physical basis gradients of one element, padded to (x, y, z).

    Parameters
    ----------
    x_nd : jax.Array, shape (N, d)
        Element node coordinates.
    dphi_dxi_qnp : jax.Array, shape (Q, N, p)
        Parametric basis gradients.

    Returns
    -------
    dx, dy, dz : jax.Array, each shape (Q, N)
        Gradient rows, a d-dimensional SG in the last d slots.
    det_J_q : jax.Array, shape (Q,)
        Jacobian determinant.
    dphi_dx_qnd : jax.Array, shape (Q, N, d)
        Unpadded gradients.
    """
    J_qdp = jnp.einsum("nd,qnp->qdp", x_nd, dphi_dxi_qnp)
    G_qpd = jnp.linalg.inv(J_qdp)
    det_J_q = jnp.linalg.det(J_qdp)
    dphi_dx_qnd = jnp.einsum("qpd,qnp->qnd", G_qpd, dphi_dxi_qnp)
    Q, N, _ = dphi_dx_qnd.shape
    zeros_qn = jnp.zeros((Q, N), dtype=dphi_dx_qnd.dtype)
    if x_nd.shape[1] == 1:
        dphi_dx_qn3 = jnp.stack([zeros_qn, zeros_qn, dphi_dx_qnd[..., 0]], axis=-1)
    elif x_nd.shape[1] == 2:
        dphi_dx_qn3 = jnp.stack([zeros_qn, dphi_dx_qnd[..., 0],
                                 dphi_dx_qnd[..., 1]], axis=-1)
    else:
        dphi_dx_qn3 = dphi_dx_qnd
    return (dphi_dx_qn3[..., 0], dphi_dx_qn3[..., 1], dphi_dx_qn3[..., 2],
            det_J_q, dphi_dx_qnd)


def _macro_Ge(x_nd, phi_qn, n_model, n_sg):
    """Macro strain map of one element at its quadrature points.

    Parameters
    ----------
    x_nd : jax.Array, shape (N, d)
        Element node coordinates.
    phi_qn : jax.Array, shape (Q, N)
        Basis values.
    n_model : int
        1 beam, 2 plate, 3 solid.
    n_sg : int
        SG dimension.

    Returns
    -------
    jax.Array, shape (Q, 6, H)
        Strain of each macro column, H = 4 beam, 6 plate and solid.
    """
    x_qd = jnp.dot(phi_qn, x_nd)
    Q = x_qd.shape[0]
    if n_model == 3:
        return jnp.repeat(jnp.eye(6)[None], Q, axis=0)
    if n_model == 2:
        mask_ones_sh = (jnp.zeros((6, 6)).at[0, 0].set(1.0)
                        .at[1, 1].set(1.0).at[5, 2].set(1.0))
        mask_y3_sh = (jnp.zeros((6, 6)).at[0, 3].set(1.0)
                      .at[1, 4].set(1.0).at[5, 5].set(1.0))
        y3_q = x_qd[:, n_sg - 1]
        return (mask_ones_sh[None, :, :]
                + mask_y3_sh[None, :, :] * y3_q[:, None, None])
    mask_ones_sh = jnp.zeros((6, 4)).at[0, 0].set(1.0)
    mask_y2_sh = jnp.zeros((6, 4)).at[0, 3].set(-1.0).at[4, 1].set(1.0)
    mask_y3_sh = jnp.zeros((6, 4)).at[0, 2].set(1.0).at[5, 1].set(-1.0)
    y3_q = x_qd[:, n_sg - 1]
    y2_q = jnp.zeros_like(x_qd[:, 0]) if n_sg == 1 else x_qd[:, n_sg - 2]
    return (mask_ones_sh[None, :, :]
            + mask_y2_sh[None, :, :] * y2_q[:, None, None]
            + mask_y3_sh[None, :, :] * y3_q[:, None, None])


# ---- shell

SHELL_NDOF = 6                                              # w1 w2 w3 om1 om2 om3, beam axis first
# parametric node coordinates of the surface elements, from the element table
_REF_NODES = {nn: e["xi_ref"] for (dim, nn), e in ELEMENTS.items() if dim == 2}


def _tying_table(fields, ties):
    """Tying points, weights and inverse tying matrix of an assumed shear field.

    Parameters
    ----------
    fields : callable
        (r, s) -> (2, K) assumed covariant shear [e_r, e_s] of each of K coefficients.
    ties : list of tuple
        K tuples (r, s, l_r, l_s), the tied value l_r e_r + l_s e_s at (r, s).

    Returns
    -------
    xi_t2 : numpy.ndarray, shape (K, 2)
        Tying points.
    lw_t2 : numpy.ndarray, shape (K, 2)
        Weights of the measured value.
    Ainv_kt : numpy.ndarray, shape (K, K)
        Inverse of the tying matrix.
    """
    A_tk = np.array([lr * fields(r, s)[0] + ls * fields(r, s)[1] for r, s, lr, ls in ties])
    return np.array([t[:2] for t in ties]), np.array([t[2:] for t in ties]), np.linalg.inv(A_tk)


def _mitc9_fields(r, s):
    """MITC9 assumed covariant shear basis (Bucalem and Bathe 1993).

    Parameters
    ----------
    r, s : float or jax.Array, shape (Q,)
        Parametric coordinates.

    Returns
    -------
    f_r, f_s : numpy.ndarray, shape (12,), or jax.Array, shape (Q, 12)
        Coefficient basis of e_r and of e_s.
    """
    z = 0.0 * r
    one = z + 1.0
    m_r = (one, r, s, r * s, s * s, r * s * s)
    m_s = (one, s, r, r * s, r * r, r * r * s)
    return (np.array(m_r + (z,) * 6) if np.ndim(r) == 0 else jnp.stack(m_r + (z,) * 6, -1),
            np.array((z,) * 6 + m_s) if np.ndim(r) == 0 else jnp.stack((z,) * 6 + m_s, -1))


_A9, _B9 = 1.0 / np.sqrt(3.0), np.sqrt(0.6)
# MITC9 transverse shear tying points (Bucalem and Bathe 1993, Chapelle and Bathe 2011 Fig. 8.9), 8- and 9-node quads
_TYING_9 = (_mitc9_fields,) + _tying_table(_mitc9_fields,
                                           [(r, s, 1.0, 0.0) for r in (-_A9, _A9) for s in (-1.0, 0.0, 1.0)] +
                                           [(r, s, 0.0, 1.0) for s in (-_A9, _A9) for r in (-1.0, 0.0, 1.0)])


def _plane_rr(r, s, xp):
    """Basis of the assumed e_rr of MITC9: 1, r, s, rs, s^2, rs^2, shape (..., 6)."""
    return xp.stack([0.0 * r + 1.0, r, s, r * s, s * s, r * s * s], -1)


def _plane_ss(r, s, xp):
    """Basis of the assumed e_ss of MITC9: 1, s, r, rs, r^2, r^2 s, shape (..., 6)."""
    return xp.stack([0.0 * r + 1.0, s, r, r * s, r * r, r * r * s], -1)


def _plane_bilinear(r, s, xp):
    """Bilinear basis 1, r, s, rs of the assumed e_rs of MITC9, shape (..., 4)."""
    return xp.stack([0.0 * r + 1.0, r, s, r * s], -1)


def _plane_table(parts):
    """Tying tables of the MITC9 in-plane strains.

    Parameters
    ----------
    parts : list of tuple
        (component "rr" | "ss" | "rs", basis function, tying points (k, 2)).

    Returns
    -------
    tuple of tuple
        (component, points (k, 2), basis function, inverse tying matrix (k, k)) per component.
    """
    return tuple((c, np.array(p, float), f, np.linalg.inv(f(np.array(p)[:, 0], np.array(p)[:, 1], np)))
                 for c, f, p in parts)


# MITC9 in-plane tying points (Chapelle and Bathe 2011 Fig. 8.9), for the membrane and the curvature rows
_PLANE_9 = _plane_table([("rr", _plane_rr, [(r, s) for r in (-_A9, _A9) for s in (-_B9, 0.0, _B9)]),
                         ("ss", _plane_ss, [(r, s) for s in (-_A9, _A9) for r in (-_B9, 0.0, _B9)]),
                         ("rs", _plane_bilinear, [(r, s) for r in (-_A9, _A9) for s in (-_A9, _A9)])])
# MITC4+ tying points A to E (Ko, Lee and Bathe 2017, Fig. 4 and Eq. 17)
_M4P_TIE = ((0.0, 1.0), (0.0, -1.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 0.0))
# MITC3+ tying points A to F (Lee, Lee and Bathe 2014, Table 1, d = 1/10000)
_D3P = 1.0e-4
_M3P_TIE = ((1 / 6, 2 / 3), (2 / 3, 1 / 6), (1 / 6, 1 / 6), (1 / 3 + _D3P, 1 / 3 - 2 * _D3P),
            (1 / 3 - 2 * _D3P, 1 / 3 + _D3P), (1 / 3 + _D3P, 1 / 3 + _D3P))


def _shell_points(x_nd, e3, phi_pn, dphi_pnp, perm):
    """Surface derivatives, frame, points and metric of a shell element at P points.

    Parameters
    ----------
    x_nd : jax.Array, shape (N, 3)
        Element node coordinates.
    e3 : jax.Array, shape (3,)
        Wall normal of the element.
    phi_pn : jax.Array, shape (P, N)
        Basis values at the points.
    dphi_pnp : jax.Array, shape (P, N, 2)
        Parametric basis gradients at the points.
    perm : tuple of int, length 3
        Axes (ax, cross0, cross1) (static).

    Returns
    -------
    tuple of 8 jax.Array
        D1, D2 (P, N) surface derivatives, dJ (P,) area Jacobian, xi1, xi2, yv (P, 3) frame a1, a2, n,
        x (P, 3) points, the frame and points in perm order, Gm (P, 4) metric G11 G12 G21 G22.
    """
    Ja_p3 = dphi_pnp[:, :, 0] @ x_nd
    Jb_p3 = dphi_pnp[:, :, 1] @ x_nd
    a2_p3 = Ja_p3 / jnp.linalg.norm(Ja_p3, axis=1, keepdims=True)
    a1_p3 = Jb_p3 - jnp.einsum("pi,pi->p", Jb_p3, a2_p3)[:, None] * a2_p3
    a1_p3 = a1_p3 / jnp.linalg.norm(a1_p3, axis=1, keepdims=True)
    n_p3 = jnp.cross(a1_p3, a2_p3)
    sgn_p1 = jnp.where(n_p3 @ e3 < 0.0, -1.0, 1.0)[:, None]      # normal along e3
    a1_p3, n_p3 = sgn_p1 * a1_p3, sgn_p1 * n_p3
    G11_p, G12_p, G21_p, G22_p = (jnp.einsum("pi,pi->p", a, J)
                                  for a, J in ((a1_p3, Ja_p3), (a1_p3, Jb_p3), (a2_p3, Ja_p3), (a2_p3, Jb_p3)))
    det_p1 = (G11_p * G22_p - G12_p * G21_p)[:, None]
    D1_pn = (G22_p[:, None] * dphi_pnp[:, :, 0] - G21_p[:, None] * dphi_pnp[:, :, 1]) / det_p1
    D2_pn = (-G12_p[:, None] * dphi_pnp[:, :, 0] + G11_p[:, None] * dphi_pnp[:, :, 1]) / det_p1
    perm_3 = np.array(perm)
    return (D1_pn, D2_pn, jnp.linalg.norm(jnp.cross(Ja_p3, Jb_p3), axis=1), a1_p3[:, perm_3], a2_p3[:, perm_3],
            n_p3[:, perm_3], (phi_pn @ x_nd)[:, perm_3], jnp.stack([G11_p, G12_p, G21_p, G22_p], axis=1))


def _shell_op_rows(op, phi_n, D1_n, D2_n, xi1_3, xi2_3, yv_3):
    """Strain rows and drilling row of a shell element at one point.

    Parameters
    ----------
    op : str
        "h" (SG derivatives) | "1" (value of the macro derivative along x1).
    phi_n : jax.Array, shape (N,)
        Basis values.
    D1_n, D2_n : jax.Array, shape (N,)
        Surface derivatives.
    xi1_3, xi2_3, yv_3 : jax.Array, shape (3,)
        Frame a1, a2, n.

    Returns
    -------
    B_sk : jax.Array, shape (8, 6N)
        Rows [e11 e22 2e12 K11 K22 K12+K21 2g13 2g23].
    Dr_k : jax.Array, shape (6N,)
        Drilling row.
    """
    if op == "h":
        Da_n1, Db_n1, Nv_n1 = D1_n[:, None], D2_n[:, None], phi_n[:, None]
    else:
        Da_n1, Db_n1, Nv_n1 = xi1_3[0] * phi_n[:, None], xi2_3[0] * phi_n[:, None], jnp.zeros_like(phi_n)[:, None]
    z_n3 = jnp.zeros((phi_n.shape[0], 3), dtype=D1_n.dtype)

    def row(t, r):
        return jnp.concatenate([t, r], axis=1).reshape(-1)
    B_sk = jnp.stack([row(Da_n1 * xi1_3, z_n3), row(Db_n1 * xi2_3, z_n3), row(Db_n1 * xi1_3 + Da_n1 * xi2_3, z_n3),
                      row(z_n3, Da_n1 * xi2_3), row(z_n3, -Db_n1 * xi1_3), row(z_n3, Db_n1 * xi2_3 - Da_n1 * xi1_3),
                      row(Da_n1 * yv_3, Nv_n1 * xi2_3), row(Db_n1 * yv_3, -Nv_n1 * xi1_3)])
    return B_sk, row(-0.5 * (Da_n1 * xi2_3 - Db_n1 * xi1_3), Nv_n1 * yv_3)


def _from_covariant(ert_qk, est_qk, Gm_q):
    """Covariant shears (e_rt, e_st) turned back to the frame of the Gauss points.

    Parameters
    ----------
    ert_qk, est_qk : jax.Array, shape (Q, K)
        Covariant shears.
    Gm_q : jax.Array, shape (Q, 4)
        Metric G11 G12 G21 G22.

    Returns
    -------
    jax.Array, shape (Q, 2, K)
        Rows [2g13, 2g23].
    """
    G11_q1, G12_q1, G21_q1, G22_q1 = (Gm_q[:, i:i + 1] for i in range(4))
    det_q1 = G11_q1 * G22_q1 - G12_q1 * G21_q1
    return jnp.stack([(G22_q1 * ert_qk - G21_q1 * est_qk) / det_q1,
                      (-G12_q1 * ert_qk + G11_q1 * est_qk) / det_q1], axis=1)


def _tied_points(x_nd, e3, perm, nn, xi_t2):
    """Strain rows of a surface element at its tying points, frame rebuilt there.

    Parameters
    ----------
    x_nd : jax.Array, shape (N, 3)
        Element node coordinates.
    e3 : jax.Array, shape (3,)
        Wall normal.
    perm : tuple of int
        Axes (static).
    nn : int
        Nodes of the element.
    xi_t2 : array_like, shape (T, 2)
        Tying points.

    Returns
    -------
    B_tsk : jax.Array, shape (T, 8, 6N)
        Strain rows.
    Gm_t : jax.Array, shape (T, 4)
        Metric.
    xi1_t3, xi2_t3, yv_t3 : jax.Array, shape (T, 3)
        Frame.
    """
    phi_tn, dphi_tnp = (jnp.asarray(a) for a in shell_basis(nn, np.asarray(xi_t2, float)))
    D1_tn, D2_tn, _, xi1_t3, xi2_t3, yv_t3, _, Gm_t = _shell_points(x_nd, e3, phi_tn, dphi_tnp, perm)
    return (jax.vmap(partial(_shell_op_rows, "h"))(phi_tn, D1_tn, D2_tn, xi1_t3, xi2_t3, yv_t3)[0], Gm_t,
            xi1_t3, xi2_t3, yv_t3)


def _shell_tied_shear(x_nd, e3, phi_qn, perm, shear, Gm_q):
    """Assumed transverse shear rows of a surface element at its Gauss points.

    Parameters
    ----------
    x_nd : jax.Array, shape (N, 3)
        Element node coordinates.
    e3 : jax.Array, shape (3,)
        Wall normal.
    phi_qn : jax.Array, shape (Q, N)
        Basis values.
    perm : tuple of int
        Axes (static).
    shear : str
        "mitc9" | "mitc4p" | "mitc3p".
    Gm_q : jax.Array, shape (Q, 4)
        Metric at the Gauss points.

    Returns
    -------
    jax.Array, shape (Q, 2, 6N)
        Rows [2g13, 2g23].

    Raises
    ------
    InputError
        Unknown shear rule.
    """
    nn = x_nd.shape[0]
    xi_q2 = phi_qn @ jnp.asarray(_REF_NODES[nn])            # Gauss points in parametric coordinates
    if shear == "mitc3p":
        return _mitc3p_tied(x_nd, e3, perm, None, xi_q2, Gm_q)
    if shear == "mitc4p":
        return _mitc4_cov(x_nd, e3, perm, xi_q2, Gm_q)
    if shear != "mitc9":
        raise InputError("msg: surface element rule is mitc9, mitc4p, mitc3p or none, got %r" % (shear,))
    fields, xi_t2, lw_t2, Ainv_kt = _TYING_9
    B_tsk, Gm_t, _, _, _ = _tied_points(x_nd, e3, perm, nn, xi_t2)
    Bt_t2k = B_tsk[:, 6:]
    er_tk = Gm_t[:, 0:1] * Bt_t2k[:, 0] + Gm_t[:, 2:3] * Bt_t2k[:, 1]       # gamma . g_r at each tying point
    es_tk = Gm_t[:, 1:2] * Bt_t2k[:, 0] + Gm_t[:, 3:4] * Bt_t2k[:, 1]       # gamma . g_s
    coef_ck = jnp.asarray(Ainv_kt) @ (jnp.asarray(lw_t2[:, 0:1]) * er_tk + jnp.asarray(lw_t2[:, 1:2]) * es_tk)
    f_r_qc, f_s_qc = fields(xi_q2[:, 0], xi_q2[:, 1])
    return _from_covariant(f_r_qc @ coef_ck, f_s_qc @ coef_ck, Gm_q)


def _mitc4_cov(x_nd, e3, perm, xi_q2, Gm_q):
    """MITC4 covariant transverse shear of the MITC4+ quad (Ko, Lee and Bathe 2017, Eq. 6).

    Parameters
    ----------
    x_nd : jax.Array, shape (4, 3)
        Element node coordinates.
    e3 : jax.Array, shape (3,)
        Wall normal.
    perm : tuple of int
        Axes (static).
    xi_q2 : jax.Array, shape (Q, 2)
        Gauss points in parametric coordinates.
    Gm_q : jax.Array, shape (Q, 4)
        Metric at the Gauss points.

    Returns
    -------
    jax.Array, shape (Q, 2, 24)
        Rows [2g13, 2g23].
    """
    B_tsk, Gm_t, _, _, _ = _tied_points(x_nd, e3, perm, 4, _M4P_TIE[:4])
    Bt_t2k = B_tsk[:, 6:]
    er_tk = Gm_t[:, 0:1] * Bt_t2k[:, 0] + Gm_t[:, 2:3] * Bt_t2k[:, 1]      # gamma . g_r at A, B, C, D
    es_tk = Gm_t[:, 1:2] * Bt_t2k[:, 0] + Gm_t[:, 3:4] * Bt_t2k[:, 1]      # gamma . g_s
    r_q1, s_q1 = xi_q2[:, 0:1], xi_q2[:, 1:2]
    return _from_covariant(0.5 * (1.0 + s_q1) * er_tk[0] + 0.5 * (1.0 - s_q1) * er_tk[1],
                           0.5 * (1.0 + r_q1) * es_tk[2] + 0.5 * (1.0 - r_q1) * es_tk[3], Gm_q)


def _bubble_rows(f_p, fr_p, fs_p, Gm_p):
    """Strain rows of the MITC3+ bubble rotation columns q1, q2 at P points (Lee, Lee and Bathe 2014, Eq. 7-8).

    Parameters
    ----------
    f_p, fr_p, fs_p : jax.Array, shape (P,)
        Bubble f4 and its r, s derivatives.
    Gm_p : jax.Array, shape (P, 4)
        Metric.

    Returns
    -------
    jax.Array, shape (P, 8, 2)
        Rows [e11 e22 2e12 K11 K22 K12+K21 2g13 2g23].
    """
    G11_p, G12_p, G21_p, G22_p = (Gm_p[:, i] for i in range(4))
    det_p = G11_p * G22_p - G12_p * G21_p
    d1_p, d2_p = (G22_p * fr_p - G21_p * fs_p) / det_p, (-G12_p * fr_p + G11_p * fs_p) / det_p
    z_p = jnp.zeros_like(f_p)
    st = jnp.stack
    return st([st([z_p, z_p], -1), st([z_p, z_p], -1), st([z_p, z_p], -1), st([z_p, d1_p], -1),
               st([-d2_p, z_p], -1), st([-d1_p, d2_p], -1), st([z_p, f_p], -1), st([-f_p, z_p], -1)], 1)


def _f4(xi_p2):
    """Cubic bubble f4 = 27 r s (1 - r - s) (Lee, Lee and Bathe 2014, Eq. 7) and its derivatives.

    Parameters
    ----------
    xi_p2 : array_like, shape (P, 2)
        Parametric points.

    Returns
    -------
    f_p, fr_p, fs_p : jax.Array, shape (P,)
        f4, df4/dr, df4/ds.
    """
    r_p, s_p = xi_p2[:, 0], xi_p2[:, 1]
    return 27.0 * r_p * s_p * (1.0 - r_p - s_p), 27.0 * s_p * (1.0 - 2.0 * r_p - s_p), \
        27.0 * r_p * (1.0 - r_p - 2.0 * s_p)


def _mitc3p_tied(x_nd, e3, perm, bubble, xi_q2, Gm_q):
    """MITC3+ assumed transverse shear (Lee, Lee and Bathe 2014, Eq. 16-17) at the Gauss points.

    Parameters
    ----------
    x_nd : jax.Array, shape (3, 3)
        Element node coordinates.
    e3 : jax.Array, shape (3,)
        Wall normal.
    perm : tuple of int
        Axes (static).
    bubble : None or True
        None for the corner columns (K = 18), True for the 2 bubble columns.
    xi_q2 : jax.Array, shape (Q, 2)
        Gauss points in parametric coordinates.
    Gm_q : jax.Array, shape (Q, 4)
        Metric at the Gauss points.

    Returns
    -------
    jax.Array, shape (Q, 2, K)
        Rows [2g13, 2g23].
    """
    B_tsk, Gm_t, _, _, _ = _tied_points(x_nd, e3, perm, 3, _M3P_TIE)
    Bt_t2k = (B_tsk if bubble is None else _bubble_rows(*_f4(jnp.asarray(_M3P_TIE)), Gm_t))[:, 6:]
    er_tk = Gm_t[:, 0:1] * Bt_t2k[:, 0] + Gm_t[:, 2:3] * Bt_t2k[:, 1]      # gamma . g_r at each tying point
    es_tk = Gm_t[:, 1:2] * Bt_t2k[:, 0] + Gm_t[:, 3:4] * Bt_t2k[:, 1]      # gamma . g_s
    r_q1, s_q1 = xi_q2[:, 0:1], xi_q2[:, 1:2]
    c_k = (er_tk[5] - er_tk[3]) - (es_tk[5] - es_tk[4])
    con_k = (er_tk[2] + es_tk[2]) / 3.0
    return _from_covariant(2.0 / 3.0 * (er_tk[1] - 0.5 * es_tk[1]) + con_k + c_k * (3.0 * s_q1 - 1.0) / 3.0,
                           2.0 / 3.0 * (es_tk[0] - 0.5 * er_tk[0]) + con_k + c_k * (1.0 - 3.0 * r_q1) / 3.0, Gm_q)


def _mitc3p_bubble(pts, x_nd, e3, phi_qn, perm):
    """Rows of the MITC3+ bubble columns at the Gauss points, shear tied as the corner columns.

    Parameters
    ----------
    pts : tuple
        _shell_points at the Gauss points.
    x_nd : jax.Array, shape (3, 3)
        Element node coordinates.
    e3 : jax.Array, shape (3,)
        Wall normal.
    phi_qn : jax.Array, shape (Q, 3)
        Basis values.
    perm : tuple of int
        Axes (static).

    Returns
    -------
    jax.Array, shape (Q, 8, 2)
        Bubble rows.
    """
    Gm_q = pts[7]
    xi_q2 = phi_qn @ jnp.asarray(_REF_NODES[3])
    Bq_qsb = _bubble_rows(*_f4(xi_q2), Gm_q)
    return Bq_qsb.at[:, 6:].set(_mitc3p_tied(x_nd, e3, perm, True, xi_q2, Gm_q))


def _condense(S_qsk, Bq_qsb, C_ss, dA_q):
    """Strain rows with the MITC3+ bubble statically condensed on the element (Lee, Lee and Bathe 2014, sec. 2.2).

    Parameters
    ----------
    S_qsk : jax.Array, shape (Q, 8, K)
        Strain sources.
    Bq_qsb : jax.Array, shape (Q, 8, 2), or None
        Bubble rows, None for no bubble.
    C_ss : jax.Array, shape (8, 8)
        Wall law.
    dA_q : jax.Array, shape (Q,)
        Area weights.

    Returns
    -------
    jax.Array, shape (Q, 8, K)
        S - Bq Kqq^-1 int Bq^T C S dA, S itself when Bq_qsb is None.
    """
    if Bq_qsb is None:
        return S_qsk
    CBq_qsb = jnp.einsum("ij,qjb,q->qib", C_ss, Bq_qsb, dA_q)
    Kqq_bb = jnp.einsum("qia,qib->ab", Bq_qsb, CBq_qsb)
    return S_qsk - jnp.einsum("qib,bk->qik", Bq_qsb,
                              jnp.linalg.solve(Kqq_bb, jnp.einsum("qib,qik->bk", CBq_qsb, S_qsk)))


def _shell_bubble(shear, T_qss, pts, x_nd, e3, phi_qn, perm):
    """MITC3+ bubble rows in the material frame for shear "mitc3p", else None.

    Parameters
    ----------
    shear : str
        Element rule.
    T_qss : jax.Array, shape (Q, 8, 8), or None
        Turn to the material frame.
    pts : tuple
        _shell_points at the Gauss points.
    x_nd, e3, phi_qn, perm
        As in _mitc3p_bubble.

    Returns
    -------
    jax.Array, shape (Q, 8, 2), or None
    """
    return _turn(T_qss, _mitc3p_bubble(pts, x_nd, e3, phi_qn, perm)) if shear == "mitc3p" else None


def _mitc4p_membrane(x_nd, e3, phi_qn, perm, Gm_q):
    """MITC4+ assumed membrane rows (Ko, Lee and Bathe 2017, Eq. 9, 11, 17, 24, 27) at the Gauss points.

    Parameters
    ----------
    x_nd : jax.Array, shape (4, 3)
        Element node coordinates.
    e3 : jax.Array, shape (3,)
        Wall normal.
    phi_qn : jax.Array, shape (Q, 4)
        Basis values.
    perm : tuple of int
        Axes (static).
    Gm_q : jax.Array, shape (Q, 4)
        Metric at the Gauss points.

    Returns
    -------
    jax.Array, shape (Q, 3, 24)
        Rows [e11 e22 2e12].
    """
    B_tsk, Gm_t, _, _, _ = _tied_points(x_nd, e3, perm, 4, _M4P_TIE)
    Bm_t3k = B_tsk[:, :3]
    ref_n2 = np.array(_REF_NODES[4])
    xr_3, xs_3, xd_3 = (jnp.asarray(c / 4.0) @ x_nd for c in (ref_n2[:, 0], ref_n2[:, 1], ref_n2[:, 0] * ref_n2[:, 1]))
    Mi_22 = jnp.linalg.inv(jnp.array([[xr_3 @ xr_3, xr_3 @ xs_3], [xs_3 @ xr_3, xs_3 @ xs_3]]))
    mr_3, ms_3 = Mi_22[0, 0] * xr_3 + Mi_22[0, 1] * xs_3, Mi_22[1, 0] * xr_3 + Mi_22[1, 1] * xs_3
    cr, cs = xd_3 @ mr_3, xd_3 @ ms_3
    d = cr * cr + cs * cs - 1.0
    aA, aB, aC, aD, aE = cr * (cr - 1) / (2 * d), cr * (cr + 1) / (2 * d), cs * (cs - 1) / (2 * d), \
        cs * (cs + 1) / (2 * d), 2 * cr * cs / d

    def cov(k, u, v):                                       # g_u . E . g_v at tying point k from [e11 e22 2e12]
        Gm_4 = Gm_t[k]
        gu, gv = (Gm_4[0], Gm_4[2]) if u == "r" else (Gm_4[1], Gm_4[3]), \
            (Gm_4[0], Gm_4[2]) if v == "r" else (Gm_4[1], Gm_4[3])
        return gu[0] * gv[0] * Bm_t3k[k, 0] + gu[1] * gv[1] * Bm_t3k[k, 1] + \
            0.5 * (gu[0] * gv[1] + gu[1] * gv[0]) * Bm_t3k[k, 2]
    eA_k, eB_k, eC_k, eD_k, eE_k = cov(0, "r", "r"), cov(1, "r", "r"), cov(2, "s", "s"), cov(3, "s", "s"), \
        cov(4, "r", "s")
    xi_q2 = phi_qn @ jnp.asarray(_REF_NODES[4])
    r_q1, s_q1 = xi_q2[:, 0:1], xi_q2[:, 1:2]
    err_qk = (0.5 * (1 - 2 * aA + s_q1 + 2 * aA * s_q1 * s_q1) * eA_k
              + 0.5 * (1 - 2 * aB - s_q1 + 2 * aB * s_q1 * s_q1) * eB_k
              + (s_q1 * s_q1 - 1) * (aC * eC_k + aD * eD_k + aE * eE_k))                          # Eq. 27a
    ess_qk = ((r_q1 * r_q1 - 1) * (aA * eA_k + aB * eB_k + aE * eE_k)
              + 0.5 * (1 - 2 * aC + r_q1 + 2 * aC * r_q1 * r_q1) * eC_k
              + 0.5 * (1 - 2 * aD - r_q1 + 2 * aD * r_q1 * r_q1) * eD_k)                          # Eq. 27b
    ers_qk = (0.25 * (r_q1 + 4 * aA * r_q1 * s_q1) * eA_k + 0.25 * (-r_q1 + 4 * aB * r_q1 * s_q1) * eB_k
              + 0.25 * (s_q1 + 4 * aC * r_q1 * s_q1) * eC_k
              + 0.25 * (-s_q1 + 4 * aD * r_q1 * s_q1) * eD_k + (1 + aE * r_q1 * s_q1) * eE_k)     # Eq. 27c
    return _from_tensor(err_qk, ess_qk, ers_qk, Gm_q)


def _from_tensor(err_qk, ess_qk, ers_qk, Gm_q):
    """Covariant in-plane strains turned back to [e11 e22 2e12] at the Gauss points.

    Parameters
    ----------
    err_qk, ess_qk, ers_qk : jax.Array, shape (Q, K)
        Covariant e_rr, e_ss, e_rs.
    Gm_q : jax.Array, shape (Q, 4)
        Metric at the Gauss points.

    Returns
    -------
    jax.Array, shape (Q, 3, K)
        Rows [e11 e22 2e12].
    """
    G11_q1, G12_q1, G21_q1, G22_q1 = (Gm_q[:, i:i + 1] for i in range(4))
    det_q1 = G11_q1 * G22_q1 - G12_q1 * G21_q1
    P00_q1, P01_q1, P10_q1, P11_q1 = G22_q1 / det_q1, -G12_q1 / det_q1, -G21_q1 / det_q1, G11_q1 / det_q1
    return jnp.stack([P00_q1 * P00_q1 * err_qk + 2 * P00_q1 * P10_q1 * ers_qk + P10_q1 * P10_q1 * ess_qk,
                      P01_q1 * P01_q1 * err_qk + 2 * P01_q1 * P11_q1 * ers_qk + P11_q1 * P11_q1 * ess_qk,
                      2 * (P00_q1 * P01_q1 * err_qk + (P00_q1 * P11_q1 + P10_q1 * P01_q1) * ers_qk
                           + P10_q1 * P11_q1 * ess_qk)], axis=1)


def _shell_tied_plane(x_nd, e3, phi_qn, perm, Gm_q):
    """MITC9 in-plane rows (membrane and curvature) of the 8- and 9-node quad at the Gauss points.

    Parameters
    ----------
    x_nd : jax.Array, shape (N, 3)
        Element node coordinates, N = 8 | 9.
    e3 : jax.Array, shape (3,)
        Wall normal.
    phi_qn : jax.Array, shape (Q, N)
        Basis values.
    perm : tuple of int
        Axes (static).
    Gm_q : jax.Array, shape (Q, 4)
        Metric at the Gauss points.

    Returns
    -------
    jax.Array, shape (Q, 6, 6N)
        Rows [e11 e22 2e12 K11 K22 K12+K21].
    """
    nn = x_nd.shape[0]
    xi_q2 = phi_qn @ jnp.asarray(_REF_NODES[nn])
    B_tsk, Gm_t, _, _, _ = _tied_points(x_nd, e3, perm, nn, np.concatenate([p for _, p, _, _ in _PLANE_9]))
    g = {"r": (Gm_t[:, 0:1], Gm_t[:, 2:3]), "s": (Gm_t[:, 1:2], Gm_t[:, 3:4])}
    out = []
    for k in (0, 3):
        a_tk, b_tk, c_tk = B_tsk[:, k], B_tsk[:, k + 1], B_tsk[:, k + 2]
        tied, i0 = {}, 0
        for comp, p, f, inv in _PLANE_9:
            u, v = g[comp[0]], g[comp[1]]
            m_tk = (u[0] * v[0] * a_tk + u[1] * v[1] * b_tk + 0.5 * (u[0] * v[1] + u[1] * v[0]) * c_tk)[i0:i0 + len(p)]
            tied[comp] = f(xi_q2[:, 0], xi_q2[:, 1], jnp) @ (jnp.asarray(inv) @ m_tk)
            i0 += len(p)
        out.append(_from_tensor(tied["rr"], tied["ss"], tied["rs"], Gm_q))
    return jnp.concatenate(out, axis=1)


def _shell_drill_restore(T_q2k, Dr_qk, yv_q3):
    """Tied shear rows of a quad with the drilling part of the rotation columns replaced by the drilling kinematics.

    Parameters
    ----------
    T_q2k : jax.Array, shape (Q, 2, 6N)
        Tied shear rows.
    Dr_qk : jax.Array, shape (Q, 6N)
        Drilling rows.
    yv_q3 : jax.Array, shape (Q, 3)
        Normal.

    Returns
    -------
    jax.Array, shape (Q, 2, 6N)
        Rows [2g13, 2g23].
    """
    Q = T_q2k.shape[0]
    T_q2ni = T_q2k.reshape(Q, 2, -1, SHELL_NDOF)
    c_q2n3 = T_q2ni[..., 3:]
    cn_q2n = jnp.einsum("qiak,qk->qia", c_q2n3, yv_q3)
    kap_w_qn3 = -Dr_qk.reshape(Q, -1, SHELL_NDOF)[..., :3]        # w coefficients of 1/2 [(w.a2),1 - (w.a1),2]
    tr_q2n3 = T_q2ni[..., :3] + jnp.sum(cn_q2n, axis=2)[:, :, None, None] * kap_w_qn3[:, None]
    return jnp.concatenate([tr_q2n3, c_q2n3 - cn_q2n[..., None] * yv_q3[:, None, None, :]], axis=3).reshape(Q, 2, -1)


def _line_tied_rows(x_nd, e3, phi_qn, perm, rows):
    """MITC tying of a line element strip: rows sampled at nl - 1 Gauss-Legendre points of r on both strip edges.

    Parameters
    ----------
    x_nd : jax.Array, shape (2 nl, 3)
        Strip node coordinates.
    e3 : jax.Array, shape (3,)
        Wall normal.
    phi_qn : jax.Array, shape (Q, 2 nl)
        Basis values.
    perm : tuple of int
        Axes (static).
    rows : tuple of int
        Strain row indices to tie (static).

    Returns
    -------
    jax.Array, shape (Q, len(rows), 6N)
        Tied rows at the Gauss points.
    """
    nl = x_nd.shape[0] // 2
    rt_l = np.polynomial.legendre.leggauss(nl - 1)[0]
    xi_t2 = np.array([(a, b) for b in (-1.0, 1.0) for a in rt_l])
    phi_tn, dphi_tnp = (jnp.asarray(a) for a in strip_basis(nl, xi_t2))
    D1_tn, D2_tn, _, xi1_t3, xi2_t3, yv_t3, _, _ = _shell_points(x_nd, e3, phi_tn, dphi_tnp, perm)
    Bt_trk = jax.vmap(partial(_shell_op_rows, "h"))(phi_tn, D1_tn, D2_tn, xi1_t3, xi2_t3, yv_t3)[0][:, list(rows)]
    rn_n = np.linspace(-1.0, 1.0, nl)
    ref_n2 = np.concatenate([np.stack([rn_n, -np.ones(nl)], 1), np.stack([rn_n[::-1], np.ones(nl)], 1)])
    xi_q2 = phi_qn @ jnp.asarray(ref_n2)
    r_q, s_q = xi_q2[:, 0], xi_q2[:, 1]
    M = []
    for k in range(nl - 1):
        m_q = jnp.ones_like(r_q)
        for j in range(nl - 1):
            if j != k:
                m_q = m_q * (r_q - rt_l[j]) / (rt_l[k] - rt_l[j])
        M.append(m_q)
    M_ql = jnp.stack(M, axis=1)
    P_qt = jnp.concatenate([M_ql * (0.5 * (1.0 - s_q))[:, None], M_ql * (0.5 * (1.0 + s_q))[:, None]], axis=1)
    return jnp.einsum("qt,tin->qin", P_qt, Bt_trk)


def _shell_B(op, pts, x_nd, e3, phi_qn, perm, shear):
    """Strain rows of a shell element at its Gauss points, with the element's tying rule.

    Parameters
    ----------
    op : int, traced int or None
        None or 0 "h" (MITC rows), 1 "1".
    pts : tuple
        _shell_points at the Gauss points.
    x_nd : jax.Array, shape (N, 3)
        Element node coordinates.
    e3 : jax.Array, shape (3,)
        Wall normal.
    phi_qn : jax.Array, shape (Q, N)
        Basis values.
    perm : tuple of int
        Axes (static).
    shear : str
        Element rule.

    Returns
    -------
    jax.Array, shape (Q, 8, 6N)
        Strain rows.
    """
    D1_qn, D2_qn, _, xi1_q3, xi2_q3, yv_q3, _, Gm_q = pts

    def rows_h():
        B_qsk, Dr_qk = jax.vmap(partial(_shell_op_rows, "h"))(phi_qn, D1_qn, D2_qn, xi1_q3, xi2_q3, yv_q3)
        if shear == "mitc_line":                            # line element strip of 3 to 5 nodes, g23 tied
            return B_qsk.at[:, 7, :].set(_line_tied_rows(x_nd, e3, phi_qn, perm, (7,))[:, 0])
        if shear == "none":                                 # 6-node triangle, untied
            return B_qsk
        T_q2k = _shell_tied_shear(x_nd, e3, phi_qn, perm, shear, Gm_q)
        if shear != "mitc3p":                               # quads: drilling part of the tied rotation columns
            T_q2k = _shell_drill_restore(T_q2k, Dr_qk, yv_q3)
        if shear == "mitc9":                                # in-plane rows tied too (full MITC9)
            B_qsk = B_qsk.at[:, :6].set(_shell_tied_plane(x_nd, e3, phi_qn, perm, Gm_q))
        elif shear == "mitc4p":                             # MITC4+ membrane rows
            B_qsk = B_qsk.at[:, :3].set(_mitc4p_membrane(x_nd, e3, phi_qn, perm, Gm_q))
        return jnp.concatenate([B_qsk[:, :6], T_q2k], axis=1)

    def rows_1():
        return jax.vmap(partial(_shell_op_rows, "1"))(phi_qn, D1_qn, D2_qn, xi1_q3, xi2_q3, yv_q3)[0]
    return rows_h() if op is None else jax.lax.switch(op, (rows_h, rows_1))


def _shell_macro_rows(n_model, xi1_3, xi2_3, yv_3, x_3):
    """Macro strain rows of a shell at one point.

    Parameters
    ----------
    n_model : int
        3 (e = [G11 G22 G33 2G23 2G13 2G12]) | 1 (e = [g11 k1 k2 k3]).
    xi1_3, xi2_3, yv_3 : jax.Array, shape (3,)
        Frame a1, a2, n.
    x_3 : jax.Array, shape (3,)
        Point.

    Returns
    -------
    jax.Array, shape (8, H)
        H = 6 (n_model 3) | 4 (n_model 1).

    Raises
    ------
    InputError
        n_model other than 1 or 3.
    """
    X11, X21, X31 = xi1_3
    X12, X22, X32 = xi2_3
    C31, C32, C33 = yv_3
    z = jnp.zeros_like(X11)
    st = jnp.stack
    if n_model == 3:
        return st([st([X11**2, X21**2, X31**2, X31*X21, X11*X31, X11*X21]),
                   st([X12**2, X22**2, X32**2, X32*X22, X32*X12, X12*X22]),
                   st([2*X11*X12, 2*X22*X21, 2*X31*X32, X22*X31 + X32*X21, X12*X31 + X32*X11,
                       X12*X21 + X11*X22]),
                   st([z] * 6), st([z] * 6), st([z] * 6),
                   st([C31*X11, C32*X21, C33*X31, 0.5*(X31*C32 + X21*C33), 0.5*(X31*C31 + X11*C33),
                       0.5*(X21*C31 + X11*C32)]),
                   st([C31*X12, C32*X22, C33*X32, 0.5*(X32*C32 + X22*C33), 0.5*(X32*C31 + X12*C33),
                       0.5*(X22*C31 + X12*C32)])])
    if n_model != 1:
        raise InputError("msg: shell n_model is 1 or 3, got %r" % (n_model,))
    x2, x3 = x_3[1], x_3[2]
    Rn1, Rn2 = x2 * X31 - x3 * X21, x2 * X32 - x3 * X22
    swept = x2 * C33 - x3 * C32
    return st([st([X11**2, X11 * Rn1, X11**2 * x3, -(X11**2) * x2]),
               st([X12**2, X12 * Rn2, X12**2 * x3, -(X12**2) * x2]),
               st([2 * X11 * X12, X11 * Rn2 + X12 * Rn1, 2 * X11 * X12 * x3, -2 * X11 * X12 * x2]),
               st([z, X11 * X12, X11 * X22, X11 * X32]),
               st([z, -X12 * X11, -X12 * X21, -X12 * X31]),
               st([z, X12**2 - X11**2, X12 * X22 - X11 * X21, X12 * X32 - X11 * X31]),
               st([X11 * C31, X11 * swept, X11 * C31 * x3, -X11 * C31 * x2]),
               st([X12 * C31, X12 * swept, X12 * C31 * x3, -X12 * C31 * x2])])


def _shell_macro_Ge(pts, n_model):
    """Macro strain map of a shell element at its Gauss points.

    Parameters
    ----------
    pts : tuple
        _shell_points at the Gauss points.
    n_model : int
        1 | 3.

    Returns
    -------
    jax.Array, shape (Q, 8, H)
        Macro strain rows.
    """
    _, _, _, xi1_q3, xi2_q3, yv_q3, x_q3, _ = pts
    return jax.vmap(partial(_shell_macro_rows, n_model))(xi1_q3, xi2_q3, yv_q3, x_q3)


def _shell_material_turn(pts, e1, perm):
    """Turn of the strain rows from the element frame to the material frame (e1 projected on the tangent plane).

    Parameters
    ----------
    pts : tuple
        _shell_points at the Gauss points.
    e1 : jax.Array, shape (3,)
        Yaml fiber direction (x, y, z).
    perm : tuple of int
        Axes (static).

    Returns
    -------
    jax.Array, shape (Q, 8, 8)
        Rows [e11 e22 2e12 K11 K22 K12+K21 2g13 2g23] of the material frame from those of the element frame.
    """
    _, _, _, xi1_q3, xi2_q3, yv_q3, _, _ = pts
    e_3 = e1[np.array(perm)]
    m_q3 = e_3[None, :] - (yv_q3 @ e_3)[:, None] * yv_q3
    m_q3 = m_q3 / jnp.linalg.norm(m_q3, axis=1, keepdims=True)
    c_q, s_q = jnp.einsum("qi,qi->q", m_q3, xi1_q3), jnp.einsum("qi,qi->q", m_q3, xi2_q3)
    cc_q, ss_q, cs_q = c_q * c_q, s_q * s_q, c_q * s_q
    P_q33 = jnp.stack([jnp.stack([cc_q, ss_q, cs_q], -1), jnp.stack([ss_q, cc_q, -cs_q], -1),
                       jnp.stack([-2 * cs_q, 2 * cs_q, cc_q - ss_q], -1)], 1)    # tensor rows, engineering shear
    S_q22 = jnp.stack([jnp.stack([c_q, s_q], -1), jnp.stack([-s_q, c_q], -1)], 1)
    T_qss = jnp.zeros((c_q.shape[0], 8, 8), c_q.dtype)
    return T_qss.at[:, 0:3, 0:3].set(P_q33).at[:, 3:6, 3:6].set(P_q33).at[:, 6:8, 6:8].set(S_q22)


def _turn(T_qss, A_qsk):
    """Rows A turned by T.

    Parameters
    ----------
    T_qss : jax.Array, shape (Q, 8, 8), or None
        Turn, None for none.
    A_qsk : jax.Array, shape (Q, 8, K)
        Rows.

    Returns
    -------
    jax.Array, shape (Q, 8, K)
        T A, A when T is None.
    """
    return A_qsk if T_qss is None else jnp.einsum("qij,qjk->qik", T_qss, A_qsk)
