"""sg_assembly.py -- element residuals of SGs meshed with solid elements and with shell elements, and their assembly.

x_end:           element node coordinates (E, N, d), shell (E, N, 3), line elements as strips of sg_mesh.line_strip
phi_qn:          basis values at the quadrature points (Q, N)
dphi_dxi_qnp:    parametric basis gradients (Q, N, p)
W_q:             quadrature weights (Q,)
C_ess:           element stiffness, solid Voigt xx yy zz yz xz xy (E, 6, 6), shell wall law [ABD, G] (E, 8, 8)
periodic_cells:  element connectivity on the periodic nodes (E, N)
u_g_flat:        zero seed of the dofs of the solve (n_unique,)
n_unique:        dofs of the solve (int)
n_model:         1 beam, 2 plate, 3 solid (int)
U:               columns multiplied by the operators (n_unique, m)
eps:             strain columns, "macro" or per element (E, s) or (E, s, m), s = 6 solid, 8 shell
trial, test:     operator of u and of the test function, "h" | "1" | "2", shell "h" | "1" (str)

solid:
n_sg:            SG dimension (int)
temp_ess:        free thermal strain of each element (E, 6)
ke:              how the element stiffness is formed, "einsum" | "jacfwd" (str)
batches:         element batches of sg_mesh.build_batches, periodic_cells one (E, N) per batch (list)
hi:              higher quadrature of the refined plate (bool)
S:               fluctuation system of solid_system (dict)
V0:              classical fluctuation columns (n_unique, H)
k_ess:           conductivity of each element (E, 3, 3)

shell:
e3:              wall normal of each element (E, 3)
e1:              fiber direction of each surface element from the yaml orientation (E, 3), None for line elements
D_by:            wall ABD per section (S, 6, 6)
G_by:            wall transverse-shear law per section (S, 2, 2)
sec:             section of each element, None = section 0 (E,)
h:               strip depth of line elements, 1 for surface elements (float)
perm:            axes (beam axis, cross-section axis 1, cross-section axis 2), (0, 1, 2) for surface SGs (3,)
shear:           element rule, "mitc9" (8- and 9-node quad) | "mitc4p" (4-node quad, MITC4+) | "mitc3p" (3-node
                 triangle, MITC3+) | "none" (6-node triangle, untied) | "mitc_line" (line elements of 3 to 5 nodes)
                 (str)
"""
import os
from functools import lru_cache, partial

import numpy as np

import jax
import jax.numpy as jnp

from fe_jax.setup import (transform_global_unraveled_to_element_node,
                          transform_element_node_to_global_unraveled_sum)

from opensg.sg_errors import InputError
from opensg.sg_gamma import (SHELL_NDOF, _condense, _grad_rows, _macro_Ge, _operator_rows, _shell_B, _shell_bubble,
                             _shell_macro_Ge, _shell_material_turn, _shell_points, _turn)
# imported here by sg_constraints, sg_dehom, sg_nonlinear and the unit tests
from opensg.sg_gamma import (_M3P_TIE, _M4P_TIE, _REF_NODES, _TYING_9, _mitc3p_bubble,  # noqa: F401
                             _shell_macro_rows, _shell_op_rows, _shell_tied_shear)
from opensg.sg_mesh import fe_tables
from opensg.sg_utilities import slab_budget

_OPS = ("h", "1", "2")


# ---- helpers of both paths

def _slab_map(fn, args, E, chunk):
    """Apply fn over the element axis in slabs of chunk elements.

    Parameters
    ----------
    fn : callable
        Function of a tuple of arrays with a leading element axis.
    args : tuple of jax.Array or None
        Arrays of leading size E, None entries passed through.
    E : int
        Number of elements.
    chunk : int
        Elements per slab.

    Returns
    -------
    pytree of jax.Array
        fn(args), leading size E.
    """
    if E <= chunk:
        return fn(args)
    n_ch = -(-E // chunk)
    pad_n = n_ch * chunk - E

    def slab(a):
        if a is None:
            return None
        if pad_n:                                           # pad with the last element
            a = jnp.concatenate([a, jnp.repeat(a[-1:], pad_n, axis=0)], axis=0)
        return a.reshape((n_ch, chunk) + a.shape[1:])
    out = jax.lax.map(fn, tuple(slab(a) for a in args))
    return jax.tree_util.tree_map(lambda o: o.reshape((n_ch * chunk,) + o.shape[2:])[:E], out)


def _gather(U_gm, periodic_cells, ndof):
    """Element node values of global columns.

    Parameters
    ----------
    U_gm : jax.Array, shape (n, m), or None
        Global columns.
    periodic_cells : jax.Array of int, shape (E, N)
        Connectivity on the periodic nodes.
    ndof : int
        Dofs per node.

    Returns
    -------
    jax.Array, shape (E, m, N, ndof), or None
        Element values, None when U_gm is None.
    """
    if U_gm is None:
        return None
    u_meni = jax.vmap(lambda col: transform_global_unraveled_to_element_node(
        periodic_cells, col, U=ndof), in_axes=1)(U_gm)
    return jnp.transpose(u_meni, (1, 0, 2, 3))


def _scatter(R_emni, periodic_cells, n_unique):
    """Assemble element residuals into global columns.

    Parameters
    ----------
    R_emni : jax.Array, shape (E, m, N, ndof)
        Element residuals.
    periodic_cells : jax.Array of int, shape (E, N)
        Connectivity on the periodic nodes.
    n_unique : int
        Dofs of the solve.

    Returns
    -------
    jax.Array, shape (n_unique, m)
        Assembled columns.
    """
    ndof = R_emni.shape[-1]
    R_mg = jax.vmap(lambda v: transform_element_node_to_global_unraveled_sum(
        periodic_cells=periodic_cells, v_en=v, num_nodes=n_unique // ndof))(jnp.transpose(R_emni, (1, 0, 2, 3)))
    return R_mg.reshape(R_emni.shape[1], -1).T


def _column_inputs(U, eps, trial, test, ops, H, dtype):
    """Check and shape the inputs of kernel_columns and shell_kernel_columns.

    Parameters
    ----------
    U : array_like, shape (n,) or (n, m), or None
        Columns multiplied by the operators.
    eps : str or array_like, shape (E, s) or (E, s, m), or None
        "macro" or strain columns per element.
    trial, test : str
        Operators, members of ops.
    ops : tuple of str
        Allowed operators.
    H : int
        Macro strain columns of the model.
    dtype : numpy.dtype
        Floating type of the arrays.

    Returns
    -------
    U_gm : jax.Array, shape (n, m), or None
    eps_esm : jax.Array, shape (E, s, m), or None
    mode : str
        "macro" | "elem" | "none".
    i_trial, i_test : jax.Array of int32, shape ()
        Operator indices.

    Raises
    ------
    InputError
        Unknown operator, neither U nor eps, or columns that do not match.
    """
    if trial not in ops or test not in ops:
        raise InputError("trial/test must be in %s" % (ops,))
    if U is None and eps is None:
        raise InputError("kernel columns need U or eps")
    eps_esm, mode = None, "none"
    if isinstance(eps, str):
        if eps != "macro":
            raise InputError("eps must be 'macro' or an array, got %r" % eps)
        mode = "macro"
    elif eps is not None:
        eps_esm = jnp.asarray(eps, dtype)
        if eps_esm.ndim == 2:
            eps_esm = eps_esm[:, :, None]
        mode = "elem"
    U_gm = None
    if U is not None:
        U_gm = jnp.asarray(U, dtype)
        if U_gm.ndim == 1:
            U_gm = U_gm[:, None]
        if mode == "elem" and eps_esm.shape[2] != U_gm.shape[1]:
            raise InputError("U and eps need the same number of columns")
        if mode == "macro" and U_gm.shape[1] != H:
            raise InputError("U with eps='macro' needs H columns")
    return U_gm, eps_esm, mode, _op_index(ops.index(trial)), _op_index(ops.index(test))


@lru_cache(maxsize=None)
def _op_index(i):
    """Operator index as a device scalar, made once.

    Parameters
    ----------
    i : int
        Operator index.

    Returns
    -------
    jax.Array of int32, shape ()
        The index.
    """
    return jnp.int32(i)


def _n_columns(U_gm, eps_esm, mode, H):
    """Number of columns of a kernel call.

    Parameters
    ----------
    U_gm : jax.Array, shape (n, m), or None
    eps_esm : jax.Array, shape (E, s, m), or None
    mode : str
        "macro" | "elem" | "none".
    H : int
        Macro strain columns of the model.

    Returns
    -------
    int
        m.
    """
    if U_gm is not None:
        return int(U_gm.shape[1])
    return H if mode == "macro" else int(eps_esm.shape[2])


# ---- msg: solid


def _element_Ke_einsum(x_nd, dphi_dxi_qnp, W_q, C_ss):
    """Element stiffness sum_q B^T C B detJ W, dofs node-major.

    Parameters
    ----------
    x_nd : jax.Array, shape (N, d)
        Element node coordinates.
    dphi_dxi_qnp : jax.Array, shape (Q, N, p)
        Parametric basis gradients.
    W_q : jax.Array, shape (Q,)
        Quadrature weights.
    C_ss : jax.Array, shape (6, 6)
        Element stiffness.

    Returns
    -------
    jax.Array, shape (3N, 3N)
        Element stiffness matrix.
    """
    dx_qn, dy_qn, dz_qn, det_J_q, _ = _grad_rows(x_nd, dphi_dxi_qnp)
    Q, N = dx_qn.shape
    z_qn = jnp.zeros_like(dx_qn)
    B_qsk = jnp.stack([jnp.stack([dx_qn, z_qn, z_qn], -1), jnp.stack([z_qn, dy_qn, z_qn], -1),
                       jnp.stack([z_qn, z_qn, dz_qn], -1), jnp.stack([z_qn, dz_qn, dy_qn], -1),
                       jnp.stack([dz_qn, z_qn, dx_qn], -1), jnp.stack([dy_qn, dx_qn, z_qn], -1)],
                      axis=1).reshape(Q, 6, N * 3)
    CB_qsk = jnp.einsum("ij,qjn->qin", C_ss, B_qsk * (det_J_q * W_q)[:, None, None])
    return jnp.einsum("qim,qin->mn", B_qsk, CB_qsk)


@jax.jit
def _element_residual_single_case(
    u_nd: jnp.ndarray, x_nd: jnp.ndarray, dphi_dxi_qnp: jnp.ndarray,
    phi_qn: jnp.ndarray, W_q: jnp.ndarray, C_ss: jnp.ndarray,
    epsilon_bar: jnp.ndarray = jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    , trial=None, test=None
):
    """Element residual int B_test^T C (B_trial u + epsilon_bar) dV for one strain column.

    Parameters
    ----------
    u_nd : jax.Array, shape (N, 3)
        Element nodal fluctuation.
    x_nd : jax.Array, shape (N, d)
        Element node coordinates, d = SG dimension.
    dphi_dxi_qnp : jax.Array, shape (Q, N, p)
        Parametric basis gradients.
    phi_qn : jax.Array, shape (Q, N)
        Basis values.
    W_q : jax.Array, shape (Q,)
        Quadrature weights.
    C_ss : jax.Array, shape (6, 6)
        Element stiffness, Voigt xx yy zz yz xz xy.
    epsilon_bar : jax.Array, shape (6,) or (Q, 6)
        Strain added at the quadrature points.
    trial, test : int, traced int or None
        Operator index of u and of the test function (_operator_rows).

    Returns
    -------
    jax.Array, shape (N, 3)
        Nodal residual.
    """
    J_qdp = jnp.einsum("nd,qnp->qdp", x_nd, dphi_dxi_qnp)
    G_qpd = jnp.linalg.inv(J_qdp)
    det_J_q = jnp.linalg.det(J_qdp)
    dphi_dx_qnd = jnp.einsum("qpd,qnp->qnd", G_qpd, dphi_dxi_qnp)

    Q, N, _ = dphi_dx_qnd.shape
    zeros = jnp.zeros((Q, N), dtype=dphi_dx_qnd.dtype)
    if x_nd.shape[1] == 1:      # 1D SG
        dphi_dx_3D = jnp.stack([zeros, zeros, dphi_dx_qnd[..., 0]], axis=-1)
    elif x_nd.shape[1] == 2:    # 2D SG
        dphi_dx_3D = jnp.stack([zeros, dphi_dx_qnd[..., 0],
                                dphi_dx_qnd[..., 1]], axis=-1)
    else:
        dphi_dx_3D = dphi_dx_qnd
    dx, dy, dz = dphi_dx_3D[..., 0], dphi_dx_3D[..., 1], dphi_dx_3D[..., 2]
    dx_h, dy_h, dz_h = dx, dy, dz
    dx, dy, dz = _operator_rows(trial, dx_h, dy_h, dz_h, phi_qn)
    u_x, u_y, u_z = u_nd[:, 0], u_nd[:, 1], u_nd[:, 2]
    eps_xx, eps_yy, eps_zz = dx @ u_x, dy @ u_y, dz @ u_z
    eps_yz = (dy @ u_z) + (dz @ u_y)
    eps_xz = (dx @ u_z) + (dz @ u_x)
    eps_xy = (dx @ u_y) + (dy @ u_x)

    eps_qs = jnp.stack([eps_xx, eps_yy, eps_zz, eps_yz, eps_xz, eps_xy],
                       axis=-1) + epsilon_bar
    stress = jnp.einsum("ij, qj, q, q -> qi", C_ss, eps_qs, det_J_q, W_q)

    dx, dy, dz = _operator_rows(test, dx_h, dy_h, dz_h, phi_qn)
    R_x = jnp.sum(stress[:, 0, None] * dx + stress[:, 5, None] * dy
                  + stress[:, 4, None] * dz, axis=0)
    R_y = jnp.sum(stress[:, 5, None] * dx + stress[:, 1, None] * dy
                  + stress[:, 3, None] * dz, axis=0)
    R_z = jnp.sum(stress[:, 4, None] * dx + stress[:, 3, None] * dy
                  + stress[:, 2, None] * dz, axis=0)
    return jnp.stack([R_x, R_y, R_z], axis=-1)


@partial(jax.jit, static_argnames=['n_model', 'n_sg', 'ke'])
def calculate_RHS_and_Ke_batch_periodic(
    x_end: jnp.ndarray, dphi_dxi_qnp: jnp.ndarray, phi_qn: jnp.ndarray,
    W_q: jnp.ndarray, C_ess: jnp.ndarray, periodic_cells,
    u_g_flat: jnp.ndarray, n_model: int, n_sg: int
    , ke: str = "einsum"
):
    """Assembled macro columns and element stiffness matrices of the solid fluctuation system.

    Parameters
    ----------
    x_end : jax.Array, shape (E, N, d)
        Element node coordinates.
    dphi_dxi_qnp : jax.Array, shape (Q, N, p)
        Parametric basis gradients.
    phi_qn : jax.Array, shape (Q, N)
        Basis values.
    W_q : jax.Array, shape (Q,)
        Quadrature weights.
    C_ess : jax.Array, shape (E, 6, 6)
        Element stiffness.
    periodic_cells : jax.Array of int, shape (E, N)
        Connectivity on the periodic nodes.
    u_g_flat : jax.Array, shape (n_unique,)
        Zero seed of the dofs.
    n_model : int
        1 beam, 2 plate, 3 solid (static).
    n_sg : int
        SG dimension (static).
    ke : str
        "einsum" (B^T C B) | "jacfwd", how the element stiffness is formed (static).

    Returns
    -------
    rhs_matrix : jax.Array, shape (n_unique, H)
        Macro columns, H = 4 beam, 6 plate and solid, rows 0:3 zero.
    J_uu_batch : jax.Array, shape (E, 3N, 3N)
        Element stiffness matrices.

    Raises
    ------
    InputError
        Unknown ke.
    """
    if ke not in ("jacfwd", "einsum"):
        raise InputError("ke must be jacfwd or einsum, got %r" % (ke,))
    if n_model == 1:
        mask_ones_1d = jnp.zeros((6, 4)).at[0, 0].set(1.0)
        mask_y2 = jnp.zeros((6, 4)).at[0, 3].set(-1.0).at[4, 1].set(1.0)
        mask_y3_1d = jnp.zeros((6, 4)).at[0, 2].set(1.0).at[5, 1].set(-1.0)
    elif n_model == 2:
        mask_ones_2d = (jnp.zeros((6, 6)).at[0, 0].set(1.0)
                        .at[1, 1].set(1.0).at[5, 2].set(1.0))
        mask_y3_2d = (jnp.zeros((6, 6)).at[0, 3].set(1.0)
                      .at[1, 4].set(1.0).at[5, 5].set(1.0))

    u_end = transform_global_unraveled_to_element_node(periodic_cells,
                                                       u_g_flat, U=3)
    N = x_end.shape[1]
    U = 3

    def element_process_all_cases_and_Ke(u_nd, x_nd, C_ss):
        x_q = jnp.dot(phi_qn, x_nd)
        if n_model == 3:
            Ge = jnp.eye(6)
            run_cases = jax.vmap(_element_residual_single_case,
                                 in_axes=(None, None, None, None, None,
                                          None, 1))
        elif n_model == 2:
            y3_q = x_q[:, n_sg - 1]
            Ge = (mask_ones_2d[None, :, :]
                  + mask_y3_2d[None, :, :] * y3_q[:, None, None])
            run_cases = jax.vmap(_element_residual_single_case,
                                 in_axes=(None, None, None, None, None,
                                          None, 2))
        elif n_model == 1:
            y3_q = x_q[:, n_sg - 1]
            y2_q = (jnp.zeros_like(x_q[:, 0]) if n_sg == 1
                    else x_q[:, n_sg - 2])
            Ge = (mask_ones_1d[None, :, :]
                  + mask_y2[None, :, :] * y2_q[:, None, None]
                  + mask_y3_1d[None, :, :] * y3_q[:, None, None])
            run_cases = jax.vmap(_element_residual_single_case,
                                 in_axes=(None, None, None, None, None,
                                          None, 2))

        R_nodes_cases = run_cases(u_nd, x_nd, dphi_dxi_qnp, phi_qn, W_q,
                                  C_ss, Ge)

        def single_case_for_jac(u_flat):
            u_nd_t = u_flat.reshape(N, U)
            dummy_eps = jnp.zeros(6)
            R_single = _element_residual_single_case(
                u_nd_t, x_nd, dphi_dxi_qnp, phi_qn, W_q, C_ss, dummy_eps)
            return R_single.ravel()

        K_elem = jax.jacfwd(single_case_for_jac)(u_nd.ravel())
        if ke == "einsum":
            K_elem = _element_Ke_einsum(x_nd, dphi_dxi_qnp, W_q, C_ss)
        return R_nodes_cases, K_elem

    batch_processor = jax.vmap(element_process_all_cases_and_Ke,
                               in_axes=(0, 0, 0))
    # element axis in slabs under OPENSG_SLAB_BYTES (default 4e9), digits unchanged
    E_tot = int(x_end.shape[0])
    _budget = float(os.environ.get("OPENSG_SLAB_BYTES", 4e9))
    _chunk = max(1, int(_budget / (int(W_q.shape[0]) * (N * U) ** 2 * 8)))
    if ke == "einsum":
        _chunk = max(1, int(_budget / (int(W_q.shape[0]) * 6 * N * U * 8 * 4)))
    if E_tot <= _chunk:
        R_end_cases, J_uu_batch = batch_processor(u_end, x_end, C_ess)
    else:
        # pad the element axis to whole slabs with the last element, rows discarded below
        _n_ch = -(-E_tot // _chunk)
        _pad_n = _n_ch * _chunk - E_tot

        def _pad(a):
            if not _pad_n:
                return a
            return jnp.concatenate(
                [a, jnp.repeat(a[-1:], _pad_n, axis=0)], axis=0)

        _u, _x, _C = _pad(u_end), _pad(x_end), _pad(C_ess)
        R_sl, J_sl = jax.lax.map(
            lambda t: batch_processor(*t),
            (_u.reshape((_n_ch, _chunk) + _u.shape[1:]),
             _x.reshape((_n_ch, _chunk) + _x.shape[1:]),
             _C.reshape((_n_ch, _chunk) + _C.shape[1:])))
        R_end_cases = R_sl.reshape(
            (_n_ch * _chunk,) + R_sl.shape[2:])[:E_tot]
        J_uu_batch = J_sl.reshape(
            (_n_ch * _chunk,) + J_sl.shape[2:])[:E_tot]

    R_cases_first = jnp.transpose(R_end_cases, (1, 0, 2, 3))

    def assemble_one_case(R_one_case_EN3):
        return transform_element_node_to_global_unraveled_sum(
            periodic_cells=periodic_cells, v_en=R_one_case_EN3,
            num_nodes=u_g_flat.shape[0] // 3)

    R_global_cases = jax.vmap(assemble_one_case)(R_cases_first)
    num_cases = R_global_cases.shape[0]
    rhs_matrix = R_global_cases.reshape(num_cases, -1).T
    rhs_matrix = rhs_matrix.at[0:3, :].set(0.0)
    return rhs_matrix, J_uu_batch


def _solid_omega(x_end, dphi_dxi_qnp, W_q, n_sg):
    """SG measure of the 3-D solid model: node bounding-box volume (n_sg 3), else the integrated measure.

    Parameters
    ----------
    x_end : jax.Array, shape (E, N, d)
        Element node coordinates.
    dphi_dxi_qnp : jax.Array, shape (Q, N, p)
        Parametric basis gradients.
    W_q : jax.Array, shape (Q,)
        Quadrature weights.
    n_sg : int
        SG dimension (static).

    Returns
    -------
    jax.Array, shape ()
        omega.
    """
    if n_sg == 3:
        return (jnp.ptp(x_end[..., 0]) * jnp.ptp(x_end[..., 1])
                * jnp.ptp(x_end[..., 2]))

    def _get_vol(x_nd):
        J_qdp = jnp.einsum("nd,qnp->qdp", x_nd, dphi_dxi_qnp)
        if n_sg > 1:
            det_q = jnp.linalg.det(J_qdp)
        else:
            det_q = J_qdp[..., 0, 0]
        return jnp.sum(jnp.abs(det_q) * W_q)
    return jnp.sum(jax.vmap(_get_vol)(x_end))


@partial(jax.jit, static_argnames=['n_model', 'n_sg'])
def compute_homogenized_constants(
    x_end: jnp.ndarray, dphi_dxi_qnp: jnp.ndarray, phi_qn: jnp.ndarray,
    W_q: jnp.ndarray, C_ess: jnp.ndarray, n_model: int, n_sg: int
):
    """Direct part of the homogenized matrix, D_bar = int Ge^T C Ge dV, and the SG measure.

    Parameters
    ----------
    x_end : jax.Array, shape (E, N, d)
        Element node coordinates.
    dphi_dxi_qnp : jax.Array, shape (Q, N, p)
        Parametric basis gradients.
    phi_qn : jax.Array, shape (Q, N)
        Basis values.
    W_q : jax.Array, shape (Q,)
        Quadrature weights.
    C_ess : jax.Array, shape (E, 6, 6)
        Element stiffness.
    n_model : int
        1 beam, 2 plate, 3 solid (static).
    n_sg : int
        SG dimension (static).

    Returns
    -------
    D_bar : jax.Array, shape (H, H)
        Direct integral, H = 4 beam, 6 plate and solid.
    omega : jax.Array, shape (), or float
        SG measure.
    """
    if n_model == 3:
        omega = _solid_omega(x_end, dphi_dxi_qnp, W_q, n_sg)
    elif n_model == 2:
        if n_sg == 3:
            omega = jnp.ptp(x_end[..., 0]) * jnp.ptp(x_end[..., 1])
        elif n_sg == 2:
            omega = jnp.ptp(x_end[..., 0])
        else:
            omega = 1.0
    elif n_model == 1:
        omega = jnp.ptp(x_end[..., 0]) if n_sg == 3 else 1.0
    else:
        omega = 1.0

    if n_model == 1:
        mask_ones_1d = jnp.zeros((6, 4)).at[0, 0].set(1.0)
        mask_y2 = jnp.zeros((6, 4)).at[0, 3].set(-1.0).at[4, 1].set(1.0)
        mask_y3_1d = jnp.zeros((6, 4)).at[0, 2].set(1.0).at[5, 1].set(-1.0)
    elif n_model == 2:
        mask_ones_2d = (jnp.zeros((6, 6)).at[0, 0].set(1.0)
                        .at[1, 1].set(1.0).at[5, 2].set(1.0))
        mask_y3_2d = (jnp.zeros((6, 6)).at[0, 3].set(1.0)
                      .at[1, 4].set(1.0).at[5, 5].set(1.0))

    def compute_D_elem(x_nd, C_ss):
        J_qdp = jnp.einsum("nd,qnp->qdp", x_nd, dphi_dxi_qnp)
        if n_sg > 1:
            detJ_q = jnp.abs(jnp.linalg.det(J_qdp))
        else:
            detJ_q = jnp.abs(J_qdp[..., 0, 0])
        dV_q = detJ_q * W_q
        x_q = jnp.dot(phi_qn, x_nd)
        if n_model == 3:
            Ge = jnp.eye(6)
            D_elem = jnp.einsum('ji,jk,kl,q->il', Ge, C_ss, Ge, dV_q)
        elif n_model == 2:
            y3_q = x_q[:, n_sg - 1]
            Ge = (mask_ones_2d[None, :, :]
                  + mask_y3_2d[None, :, :] * y3_q[:, None, None])
            D_elem = jnp.einsum('qji,jk,qkl,q->il', Ge, C_ss, Ge, dV_q)
        elif n_model == 1:
            y3_q = x_q[:, n_sg - 1]
            y2_q = (jnp.zeros_like(x_q[:, 0]) if n_sg == 1
                    else x_q[:, n_sg - 2])
            Ge = (mask_ones_1d[None, :, :]
                  + mask_y2[None, :, :] * y2_q[:, None, None]
                  + mask_y3_1d[None, :, :] * y3_q[:, None, None])
            D_elem = jnp.einsum('qji,jk,qkl,q->il', Ge, C_ss, Ge, dV_q)
        return D_elem

    D_elem_batch = jax.vmap(compute_D_elem)(x_end, C_ess)
    D_bar = jnp.sum(D_elem_batch, axis=0)
    return D_bar, omega


@partial(jax.jit, static_argnames=("n_unique", "n_model", "n_sg", "mode"))
def _kernel_columns(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, periodic_cells, U_gm, eps_esm, trial, test,
                    n_unique, n_model, n_sg, mode):
    """Compiled body of kernel_columns.

    Parameters
    ----------
    x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, periodic_cells, n_unique, n_model, n_sg
        As in kernel_columns.
    U_gm : jax.Array, shape (n, m), or None
        Columns multiplied by the operators.
    eps_esm : jax.Array, shape (E, 6, m), or None
        Strain columns per element.
    trial, test : jax.Array of int32, shape ()
        Operator indices.
    mode : str
        "macro" | "elem" | "none" (static).

    Returns
    -------
    jax.Array, shape (n_unique, m)
        Assembled columns.
    """
    E, N = int(x_end.shape[0]), int(x_end.shape[1])
    m = _n_columns(U_gm, eps_esm, mode, 4 if n_model == 1 else 6)
    eps_ems = None if eps_esm is None else jnp.transpose(eps_esm, (0, 2, 1))

    def element(t):
        u_mn3, x_nd, C_ss, eps_m = t
        if mode == "macro":
            eps_m = jnp.moveaxis(_macro_Ge(x_nd, phi_qn, n_model, n_sg), 2, 0)
        u_ax, e_ax = 0, 0
        if u_mn3 is None:
            u_mn3, u_ax = jnp.zeros((N, 3), x_nd.dtype), None
        if eps_m is None:
            eps_m, e_ax = jnp.zeros(6, x_nd.dtype), None
        return jax.vmap(_element_residual_single_case,
                        in_axes=(u_ax, None, None, None, None, None, e_ax, None, None), axis_size=m)(
            u_mn3, x_nd, dphi_dxi_qnp, phi_qn, W_q, C_ss, eps_m, trial, test)

    chunk = max(1, int(slab_budget() / (int(W_q.shape[0]) * N * 3 * 8 * (m + 4))))
    R_emni = _slab_map(jax.vmap(element), (_gather(U_gm, periodic_cells, 3), x_end, C_ess, eps_ems), E, chunk)
    return _scatter(R_emni, periodic_cells, n_unique)


def kernel_columns(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, periodic_cells,
                   n_unique, n_model, n_sg, *, U=None, eps=None, trial="h",
                   test="h"):
    """Assembled columns sum_e int B_test^T C (B_trial u_e + eps) dV of a solid element batch, no pinned rows.

    Parameters
    ----------
    x_end : array_like, shape (E, N, d)
        Element node coordinates.
    dphi_dxi_qnp : array_like, shape (Q, N, p)
        Parametric basis gradients.
    phi_qn : array_like, shape (Q, N)
        Basis values.
    W_q : array_like, shape (Q,)
        Quadrature weights.
    C_ess : array_like, shape (E, 6, 6)
        Element stiffness.
    periodic_cells : array_like of int, shape (E, N)
        Connectivity on the periodic nodes.
    n_unique : int
        Dofs of the solve.
    n_model : int
        1 beam, 2 plate, 3 solid.
    n_sg : int
        SG dimension.
    U : array_like, shape (n_unique,) or (n_unique, m), optional
        Columns multiplied by the operators.
    eps : str or array_like, shape (E, 6) or (E, 6, m), optional
        "macro" or strain columns per element.
    trial, test : str
        Operators "h" | "1" | "2".

    Returns
    -------
    jax.Array, shape (n_unique, m)
        Assembled columns.

    Raises
    ------
    InputError
        Inputs refused by _column_inputs.
    """
    x_end = jnp.asarray(x_end)
    U_gm, eps_esm, mode, i_trial, i_test = _column_inputs(U, eps, trial, test, _OPS, 4 if n_model == 1 else 6,
                                                          x_end.dtype)
    return _kernel_columns(x_end, jnp.asarray(dphi_dxi_qnp), jnp.asarray(phi_qn), jnp.asarray(W_q),
                           jnp.asarray(C_ess), jnp.asarray(periodic_cells), U_gm, eps_esm, i_trial, i_test,
                           n_unique=int(n_unique), n_model=int(n_model), n_sg=int(n_sg), mode=mode)


@partial(jax.jit, static_argnames=("n_model", "n_sg"))
def element_tables(x_end, dphi_dxi_qnp, phi_qn, W_q, n_model, n_sg):
    """Physical gradients, macro strain maps and volume weights of every element.

    Parameters
    ----------
    x_end : jax.Array, shape (E, N, d)
        Element node coordinates.
    dphi_dxi_qnp : jax.Array, shape (Q, N, p)
        Parametric basis gradients.
    phi_qn : jax.Array, shape (Q, N)
        Basis values.
    W_q : jax.Array, shape (Q,)
        Quadrature weights.
    n_model : int
        1 beam, 2 plate, 3 solid (static).
    n_sg : int
        SG dimension (static).

    Returns
    -------
    dict
        ``dphi_dx`` (E, Q, N, d), ``Ge`` (E, Q, 6, H), ``dV_q`` (E, Q).
    """
    def one(x_nd):
        _, _, _, det_J_q, dphi_dx_qnd = _grad_rows(x_nd, dphi_dxi_qnp)
        return (dphi_dx_qnd, _macro_Ge(x_nd, phi_qn, n_model, n_sg),
                jnp.abs(det_J_q) * W_q)
    dphi_dx_eqnd, Ge_eqsh, dV_eq = jax.vmap(one)(x_end)
    return {"dphi_dx": dphi_dx_eqnd, "Ge": Ge_eqsh, "dV_q": dV_eq}


def thermal_direct(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, temp_ess, n_model,
                   n_sg):
    """Direct thermal integrals Dea = sum int Ge^T C a dV and Daa = sum int a^T C a dV.

    Parameters
    ----------
    x_end, dphi_dxi_qnp, phi_qn, W_q : array_like
        Element node coordinates (E, N, d) and basis tables as in element_tables.
    C_ess : array_like, shape (E, 6, 6)
        Element stiffness.
    temp_ess : array_like, shape (E, 6)
        Free thermal strain of each element.
    n_model : int
        1 beam, 2 plate, 3 solid.
    n_sg : int
        SG dimension.

    Returns
    -------
    Dea : jax.Array, shape (H,)
    Daa : jax.Array, shape ()
    """
    tab = element_tables(jnp.asarray(x_end), jnp.asarray(dphi_dxi_qnp),
                         jnp.asarray(phi_qn), jnp.asarray(W_q), int(n_model),
                         int(n_sg))
    a_es = jnp.asarray(temp_ess)
    Ca_es = jnp.einsum("eij,ej->ei", jnp.asarray(C_ess), a_es)
    Dea = jnp.einsum("eqip,ei,eq->p", tab["Ge"], Ca_es, tab["dV_q"])
    Daa = jnp.einsum("ei,ei,e->", a_es, Ca_es, jnp.sum(tab["dV_q"], axis=1))
    return Dea, Daa


def solid_system(batches, periodic_cells, n_unique, C_ess, n_model, n_sg, hi):
    """Fluctuation system of a solid-element SG: element stiffness, D_bar and macro columns.

    Parameters
    ----------
    batches : list of dict
        Batches of sg_mesh.build_batches, completed in place with ``periodic_cells`` and ``C``.
    periodic_cells : list of array_like of int, each shape (E_b, N)
        Connectivity on the periodic nodes per batch (sg_constraints.periodic_remap).
    n_unique : int
        Dofs of the solve.
    C_ess : jax.Array, shape (E, 6, 6), or None
        Element stiffness, None for the conductivity alone.
    n_model : int
        1 beam, 2 plate, 3 solid.
    n_sg : int
        SG dimension.
    hi : bool
        Higher quadrature (refined plate).

    Returns
    -------
    dict
        ``batches`` (list), ``n`` (int), ``n_sg`` (int), ``J`` list of (J_euu (E_b, 3N, 3N), periodic_cells (E_b, N)),
        ``D_bar`` (H, H), ``Dhe`` (n, H) or None.
    """
    S = dict(batches=batches, n=n_unique, n_sg=n_sg, J=[], D_bar=0.0, Dhe=None)
    for b, periodic_cells_b in zip(batches, periodic_cells):
        if hi:
            b["phi_qn"], b["dphi_dxi_qnp"], b["W_q"] = fe_tables(n_sg, b["nn"], hi=True)
        b["periodic_cells"] = jnp.asarray(periodic_cells_b)
        b["C"] = jnp.zeros((len(b["idx"]), 6, 6)) if C_ess is None else C_ess[jnp.asarray(b["idx"])]
        D_bar_b, _ = compute_homogenized_constants(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"], b["C"],
                                                   n_model, n_sg)
        S["D_bar"] = S["D_bar"] + np.asarray(D_bar_b)
        if C_ess is not None:
            S["J"].append((calculate_RHS_and_Ke_batch_periodic(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"],
                                                               b["C"], b["periodic_cells"], jnp.zeros(n_unique),
                                                               n_model, n_sg)[1], periodic_cells_b))
    if C_ess is not None:
        S["Dhe"] = system_columns(S, n_model, eps="macro")
    return S


def system_columns(S, n_model, U=None, eps=None, trial="h", test="h"):
    """kernel_columns summed over the batches of a solid system.

    Parameters
    ----------
    S : dict
        System of solid_system.
    n_model : int
        1 beam, 2 plate, 3 solid.
    U : array_like, shape (n, m), optional
        Columns multiplied by the operators.
    eps : str or array_like, shape (E, 6) or (E, 6, m), optional
        "macro" or strain columns on all elements.
    trial, test : str
        Operators "h" | "1" | "2".

    Returns
    -------
    numpy.ndarray, shape (n, m)
        Assembled columns.
    """
    cols_gm = 0.0
    for b in S["batches"]:
        eps_b = eps if eps is None or isinstance(eps, str) else eps[b["idx"]]
        cols_gm = cols_gm + np.asarray(kernel_columns(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"], b["C"],
                                                      b["periodic_cells"], S["n"], n_model, S["n_sg"], U=U,
                                                      eps=eps_b, trial=trial, test=test))
    return cols_gm


def gamma_l_columns(S, n_model, V0):
    """Columns of the macro-derivative operators applied to V0 and to the macro strains.

    Parameters
    ----------
    S : dict
        System of solid_system, or {batches, n, perm} of a shell SG.
    n_model : int
        1 beam (direction 1) or 2 plate (directions 1 and 2).
    V0 : array_like, shape (n, H)
        Classical fluctuation columns.

    Returns
    -------
    dict of numpy.ndarray, each shape (n, H)
        Beam: ``Dhl1V0``, ``Dhl1TV0``, ``Dl1e``, ``Dl11V0``. Plate: the same with 2, and ``Dl12V0``, ``Dl22V0``.
    """
    cols = partial(system_columns, S, n_model) if "n_sg" in S else \
        partial(shell_system_columns, S["batches"], S["n"], n_model, S["perm"])
    dirs = ("1",) if n_model == 1 else ("1", "2")
    out = {}
    for i, a in enumerate(dirs):
        out["Dhl%sV0" % a] = cols(U=V0, trial=a)
        out["Dhl%sTV0" % a] = cols(U=V0, test=a)
        out["Dl%se" % a] = cols(eps="macro", test=a)
        for b in dirs[i:]:
            out["Dl%s%sV0" % (a, b)] = cols(U=V0, trial=b, test=a)
    return out


def thermal_columns(S, n_model, temp_ess):
    """Thermal columns of a solid system, scaled by the largest free thermal strain.

    Parameters
    ----------
    S : dict
        System of solid_system.
    n_model : int
        1 beam, 2 plate, 3 solid.
    temp_ess : array_like, shape (E, 6)
        Free thermal strain per unit temperature.

    Returns
    -------
    dict
        ``a_ref`` (float) max ``|temp_ess|``, ``Dha`` (n, 1) and ``Dea`` (H,) of temp_ess / a_ref, both None when
        a_ref is 0.
    """
    a_ref = float(jnp.max(jnp.abs(temp_ess)))
    if not a_ref:
        return dict(a_ref=0.0, Dha=None, Dea=None)
    a_es = jnp.asarray(temp_ess) / a_ref
    return dict(a_ref=a_ref, Dha=system_columns(S, n_model, eps=a_es),
                Dea=sum(np.asarray(thermal_direct(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"], b["C"],
                                                  a_es[b["idx"]], n_model, S["n_sg"])[0]) for b in S["batches"]))


@jax.jit
def _conduction_elements(x_end, dphi_dxi_qnp, W_q, k_ess):
    """Element conduction matrices and coupling blocks.

    Parameters
    ----------
    x_end : jax.Array, shape (E, N, d)
        Element node coordinates.
    dphi_dxi_qnp : jax.Array, shape (Q, N, d)
        Parametric basis gradients.
    W_q : jax.Array, shape (Q,)
        Quadrature weights.
    k_ess : jax.Array, shape (E, 3, 3)
        Conductivity of each element.

    Returns
    -------
    Ke_enn : jax.Array, shape (E, N, N)
        int g^T k g dV.
    Dhg_en3 : jax.Array, shape (E, N, 3)
        int g^T k dV.
    Dgg : jax.Array, shape (3, 3)
        sum int k dV.
    """
    d = x_end.shape[2]

    def one(x_nd, k_33):
        J_qdp = jnp.einsum("nd,qnp->qdp", x_nd, dphi_dxi_qnp)
        dV_q = jnp.abs(jnp.linalg.det(J_qdp)) * W_q
        g_qnd = jnp.einsum("qpd,qnp->qnd", jnp.linalg.inv(J_qdp), dphi_dxi_qnp)
        g_qn3 = jnp.concatenate([jnp.zeros(g_qnd.shape[:2] + (3 - d,)), g_qnd], axis=2)  # SG axes last of y1 y2 y3
        gk_qn3 = jnp.einsum("qni,ij->qnj", g_qn3, k_33)
        return (jnp.einsum("qnj,qmj,q->nm", gk_qn3, g_qn3, dV_q), jnp.einsum("qnj,q->nj", gk_qn3, dV_q),
                k_33 * jnp.sum(dV_q))
    Ke_enn, Dhg_en3, Dgg_e33 = jax.vmap(one)(x_end, k_ess)
    return Ke_enn, Dhg_en3, jnp.sum(Dgg_e33, axis=0)


def conduction_system(S, k_ess):
    """Temperature fluctuation system of a solid SG, one value per node.

    Parameters
    ----------
    S : dict
        System of solid_system (its batches on the periodic nodes).
    k_ess : array_like, shape (E, 3, 3)
        Conductivity of each element.

    Returns
    -------
    J : list of tuple
        (Ke (E_b, N, N), periodic_cells (E_b, N)) per batch.
    Dhg : numpy.ndarray, shape (n / 3, 3)
    Dgg : numpy.ndarray, shape (3, 3)
    """
    J, Dhg, Dgg = [], np.zeros((S["n"] // 3, 3)), 0.0
    for b in S["batches"]:
        Ke_enn, Dhg_en3, Dgg_33 = _conduction_elements(b["x_end"], b["dphi_dxi_qnp"], b["W_q"],
                                                       jnp.asarray(k_ess)[b["idx"]])
        periodic_cells_b = np.asarray(b["periodic_cells"], np.int64)
        J.append((Ke_enn, periodic_cells_b))
        np.add.at(Dhg, periodic_cells_b.ravel(), np.asarray(Dhg_en3).reshape(-1, 3))
        Dgg = Dgg + np.asarray(Dgg_33)
    return J, Dhg, Dgg


# ---- msg: shell

_SHELL_OPS = ("h", "1")


def _shell_residual(Bt_qsk, Bs_qsk, C_ss, dA_q, u_mk, eps_m, m):
    """Element residuals R = sum_q Bs^T C (Bt u + e) dA of m columns.

    Parameters
    ----------
    Bt_qsk, Bs_qsk : jax.Array, shape (Q, 8, K)
        Trial and test rows.
    C_ss : jax.Array, shape (8, 8)
        Wall law.
    dA_q : jax.Array, shape (Q,)
        Area weights.
    u_mk : jax.Array, shape (m, K) or (K,), or None
        Element values, (K,) one for every column.
    eps_m : jax.Array, shape (m, 8) or (m, Q, 8), or None
        Strain columns.
    m : int
        Number of columns.

    Returns
    -------
    jax.Array, shape (m, K)
        One residual per column.
    """
    def one(u_k, e_s):
        eps_qs = jnp.einsum("qin,n->qi", Bt_qsk, u_k) + e_s
        stress_qs = jnp.einsum("ij,qj,q->qi", C_ss, eps_qs, dA_q)
        return jnp.einsum("qin,qi->n", Bs_qsk, stress_qs)
    u_ax = None if u_mk is None or u_mk.ndim == 1 else 0
    e_ax = None if eps_m is None else 0
    u_mk = jnp.zeros(Bt_qsk.shape[2], Bt_qsk.dtype) if u_mk is None else u_mk
    eps_m = jnp.zeros(8, Bt_qsk.dtype) if eps_m is None else eps_m
    return jax.vmap(one, in_axes=(u_ax, e_ax), axis_size=m)(u_mk, eps_m)


def shell_C_ess(D_by, G_by, sec, n_elem, h=1.0):
    """Wall law of each shell element per unit length, block diagonal [D 0, 0 G] / h.

    Parameters
    ----------
    D_by : array_like, shape (S, 6, 6)
        Wall ABD per section.
    G_by : array_like, shape (S, 2, 2)
        Wall transverse-shear law per section.
    sec : array_like of int, shape (E,), or None
        Section of each element, None = section 0.
    n_elem : int
        Number of elements.
    h : float
        Strip depth of line elements, 1 for surface elements.

    Returns
    -------
    jax.Array, shape (E, 8, 8)
        C_ess.
    """
    D_by = np.asarray(D_by, float).reshape(-1, 6, 6)
    C_by = np.zeros((len(D_by), 8, 8))
    C_by[:, :6, :6] = D_by
    C_by[:, 6:, 6:] = np.asarray(G_by, float).reshape(-1, 2, 2)
    sec_e = np.zeros(n_elem, np.int64) if sec is None else np.asarray(sec, np.int64)
    return jnp.asarray(C_by[sec_e] / h)


@partial(jax.jit, static_argnames=("n_model", "perm", "shear"))
def calculate_RHS_and_Ke_batch_periodic_shell(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, e3, periodic_cells,
                                              u_g_flat, n_model, perm=(0, 1, 2), shear="mitc_line", e1=None):
    """Assembled macro columns and element stiffness matrices of the shell fluctuation system.

    Parameters
    ----------
    x_end : jax.Array, shape (E, N, 3)
        Element node coordinates.
    dphi_dxi_qnp, phi_qn, W_q : jax.Array
        Basis tables (Q, N, 2), (Q, N), (Q,).
    C_ess : jax.Array, shape (E, 8, 8)
        Wall law of each element.
    e3 : jax.Array, shape (E, 3)
        Wall normals.
    periodic_cells : jax.Array of int, shape (E, N)
        Connectivity on the periodic nodes.
    u_g_flat : jax.Array, shape (n_unique,)
        Zero seed of the dofs.
    n_model : int
        1 | 3 (static).
    perm : tuple of int
        Axes (static).
    shear : str
        Element rule (static).
    e1 : jax.Array, shape (E, 3), or None
        Fiber direction of surface elements.

    Returns
    -------
    rhs : jax.Array, shape (n_unique, H)
        Macro columns, no pinned rows.
    J_euu : jax.Array, shape (E, 6N, 6N)
        Element stiffness matrices (MITC3+: bubble condensed).
    """
    u_end = transform_global_unraveled_to_element_node(periodic_cells, u_g_flat, U=SHELL_NDOF)
    N = x_end.shape[1]

    def element(t):
        u_nd, x_nd, C_ss, e3_e, e1_e = t
        pts = _shell_points(x_nd, e3_e, phi_qn, dphi_dxi_qnp, perm)
        T_qss = None if e1_e is None else _shell_material_turn(pts, e1_e, perm)
        B_qsk, dA_q = _turn(T_qss, _shell_B(None, pts, x_nd, e3_e, phi_qn, perm, shear)), pts[2] * W_q
        Bq_qsb = _shell_bubble(shear, T_qss, pts, x_nd, e3_e, phi_qn, perm)
        Bc_qsk = _condense(B_qsk, Bq_qsb, C_ss, dA_q)
        Ge_hqs = jnp.moveaxis(_condense(_turn(T_qss, _shell_macro_Ge(pts, n_model)), Bq_qsb, C_ss, dA_q), 2, 0)
        R_hk = _shell_residual(Bc_qsk, B_qsk, C_ss, dA_q, u_nd.reshape(-1), Ge_hqs, Ge_hqs.shape[0])
        CB_qsk = jnp.einsum("ij,qjn->qin", C_ss, Bc_qsk * dA_q[:, None, None])
        return R_hk.reshape(-1, N, SHELL_NDOF), jnp.einsum("qim,qin->mn", B_qsk, CB_qsk)

    chunk = max(1, int(slab_budget() / (int(W_q.shape[0]) * 8 * N * SHELL_NDOF * 8 * 4)))
    R_emni, J_euu = _slab_map(jax.vmap(element), (u_end, x_end, C_ess, e3, e1), x_end.shape[0], chunk)
    return _scatter(R_emni, periodic_cells, u_g_flat.shape[0]), J_euu


@partial(jax.jit, static_argnames=("n_model", "perm", "shear"))
def compute_homogenized_constants_shell(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, e3, n_model, perm=(0, 1, 2),
                                        e1=None, shear="mitc_line"):
    """Direct part of the shell homogenized matrix, D_bar = sum int Ge^T C Ge dA, and the wall area.

    Parameters
    ----------
    x_end : jax.Array, shape (E, N, 3)
        Element node coordinates.
    dphi_dxi_qnp, phi_qn, W_q : jax.Array
        Basis tables (Q, N, 2), (Q, N), (Q,).
    C_ess : jax.Array, shape (E, 8, 8)
        Wall law of each element.
    e3 : jax.Array, shape (E, 3)
        Wall normals.
    n_model : int
        1 | 3 (static).
    perm : tuple of int
        Axes (static).
    e1 : jax.Array, shape (E, 3), or None
        Fiber direction of surface elements.
    shear : str
        Element rule (static).

    Returns
    -------
    D_bar : jax.Array, shape (H, H)
        Direct integral (MITC3+: bubble condensed).
    area : jax.Array, shape ()
        sum dA.
    """
    def one(x_nd, C_ss, e3_e, e1_e):
        pts = _shell_points(x_nd, e3_e, phi_qn, dphi_dxi_qnp, perm)
        T_qss = None if e1_e is None else _shell_material_turn(pts, e1_e, perm)
        Ge_qsh, dA_q = _turn(T_qss, _shell_macro_Ge(pts, n_model)), pts[2] * W_q
        Bq_qsb = _shell_bubble(shear, T_qss, pts, x_nd, e3_e, phi_qn, perm)
        return (jnp.einsum("qip,ij,qjr,q->pr", Ge_qsh, C_ss, _condense(Ge_qsh, Bq_qsb, C_ss, dA_q), dA_q),
                jnp.sum(dA_q))
    D_ehh, A_e = jax.vmap(one)(x_end, C_ess, e3, e1)
    return jnp.sum(D_ehh, axis=0), jnp.sum(A_e)


@partial(jax.jit, static_argnames=("n_unique", "n_model", "mode", "perm", "shear"))
def _shell_kernel_columns(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, e3, periodic_cells, U_gm, eps_esm, trial,
                          test, n_unique, n_model, mode, perm, shear, e1=None):
    """Compiled body of shell_kernel_columns.

    Parameters
    ----------
    x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, e3, periodic_cells, n_unique, n_model, perm, shear, e1
        As in shell_kernel_columns.
    U_gm : jax.Array, shape (n, m), or None
        Columns multiplied by the operators.
    eps_esm : jax.Array, shape (E, 8, m), or None
        Strain columns per element.
    trial, test : jax.Array of int32, shape ()
        Operator indices.
    mode : str
        "macro" | "elem" | "none" (static).

    Returns
    -------
    jax.Array, shape (n_unique, m)
        Assembled columns.
    """
    N = int(x_end.shape[1])
    m = _n_columns(U_gm, eps_esm, mode, 4 if n_model == 1 else 6)
    eps_ems = None if eps_esm is None else jnp.transpose(eps_esm, (0, 2, 1))

    def element(t):
        u_mn6, x_nd, C_ss, e3_e, eps_m, e1_e = t
        pts = _shell_points(x_nd, e3_e, phi_qn, dphi_dxi_qnp, perm)
        T_qss = None if e1_e is None else _shell_material_turn(pts, e1_e, perm)
        Bt_qsk = _turn(T_qss, _shell_B(trial, pts, x_nd, e3_e, phi_qn, perm, shear))
        Bs_qsk = jax.lax.cond(test == trial, lambda: Bt_qsk,
                              lambda: _turn(T_qss, _shell_B(test, pts, x_nd, e3_e, phi_qn, perm, shear)))
        dA_q = pts[2] * W_q
        Bq_qsb = _shell_bubble(shear, T_qss, pts, x_nd, e3_e, phi_qn, perm)
        if mode == "macro":
            eps_m = jnp.moveaxis(_condense(_turn(T_qss, _shell_macro_Ge(pts, n_model)), Bq_qsb, C_ss, dA_q), 2, 0)
        elif eps_m is not None and Bq_qsb is not None:      # (m, 8) element columns, condensed on every Gauss point
            eps_m = jnp.moveaxis(_condense(jnp.broadcast_to(eps_m.T[None], (dA_q.shape[0], 8, m)), Bq_qsb, C_ss,
                                           dA_q), 2, 0)
        u_mk = None if u_mn6 is None else u_mn6.reshape(m, -1)
        return _shell_residual(_condense(Bt_qsk, Bq_qsb, C_ss, dA_q), Bs_qsk, C_ss, dA_q, u_mk, eps_m,
                               m).reshape(m, N, SHELL_NDOF)

    chunk = max(1, int(slab_budget() / (int(W_q.shape[0]) * 8 * N * SHELL_NDOF * 8 * (m + 4))))
    R_emni = _slab_map(jax.vmap(element), (_gather(U_gm, periodic_cells, SHELL_NDOF), x_end, C_ess, e3, eps_ems, e1),
                       x_end.shape[0], chunk)
    return _scatter(R_emni, periodic_cells, n_unique)


def shell_kernel_columns(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, e3, periodic_cells, n_unique, n_model, *,
                         U=None, eps=None, trial="h", test="h", perm=(0, 1, 2), shear="mitc_line", e1=None):
    """Assembled columns sum_e int B_test^T C (B_trial u_e + eps) dA of a shell element batch.

    Parameters
    ----------
    x_end : array_like, shape (E, N, 3)
        Element node coordinates.
    dphi_dxi_qnp, phi_qn, W_q : array_like
        Basis tables (Q, N, 2), (Q, N), (Q,).
    C_ess : array_like, shape (E, 8, 8)
        Wall law of each element.
    e3 : array_like, shape (E, 3)
        Wall normals.
    periodic_cells : array_like of int, shape (E, N)
        Connectivity on the periodic nodes.
    n_unique : int
        Dofs of the solve.
    n_model : int
        1 | 3.
    U : array_like, shape (n_unique,) or (n_unique, m), optional
        Columns multiplied by the operators.
    eps : str or array_like, shape (E, 8) or (E, 8, m), optional
        "macro" or strain columns per element.
    trial, test : str
        Operators "h" | "1".
    perm : tuple of int
        Axes.
    shear : str
        Element rule.
    e1 : array_like, shape (E, 3), optional
        Yaml fiber direction of surface elements.

    Returns
    -------
    jax.Array, shape (n_unique, m)
        Assembled columns.

    Raises
    ------
    InputError
        Inputs refused by _column_inputs.
    """
    x_end = jnp.asarray(x_end)
    U_gm, eps_esm, mode, i_trial, i_test = _column_inputs(U, eps, trial, test, _SHELL_OPS,
                                                          4 if n_model == 1 else 6, x_end.dtype)
    return _shell_kernel_columns(x_end, jnp.asarray(dphi_dxi_qnp), jnp.asarray(phi_qn), jnp.asarray(W_q),
                                 jnp.asarray(C_ess, x_end.dtype), jnp.asarray(e3, x_end.dtype),
                                 jnp.asarray(periodic_cells), U_gm, eps_esm, i_trial, i_test,
                                 n_unique=int(n_unique), n_model=int(n_model), mode=mode,
                                 perm=tuple(int(a) for a in perm), shear=shear,
                                 e1=None if e1 is None else jnp.asarray(e1, x_end.dtype))


def shell_system(batches, n_unique, n_model, perm):
    """Fluctuation system of a shell SG summed over its batches.

    Parameters
    ----------
    batches : list of dict
        Shell batches with ``x_end``, basis tables, ``C``, ``e3``, ``periodic_cells``, ``shear`` and ``e1`` when given.
    n_unique : int
        Dofs of the solve.
    n_model : int
        1 | 3.
    perm : tuple of int
        Axes.

    Returns
    -------
    J : list of tuple
        (J_euu (E_b, 6N, 6N), periodic_cells (E_b, N)) per batch.
    Dhe : numpy.ndarray, shape (n, H)
    D_bar : numpy.ndarray, shape (H, H)
    """
    J, Dhe, D_bar = [], 0.0, 0.0
    for b in batches:
        rhs_gh, J_euu = calculate_RHS_and_Ke_batch_periodic_shell(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"],
                                                                  b["W_q"], b["C"], b["e3"], b["periodic_cells"],
                                                                  jnp.zeros(n_unique), n_model, perm, b["shear"],
                                                                  b.get("e1"))
        J.append((J_euu, np.asarray(b["periodic_cells"])))
        Dhe = Dhe + np.asarray(rhs_gh)
        D_bar = D_bar + np.asarray(compute_homogenized_constants_shell(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"],
                                                                       b["W_q"], b["C"], b["e3"], n_model, perm,
                                                                       b.get("e1"), b["shear"])[0])
    return J, Dhe, D_bar


def shell_system_columns(batches, n_unique, n_model, perm, U=None, eps=None, trial="h", test="h"):
    """shell_kernel_columns summed over the batches, K U with the defaults.

    Parameters
    ----------
    batches : list of dict
        Shell batches as in shell_system.
    n_unique : int
        Dofs of the solve.
    n_model : int
        1 | 3.
    perm : tuple of int
        Axes.
    U, eps, trial, test
        As in shell_kernel_columns.

    Returns
    -------
    numpy.ndarray, shape (n, m)
        Assembled columns.
    """
    return sum(np.asarray(shell_kernel_columns(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"], b["C"], b["e3"],
                                               b["periodic_cells"], n_unique, n_model, U=U, eps=eps, trial=trial,
                                               test=test, perm=perm, shear=b["shear"], e1=b.get("e1")))
               for b in batches)
