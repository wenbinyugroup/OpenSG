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

from opensg.sg_mesh import fe_tables, shell_basis, strip_basis
from opensg.sg_utilities import slab_budget

_OPS = ("h", "1", "2")


# ---- helpers of both paths

def _slab_map(fn, args, E, chunk):
    """fn over the element axis of the tuple args (None entries allowed), chunk elements per slab."""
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


def _gather(Ucols, periodic_cells, ndof):
    """In: Ucols (n, m) or None.  Out: (E, m, N, ndof) element values or None."""
    if Ucols is None:
        return None
    u_men = jax.vmap(lambda col: transform_global_unraveled_to_element_node(
        periodic_cells, col, U=ndof), in_axes=1)(Ucols)
    return jnp.transpose(u_men, (1, 0, 2, 3))


def _scatter(R_emn, periodic_cells, n_unique):
    """In: R_emn (E, m, N, ndof) element residuals.  Out: (n_unique, m) assembled columns."""
    ndof = R_emn.shape[-1]
    R_g = jax.vmap(lambda v: transform_element_node_to_global_unraveled_sum(
        periodic_cells=periodic_cells, v_en=v, num_nodes=n_unique // ndof))(jnp.transpose(R_emn, (1, 0, 2, 3)))
    return R_g.reshape(R_emn.shape[1], -1).T


def _column_inputs(U, eps, trial, test, ops, H, dtype):
    """Checks of kernel_columns and shell_kernel_columns.
    Out: Ucols (n, m) or None, eps_arr (E, s, m) or None, mode "macro" | "elem" | "none", trial and test index."""
    if trial not in ops or test not in ops:
        raise ValueError("trial/test must be in %s" % (ops,))
    if U is None and eps is None:
        raise ValueError("kernel columns need U or eps")
    eps_arr, mode = None, "none"
    if isinstance(eps, str):
        if eps != "macro":
            raise ValueError("eps must be 'macro' or an array, got %r" % eps)
        mode = "macro"
    elif eps is not None:
        eps_arr = jnp.asarray(eps, dtype)
        if eps_arr.ndim == 2:
            eps_arr = eps_arr[:, :, None]
        mode = "elem"
    Ucols = None
    if U is not None:
        Ucols = jnp.asarray(U, dtype)
        if Ucols.ndim == 1:
            Ucols = Ucols[:, None]
        if mode == "elem" and eps_arr.shape[2] != Ucols.shape[1]:
            raise ValueError("U and eps need the same number of columns")
        if mode == "macro" and Ucols.shape[1] != H:
            raise ValueError("U with eps='macro' needs H columns")
    return Ucols, eps_arr, mode, _op_index(ops.index(trial)), _op_index(ops.index(test))


@lru_cache(maxsize=None)
def _op_index(i):
    """Operator index as a device scalar, made once (no transfer per call)."""
    return jnp.int32(i)


def _n_columns(Ucols, eps_arr, mode, H):
    if Ucols is not None:
        return int(Ucols.shape[1])
    return H if mode == "macro" else int(eps_arr.shape[2])


# ---- msg: solid

def _operator_rows(op, dx, dy, dz, phi_qn):
    """op None or 0: (dx, dy, dz), 1: (phi, 0, 0), 2: (0, phi, 0). A traced op selects at run time
    through exact 0/1 weights."""
    if op is None:
        return dx, dy, dz
    phi = jnp.broadcast_to(phi_qn, dx.shape).astype(dx.dtype)
    w = jax.nn.one_hot(op, 3, dtype=dx.dtype)
    return w[0] * dx + w[1] * phi, w[0] * dy + w[2] * phi, w[0] * dz


def _grad_rows(x_nd, dphi_dxi_qnp):
    """Out: dx, dy, dz (Q, N) padded rows, det_J_q (Q,), dphi_dx_qnd (Q, N, d)."""
    J_qdp = jnp.einsum("nd,qnp->qdp", x_nd, dphi_dxi_qnp)
    G_qpd = jnp.linalg.inv(J_qdp)
    det_J_q = jnp.linalg.det(J_qdp)
    dphi_dx_qnd = jnp.einsum("qpd,qnp->qnd", G_qpd, dphi_dxi_qnp)
    Q, N, _ = dphi_dx_qnd.shape
    zeros = jnp.zeros((Q, N), dtype=dphi_dx_qnd.dtype)
    if x_nd.shape[1] == 1:
        dphi_dx_3D = jnp.stack([zeros, zeros, dphi_dx_qnd[..., 0]], axis=-1)
    elif x_nd.shape[1] == 2:
        dphi_dx_3D = jnp.stack([zeros, dphi_dx_qnd[..., 0],
                                dphi_dx_qnd[..., 1]], axis=-1)
    else:
        dphi_dx_3D = dphi_dx_qnd
    return (dphi_dx_3D[..., 0], dphi_dx_3D[..., 1], dphi_dx_3D[..., 2],
            det_J_q, dphi_dx_qnd)


def _element_Ke_einsum(x_nd, dphi_dxi_qnp, W_q, C_ss):
    """Out: (3N, 3N) = sum_q B^T C B detJ W, dofs node-major."""
    dx, dy, dz, det_J_q, _ = _grad_rows(x_nd, dphi_dxi_qnp)
    Q, N = dx.shape
    z = jnp.zeros_like(dx)
    B = jnp.stack([jnp.stack([dx, z, z], -1), jnp.stack([z, dy, z], -1),
                   jnp.stack([z, z, dz], -1), jnp.stack([z, dz, dy], -1),
                   jnp.stack([dz, z, dx], -1), jnp.stack([dy, dx, z], -1)],
                  axis=1).reshape(Q, 6, N * 3)
    CB = jnp.einsum("ij,qjn->qin", C_ss, B * (det_J_q * W_q)[:, None, None])
    return jnp.einsum("qim,qin->mn", B, CB)


def _macro_Ge(x_nd, phi_qn, n_model, n_sg):
    """Out: (Q, 6, H) macro strain map, the kernel's masks."""
    x_q = jnp.dot(phi_qn, x_nd)
    Q = x_q.shape[0]
    if n_model == 3:
        return jnp.repeat(jnp.eye(6)[None], Q, axis=0)
    if n_model == 2:
        mask_ones_2d = (jnp.zeros((6, 6)).at[0, 0].set(1.0)
                        .at[1, 1].set(1.0).at[5, 2].set(1.0))
        mask_y3_2d = (jnp.zeros((6, 6)).at[0, 3].set(1.0)
                      .at[1, 4].set(1.0).at[5, 5].set(1.0))
        y3_q = x_q[:, n_sg - 1]
        return (mask_ones_2d[None, :, :]
                + mask_y3_2d[None, :, :] * y3_q[:, None, None])
    mask_ones_1d = jnp.zeros((6, 4)).at[0, 0].set(1.0)
    mask_y2 = jnp.zeros((6, 4)).at[0, 3].set(-1.0).at[4, 1].set(1.0)
    mask_y3_1d = jnp.zeros((6, 4)).at[0, 2].set(1.0).at[5, 1].set(-1.0)
    y3_q = x_q[:, n_sg - 1]
    y2_q = jnp.zeros_like(x_q[:, 0]) if n_sg == 1 else x_q[:, n_sg - 2]
    return (mask_ones_1d[None, :, :]
            + mask_y2[None, :, :] * y2_q[:, None, None]
            + mask_y3_1d[None, :, :] * y3_q[:, None, None])


@jax.jit
def _element_residual_single_case(
    u_nd: jnp.ndarray, x_nd: jnp.ndarray, dphi_dxi_qnp: jnp.ndarray,
    phi_qn: jnp.ndarray, W_q: jnp.ndarray, C_ss: jnp.ndarray,
    epsilon_bar: jnp.ndarray = jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    , trial=None, test=None
):
    """Element internal-force residual for one macro strain case:
    R = int B^T C (eps(u) + epsilon_bar) dV over the element.

    In:
        u_nd: (N, 3) element nodal fluctuation displacement.
        x_nd: (N, d) element node coordinates, d = SG dimension 1/2/3.
        dphi_dxi_qnp: (Q, N, p) parametric basis gradients.
        phi_qn: (Q, N) basis values (the value operators "1" and "2").
        W_q: (Q,) quadrature weights.
        C_ss: (6, 6) element stiffness, Voigt xx yy zz yz xz xy.
        epsilon_bar: (6,) macro strain added at every quadrature point.
            Also (Q, 6), one strain per quadrature point.
        trial, test: None (gradient rows) or an int index of _OPS, operator
            of u and of the test function (see _operator_rows).
    Out:
        (N, 3) nodal residual.
    Gradients are zero-padded so a d-dim SG occupies the LAST d slots
    of (x, y, z).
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
    """Periodic-assembled case RHS and per-element tangent stiffness
    for the fluctuation solve (one residual per macro mode of Ge).

    In:
        x_end: (E, N, d) element-node coordinates.
        dphi_dxi_qnp: (Q, N, p) parametric basis gradients.
        phi_qn: (Q, N) basis values.
        W_q: (Q,) quadrature weights.
        C_ess: (E, 6, 6) per-element stiffness.
        periodic_cells: (E, N) master-node (periodic) connectivity.
        u_g_flat: (n_unique,) unraveled dof vector (zero seed).
        n_model: static int, 1 beam / 2 plate / 3 solid.
        n_sg: static int, SG spatial dimension.
        ke: static "einsum" (default, B^T C B) | "jacfwd", how Ke is formed.
    Out:
        rhs_matrix: (n_unique, H) case RHS, H = 4 beam / 6 plate,
            solid, rows 0:3 zeroed (pinned dofs).
        J_uu_batch: (E, N*3, N*3) element tangent stiffness.
    """
    if ke not in ("jacfwd", "einsum"):
        raise ValueError("ke must be jacfwd or einsum, got %r" % (ke,))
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
    # jacfwd's per-element AD intermediates scale ~ Q * (N*3)^2 doubles,
    # one whole-mesh vmap transiently materializes E times that -- 201 GB
    # for 458k tet10 (Q = 61, 30x30), invisible for tet4.  CHUNK the
    # element axis so the transient stays inside a budget, the kernel and
    # digits are identical, results concatenate.
    # OPENSG_SLAB_BYTES sets that budget (default 4 GB, the CPU value).
    # On a GPU the slab lives in DEVICE memory alongside everything else,
    # so a 16 GB card wants ~1e9, set it before importing/running.
    E_tot = int(x_end.shape[0])
    _budget = float(os.environ.get("OPENSG_SLAB_BYTES", 4e9))
    _chunk = max(1, int(_budget / (int(W_q.shape[0]) * (N * U) ** 2 * 8)))
    if ke == "einsum":
        _chunk = max(1, int(_budget / (int(W_q.shape[0]) * 6 * N * U * 8 * 4)))
    if E_tot <= _chunk:
        R_end_cases, J_uu_batch = batch_processor(u_end, x_end, C_ess)
    else:
        # jit-safe chunking: pad the element axis to whole slabs (the
        # pad REPEATS the last element -- valid geometry, rows discarded
        # below) and lax.map the same vmapped kernel slab by slab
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
    """The SG measure of a 3-D-solid (Cauchy continuum) macro model.

    A 3-D SG (n_sg = 3) is a periodic SG: the equivalent homogeneous
    continuum that replaces it occupies the whole SG, so the measure that
    turns the assembled energy into a stiffness is the SG VOLUME -- the
    node bounding box ptp(x) ptp(y) ptp(z) -- NOT the summed element
    (material) volume.  The two coincide only for a fully dense SG. For a
    lattice/TPMS SG the material volume is smaller by the relative
    density, and dividing by it would report the SOLID-PHASE stiffness
    instead of the SG's effective stiffness.

    A lower-dimensional SG homogenized to a 3-D solid (a 2-D fibre-array
    SG, a 1-D stack) keeps the integrated measure of its own dimension --
    that branch is unchanged.

    In:  x_end (E, N, d) element-node coordinates, dphi_dxi_qnp (Q, N, p)
         parametric basis gradients, W_q (Q,) quadrature weights,
         n_sg static int SG spatial dimension
    Out: scalar omega."""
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
    """Direct (fluctuation-free) part of the homogenized matrix,
    D_bar = int Ge^T C Ge dV, plus the SG measure omega.

    In:
        x_end: (E, N, d) element-node coordinates.
        dphi_dxi_qnp: (Q, N, p) parametric basis gradients.
        phi_qn: (Q, N) basis values.
        W_q: (Q,) quadrature weights.
        C_ess: (E, 6, 6) per-element stiffness.
        n_model: static int, 1 beam / 2 plate / 3 solid.
        n_sg: static int, SG spatial dimension.
    Out:
        D_bar: (H, H) direct integral, H = 4 beam / 6 plate, solid.
        omega: scalar SG measure (3-D SG -> solid: the node bounding-box
            VOLUME of the periodic SG, see _solid_omega,
            lower-dimensional SG -> solid: integrated measure,
            plate/beam: coordinate spans per n_sg, 1.0 fallback).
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
def _kernel_columns(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, periodic_cells, Ucols, eps_arr, trial, test,
                    n_unique, n_model, n_sg, mode):
    """Ucols (n, m) or None, eps_arr (E, 6, m) or None, mode macro | elem | none, trial, test traced indices."""
    E, N = int(x_end.shape[0]), int(x_end.shape[1])
    m = _n_columns(Ucols, eps_arr, mode, 4 if n_model == 1 else 6)
    e_e = None if eps_arr is None else jnp.transpose(eps_arr, (0, 2, 1))

    def element(t):
        u_mn3, x_nd, C_ss, e_m = t
        if mode == "macro":
            e_m = jnp.moveaxis(_macro_Ge(x_nd, phi_qn, n_model, n_sg), 2, 0)
        u_ax, e_ax = 0, 0
        if u_mn3 is None:
            u_mn3, u_ax = jnp.zeros((N, 3), x_nd.dtype), None
        if e_m is None:
            e_m, e_ax = jnp.zeros(6, x_nd.dtype), None
        return jax.vmap(_element_residual_single_case,
                        in_axes=(u_ax, None, None, None, None, None, e_ax, None, None), axis_size=m)(
            u_mn3, x_nd, dphi_dxi_qnp, phi_qn, W_q, C_ss, e_m, trial, test)

    chunk = max(1, int(slab_budget() / (int(W_q.shape[0]) * N * 3 * 8 * (m + 4))))
    R_e = _slab_map(jax.vmap(element), (_gather(Ucols, periodic_cells, 3), x_end, C_ess, e_e), E, chunk)
    return _scatter(R_e, periodic_cells, n_unique)


def kernel_columns(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, periodic_cells,
                   n_unique, n_model, n_sg, *, U=None, eps=None, trial="h",
                   test="h"):
    """In:  x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, periodic_cells, n_unique, n_model, n_sg, U, eps, trial, test
    Out: (n_unique, m), sum_e int B_test^T C (B_trial u_e + eps) dV, no pinned rows.
    Dhe: eps="macro". K U: U. Dhl U: U, trial="1". Dhl^T U: U, test="1".
    Dll U: U, "1", "1". Dle: eps="macro", test="1". Dha: eps=temp_ess.
    One compiled program per input shape serves every trial and test."""
    x_end = jnp.asarray(x_end)
    Ucols, eps_arr, mode, i_trial, i_test = _column_inputs(U, eps, trial, test, _OPS, 4 if n_model == 1 else 6,
                                                           x_end.dtype)
    return _kernel_columns(x_end, jnp.asarray(dphi_dxi_qnp), jnp.asarray(phi_qn), jnp.asarray(W_q),
                           jnp.asarray(C_ess), jnp.asarray(periodic_cells), Ucols, eps_arr, i_trial, i_test,
                           n_unique=int(n_unique), n_model=int(n_model), n_sg=int(n_sg), mode=mode)


@partial(jax.jit, static_argnames=("n_model", "n_sg"))
def element_tables(x_end, dphi_dxi_qnp, phi_qn, W_q, n_model, n_sg):
    """In:  x_end, dphi_dxi_qnp, phi_qn, W_q, n_model, n_sg
    Out: {dphi_dx (E, Q, N, d), Ge (E, Q, 6, H), dV_q (E, Q)}."""
    def one(x_nd):
        _, _, _, det_J_q, dphi_dx_qnd = _grad_rows(x_nd, dphi_dxi_qnp)
        return (dphi_dx_qnd, _macro_Ge(x_nd, phi_qn, n_model, n_sg),
                jnp.abs(det_J_q) * W_q)
    g, Ge, dV = jax.vmap(one)(x_end)
    return {"dphi_dx": g, "Ge": Ge, "dV_q": dV}


def thermal_direct(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, temp_ess, n_model,
                   n_sg):
    """In:  x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, temp_ess, n_model, n_sg
    Out: Dea (H,) = sum int Ge^T C a dV, Daa () = sum int a^T C a dV."""
    t = element_tables(jnp.asarray(x_end), jnp.asarray(dphi_dxi_qnp),
                       jnp.asarray(phi_qn), jnp.asarray(W_q), int(n_model),
                       int(n_sg))
    a = jnp.asarray(temp_ess)
    b = jnp.einsum("eij,ej->ei", jnp.asarray(C_ess), a)
    Dea = jnp.einsum("eqip,ei,eq->p", t["Ge"], b, t["dV_q"])
    Daa = jnp.einsum("ei,ei,e->", a, b, jnp.sum(t["dV_q"], axis=1))
    return Dea, Daa


def solid_system(batches, periodic_cells, n_unique, C_ess, n_model, n_sg, hi):
    """In:  batches of sg_mesh.build_batches, periodic_cells of each batch (sg_constraints.periodic_remap),
         n_unique, C_ess (E, 6, 6) or None (the conductivity alone), n_model, n_sg, hi (higher quadrature)
    Out: S {batches (with periodic_cells and C), n, n_sg, J [(J_euu, periodic_cells)], D_bar (H, H),
         Dhe (n, H) or None}"""
    S = dict(batches=batches, n=n_unique, n_sg=n_sg, J=[], D_bar=0.0, Dhe=None)
    for b, rc in zip(batches, periodic_cells):
        if hi:
            b["phi_qn"], b["dphi_dxi_qnp"], b["W_q"] = fe_tables(n_sg, b["nn"], hi=True)
        b["periodic_cells"] = jnp.asarray(rc)
        b["C"] = jnp.zeros((len(b["idx"]), 6, 6)) if C_ess is None else C_ess[jnp.asarray(b["idx"])]
        D_b, _ = compute_homogenized_constants(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"], b["C"],
                                                  n_model, n_sg)
        S["D_bar"] = S["D_bar"] + np.asarray(D_b)
        if C_ess is not None:
            S["J"].append((calculate_RHS_and_Ke_batch_periodic(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"],
                                                               b["C"], b["periodic_cells"], jnp.zeros(n_unique),
                                                               n_model, n_sg)[1], rc))
    if C_ess is not None:
        S["Dhe"] = system_columns(S, n_model, eps="macro")
    return S


def system_columns(S, n_model, U=None, eps=None, trial="h", test="h"):
    """In:  S of solid_system, n_model, U, eps ("macro" or (E, 6) on all elements), trial, test
    Out: (n, m) kernel_columns summed over the batches of S"""
    out = 0.0
    for b in S["batches"]:
        eps_b = eps if eps is None or isinstance(eps, str) else eps[b["idx"]]
        out = out + np.asarray(kernel_columns(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"], b["C"],
                                              b["periodic_cells"], S["n"], n_model, S["n_sg"], U=U, eps=eps_b,
                                              trial=trial, test=test))
    return out


def gamma_l_columns(S, n_model, V0):
    """In:  S of solid_system, or {batches, n, perm} of a shell SG, n_model 1 (beam, direction 1) or 2 (plate,
         directions 1 and 2), V0 (n, H)
    Out: {Dhl1V0, Dhl1TV0, Dl1e, Dl11V0} beam, and the same with 2, Dl12V0, Dl22V0 for a plate (n, H):
         DhlaV0 = D_hl_a V0, DhlaTV0 = D_hl_a^T V0, Dlae = D_l_a e, DlabV0 = D_l_ab V0 (test a, trial b)"""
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
    """In:  S, n_model, temp_ess (E, 6) free thermal strain per unit temperature
    Out: {a_ref = max |temp_ess|, and for a_ref > 0 Dha (n, 1) and Dea (H,) of temp_ess / a_ref, else None}"""
    a_ref = float(jnp.max(jnp.abs(temp_ess)))
    if not a_ref:
        return dict(a_ref=0.0, Dha=None, Dea=None)
    a = jnp.asarray(temp_ess) / a_ref
    return dict(a_ref=a_ref, Dha=system_columns(S, n_model, eps=a),
                Dea=sum(np.asarray(thermal_direct(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"], b["C"],
                                                  a[b["idx"]], n_model, S["n_sg"])[0]) for b in S["batches"]))


@jax.jit
def _conduction_elements(x_end, dphi_dxi_qnp, W_q, k_ess):
    """In:  x_end (E, N, d), dphi_dxi_qnp (Q, N, d), W_q (Q,), k_ess (E, 3, 3)
    Out: Ke (E, N, N) = int g^T k g dV, Dhg (E, N, 3) = int g^T k dV, Dgg (3, 3) = sum int k dV"""
    d = x_end.shape[2]

    def one(x_nd, k):
        J = jnp.einsum("nd,qnp->qdp", x_nd, dphi_dxi_qnp)
        dV = jnp.abs(jnp.linalg.det(J)) * W_q
        g = jnp.einsum("qpd,qnp->qnd", jnp.linalg.inv(J), dphi_dxi_qnp)
        g = jnp.concatenate([jnp.zeros(g.shape[:2] + (3 - d,)), g], axis=2)     # SG axes are the last of y1 y2 y3
        gk = jnp.einsum("qni,ij->qnj", g, k)
        return jnp.einsum("qnj,qmj,q->nm", gk, g, dV), jnp.einsum("qnj,q->nj", gk, dV), k * jnp.sum(dV)
    Ke, Dhg, Dgg = jax.vmap(one)(x_end, k_ess)
    return Ke, Dhg, jnp.sum(Dgg, axis=0)


def conduction_system(S, k_ess):
    """In:  S (its batches on the periodic nodes), k_ess (E, 3, 3)
    Out: J [(Ke, periodic_cells)], Dhg (n / 3, 3), Dgg (3, 3) of the temperature fluctuation, one value per node"""
    J, Dhg, Dgg = [], np.zeros((S["n"] // 3, 3)), 0.0
    for b in S["batches"]:
        Ke, Dhg_e, Dgg_b = _conduction_elements(b["x_end"], b["dphi_dxi_qnp"], b["W_q"], jnp.asarray(k_ess)[b["idx"]])
        rc = np.asarray(b["periodic_cells"], np.int64)
        J.append((Ke, rc))
        np.add.at(Dhg, rc.ravel(), np.asarray(Dhg_e).reshape(-1, 3))
        Dgg = Dgg + np.asarray(Dgg_b)
    return J, Dhg, Dgg


# ---- msg: shell

SHELL_NDOF = 6                                              # w1 w2 w3 om1 om2 om3, beam axis first
_SHELL_OPS = ("h", "1")
# parametric node coordinates, gmsh order: corners counterclockwise, then the mid-edge nodes, then the centre node
_Q8_REF = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0))
_REF_NODES = {4: _Q8_REF[:4], 8: _Q8_REF, 9: _Q8_REF + ((0.0, 0.0),),
              3: ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
              6: ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5))}


def _tying_table(fields, ties):
    """In:  fields: function (r, s) -> (2, K) assumed covariant shear [e_r, e_s] of each of K coefficients,
         ties: K tuples (r, s, l_r, l_s), the tied value l_r e_r + l_s e_s at (r, s)
    Out: points (K, 2), weights (K, 2) of the measured value, inverse of the K x K tying matrix."""
    A = np.array([lr * fields(r, s)[0] + ls * fields(r, s)[1] for r, s, lr, ls in ties])
    return np.array([t[:2] for t in ties]), np.array([t[2:] for t in ties]), np.linalg.inv(A)


def _mitc9_fields(r, s):
    """Bucalem and Bathe (1993) MITC9: e_r linear in r, quadratic in s, e_s quadratic in r, linear in s."""
    z = 0.0 * r
    one = z + 1.0
    m_r = (one, r, s, r * s, s * s, r * s * s)
    m_s = (one, s, r, r * s, r * r, r * r * s)
    return (np.array(m_r + (z,) * 6) if np.ndim(r) == 0 else jnp.stack(m_r + (z,) * 6, -1),
            np.array((z,) * 6 + m_s) if np.ndim(r) == 0 else jnp.stack((z,) * 6 + m_s, -1))


_A9, _B9 = 1.0 / np.sqrt(3.0), np.sqrt(0.6)
# MITC9 transverse shear (Bucalem and Bathe 1993, drawn in Chapelle and Bathe 2011 Fig. 8.9): e_rz tied at
# r = +-1/sqrt(3), s = -1, 0, 1, e_sz at s = +-1/sqrt(3), r = -1, 0, 1. The 8- and 9-node quads share it.
_TYING_9 = (_mitc9_fields,) + _tying_table(_mitc9_fields,
                                           [(r, s, 1.0, 0.0) for r in (-_A9, _A9) for s in (-1.0, 0.0, 1.0)] +
                                           [(r, s, 0.0, 1.0) for s in (-_A9, _A9) for r in (-1.0, 0.0, 1.0)])


def _plane_rr(r, s, xp):
    return xp.stack([0.0 * r + 1.0, r, s, r * s, s * s, r * s * s], -1)


def _plane_ss(r, s, xp):
    return xp.stack([0.0 * r + 1.0, s, r, r * s, r * r, r * r * s], -1)


def _plane_bilinear(r, s, xp):
    return xp.stack([0.0 * r + 1.0, r, s, r * s], -1)


def _plane_table(parts):
    """In:  parts (component "rr" | "ss" | "rs", basis function, tying points)
    Out: tuple of (component, points (k, 2), basis function, inverse of the k x k tying matrix)."""
    return tuple((c, np.array(p, float), f, np.linalg.inv(f(np.array(p)[:, 0], np.array(p)[:, 1], np)))
                 for c, f, p in parts)


# MITC9 in-plane covariant strains (Chapelle and Bathe 2011 Fig. 8.9), each triple [e11 e22 2e12] of the membrane
# rows and of the curvature rows: e_rr at r = +-1/sqrt(3), s = 0, +-sqrt(3/5), e_ss symmetric, e_rs at
# r, s = +-1/sqrt(3).
_PLANE_9 = _plane_table([("rr", _plane_rr, [(r, s) for r in (-_A9, _A9) for s in (-_B9, 0.0, _B9)]),
                         ("ss", _plane_ss, [(r, s) for s in (-_A9, _A9) for r in (-_B9, 0.0, _B9)]),
                         ("rs", _plane_bilinear, [(r, s) for r in (-_A9, _A9) for s in (-_A9, _A9)])])
# MITC4+ (Ko, Lee and Bathe 2017, Fig. 4 and Eq. 17): e_rr at A (0, 1) and B (0, -1), e_ss at C (1, 0) and
# D (-1, 0), e_rs at E (0, 0). Its transverse shear ties at A to D.
_M4P_TIE = ((0.0, 1.0), (0.0, -1.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 0.0))
# MITC3+ (Lee, Lee and Bathe 2014, Table 1, d = 1/10000 as chosen in their sec. 3): A, B, C inside the element,
# D, E, F on the lines from the barycentre to the edge midpoints
_D3P = 1.0e-4
_M3P_TIE = ((1 / 6, 2 / 3), (2 / 3, 1 / 6), (1 / 6, 1 / 6), (1 / 3 + _D3P, 1 / 3 - 2 * _D3P),
            (1 / 3 - 2 * _D3P, 1 / 3 + _D3P), (1 / 3 + _D3P, 1 / 3 + _D3P))


def _shell_points(x_nd, e3, phi_pn, dphi_pnp, perm):
    """In:  x_nd (N, 3), e3 (3,), phi_pn (P, N), dphi_pnp (P, N, 2) basis at P points, perm static axes
         (ax, cross0, cross1)
    Out: D1, D2 (P, N) surface derivatives, dJ (P,) area Jacobian, xi1, xi2, yv (P, 3) frame a1, a2, n,
         x (P, 3) point, all in perm order, Gm (P, 4) metric G11 G12 G21 G22."""
    Ja = dphi_pnp[:, :, 0] @ x_nd
    Jb = dphi_pnp[:, :, 1] @ x_nd
    a2 = Ja / jnp.linalg.norm(Ja, axis=1, keepdims=True)
    a1 = Jb - jnp.einsum("pi,pi->p", Jb, a2)[:, None] * a2
    a1 = a1 / jnp.linalg.norm(a1, axis=1, keepdims=True)
    n = jnp.cross(a1, a2)
    sgn = jnp.where(n @ e3 < 0.0, -1.0, 1.0)[:, None]      # normal along e3
    a1, n = sgn * a1, sgn * n
    G11, G12, G21, G22 = (jnp.einsum("pi,pi->p", a, J) for a, J in ((a1, Ja), (a1, Jb), (a2, Ja), (a2, Jb)))
    det = (G11 * G22 - G12 * G21)[:, None]
    D1 = (G22[:, None] * dphi_pnp[:, :, 0] - G21[:, None] * dphi_pnp[:, :, 1]) / det
    D2 = (-G12[:, None] * dphi_pnp[:, :, 0] + G11[:, None] * dphi_pnp[:, :, 1]) / det
    p = np.array(perm)
    return (D1, D2, jnp.linalg.norm(jnp.cross(Ja, Jb), axis=1), a1[:, p], a2[:, p], n[:, p], (phi_pn @ x_nd)[:, p],
            jnp.stack([G11, G12, G21, G22], axis=1))


def _shell_op_rows(op, phi_n, D1, D2, xi1, xi2, yv):
    """In:  op "h" (SG derivatives) | "1" (value of the macro derivative along x1), one point
    Out: B (8, 6N) rows [e11 e22 2e12 K11 K22 K12+K21 2g13 2g23], Dr (6N,) drilling row."""
    if op == "h":
        Da, Db, Nv = D1[:, None], D2[:, None], phi_n[:, None]
    else:
        Da, Db, Nv = xi1[0] * phi_n[:, None], xi2[0] * phi_n[:, None], jnp.zeros_like(phi_n)[:, None]
    z = jnp.zeros((phi_n.shape[0], 3), dtype=D1.dtype)

    def row(t, r):
        return jnp.concatenate([t, r], axis=1).reshape(-1)
    B = jnp.stack([row(Da * xi1, z), row(Db * xi2, z), row(Db * xi1 + Da * xi2, z),
                   row(z, Da * xi2), row(z, -Db * xi1), row(z, Db * xi2 - Da * xi1),
                   row(Da * yv, Nv * xi2), row(Db * yv, -Nv * xi1)])
    return B, row(-0.5 * (Da * xi2 - Db * xi1), Nv * yv)


def _from_covariant(ert, est, Gm_q):
    """Covariant shears (e_rt, e_st) or covariant rows turned back to the frame of the Gauss points with its metric
    Gm_q (Q, 4) = G11 G12 G21 G22.  Out: stacked [first, second] (Q, 2, K)."""
    G11, G12, G21, G22 = (Gm_q[:, i:i + 1] for i in range(4))
    det = G11 * G22 - G12 * G21
    return jnp.stack([(G22 * ert - G21 * est) / det, (-G12 * ert + G11 * est) / det], axis=1)


def _tied_points(x_nd, e3, perm, nn, tp):
    """Rows of a surface element at its tying points tp (T, 2), frame rebuilt there.
    Out: B (T, 8, 6N) rows, Gt (T, 4) metric, xi1, xi2, yv (T, 3) frame."""
    phi_tn, dphi_tnp = (jnp.asarray(a) for a in shell_basis(nn, np.asarray(tp, float)))
    D1, D2, _, xi1, xi2, yv, _, Gt = _shell_points(x_nd, e3, phi_tn, dphi_tnp, perm)
    return jax.vmap(partial(_shell_op_rows, "h"))(phi_tn, D1, D2, xi1, xi2, yv)[0], Gt, xi1, xi2, yv


def _shell_tied_shear(x_nd, e3, phi_qn, perm, shear, Gm_q):
    """Assumed transverse shear of a surface element. Each tied row is the whole row (translation and rotation
    columns) sampled at the tying points, the frame rebuilt at each tying point, the covariant shears e_rt = g.g_r,
    e_st = g.g_s interpolated and turned back with the Gauss-point metric.
    In:  shear "mitc9" 8- and 9-node quad (Bucalem and Bathe 1993, points of Chapelle and Bathe 2011 Fig. 8.9)
         | "mitc4p" MITC4+ quad (its shear is the covariant MITC4 of Ko, Lee and Bathe 2017 Eq. 6)
         | "mitc3p" MITC3+ triangle, corner columns (Lee, Lee and Bathe 2014 Eq. 16-17, bubble in _mitc3p_bubble),
         Gm_q (Q, 4) metric at the Gauss points
    Out: (Q, 2, 6N) rows [2g13, 2g23] at the Gauss points."""
    nn = x_nd.shape[0]
    xi_q = phi_qn @ jnp.asarray(_REF_NODES[nn])             # Gauss points in parametric coordinates
    if shear == "mitc3p":
        return _mitc3p_tied(x_nd, e3, perm, None, xi_q, Gm_q)
    if shear == "mitc4p":
        return _mitc4_cov(x_nd, e3, perm, xi_q, Gm_q)
    if shear != "mitc9":
        raise ValueError("msg: surface element rule is mitc9, mitc4p, mitc3p or none, got %r" % (shear,))
    fields, tp, lw, Ainv = _TYING_9
    B, Gt, _, _, _ = _tied_points(x_nd, e3, perm, nn, tp)
    Bt = B[:, 6:]
    e_r = Gt[:, 0:1] * Bt[:, 0] + Gt[:, 2:3] * Bt[:, 1]       # gamma . g_r at each tying point
    e_s = Gt[:, 1:2] * Bt[:, 0] + Gt[:, 3:4] * Bt[:, 1]       # gamma . g_s
    coef = jnp.asarray(Ainv) @ (jnp.asarray(lw[:, 0:1]) * e_r + jnp.asarray(lw[:, 1:2]) * e_s)   # (K, 6N)
    f_r, f_s = fields(xi_q[:, 0], xi_q[:, 1])               # (Q, K)
    return _from_covariant(f_r @ coef, f_s @ coef, Gm_q)


def _mitc4_cov(x_nd, e3, perm, xi_q, Gm_q):
    """MITC4 transverse shear of Dvorkin and Bathe as used in MITC4+ (Ko, Lee and Bathe 2017, Eq. 6, Fig. 2): the
    covariant e_rt tied at A (0, 1), B (0, -1), e_st at C (1, 0), D (-1, 0), frame rebuilt there,
      e_rt = 1/2 (1 + s) e_rt^A + 1/2 (1 - s) e_rt^B,   e_st = 1/2 (1 + r) e_st^C + 1/2 (1 - r) e_st^D.
    Out: (Q, 2, 6N)."""
    B, Gt, _, _, _ = _tied_points(x_nd, e3, perm, 4, _M4P_TIE[:4])
    Bt = B[:, 6:]
    er = Gt[:, 0:1] * Bt[:, 0] + Gt[:, 2:3] * Bt[:, 1]      # gamma . g_r at A, B, C, D
    es = Gt[:, 1:2] * Bt[:, 0] + Gt[:, 3:4] * Bt[:, 1]      # gamma . g_s
    r, s = xi_q[:, 0:1], xi_q[:, 1:2]
    return _from_covariant(0.5 * (1.0 + s) * er[0] + 0.5 * (1.0 - s) * er[1],
                           0.5 * (1.0 + r) * es[2] + 0.5 * (1.0 - r) * es[3], Gm_q)


def _bubble_rows(f, f_r, f_s, G):
    """Strain rows of the MITC3+ bubble rotation f4 (q1 a1 + q2 a2) at P points (Lee, Lee and Bathe 2014, Eq. 7-8).
    The bubble turns the director only: no membrane, no drilling (it lies in the plane of the flat triangle).
    In:  f, f_r, f_s (P,) f4 and its r, s derivatives, G (P, 4) metric
    Out: (P, 8, 2) rows [e11 e22 2e12 K11 K22 K12+K21 2g13 2g23] of the columns q1, q2."""
    G11, G12, G21, G22 = (G[:, i] for i in range(4))
    det = G11 * G22 - G12 * G21
    d1, d2 = (G22 * f_r - G21 * f_s) / det, (-G12 * f_r + G11 * f_s) / det
    z = jnp.zeros_like(f)
    st = jnp.stack
    return st([st([z, z], -1), st([z, z], -1), st([z, z], -1), st([z, d1], -1), st([-d2, z], -1),
               st([-d1, d2], -1), st([z, f], -1), st([-f, z], -1)], 1)


def _f4(xi):
    """Cubic bubble f4 = 27 r s (1 - r - s) of Lee, Lee and Bathe (2014) Eq. 7 and its r, s derivatives."""
    r, s = xi[:, 0], xi[:, 1]
    return 27.0 * r * s * (1.0 - r - s), 27.0 * s * (1.0 - 2.0 * r - s), 27.0 * r * (1.0 - r - 2.0 * s)


def _mitc3p_tied(x_nd, e3, perm, bubble, xi_q, Gm_q):
    """MITC3+ assumed transverse shear (Lee, Lee and Bathe 2014, Eq. 16-17): the covariant shears e_rt, e_st of the
    whole row sampled at the tying points A to F (Table 1), frame rebuilt there,
      e_rt = 2/3 (e_rt^B - 1/2 e_st^B) + 1/3 (e_rt^C + e_st^C) + 1/3 c (3 s - 1)
      e_st = 2/3 (e_st^A - 1/2 e_rt^A) + 1/3 (e_rt^C + e_st^C) + 1/3 c (1 - 3 r)
      c = (e_rt^F - e_rt^D) - (e_st^F - e_st^E).
    In:  bubble None (corner columns, (6N,)) | True (the 2 bubble columns), xi_q (Q, 2), Gm_q (Q, 4)
    Out: (Q, 2, K) rows [2g13, 2g23]."""
    B, Gt, _, _, _ = _tied_points(x_nd, e3, perm, 3, _M3P_TIE)
    Bt = (B if bubble is None else _bubble_rows(*_f4(jnp.asarray(_M3P_TIE)), Gt))[:, 6:]
    er = Gt[:, 0:1] * Bt[:, 0] + Gt[:, 2:3] * Bt[:, 1]      # gamma . g_r at each tying point (6, K)
    es = Gt[:, 1:2] * Bt[:, 0] + Gt[:, 3:4] * Bt[:, 1]      # gamma . g_s
    r, s = xi_q[:, 0:1], xi_q[:, 1:2]
    c = (er[5] - er[3]) - (es[5] - es[4])
    con = (er[2] + es[2]) / 3.0
    return _from_covariant(2.0 / 3.0 * (er[1] - 0.5 * es[1]) + con + c * (3.0 * s - 1.0) / 3.0,
                           2.0 / 3.0 * (es[0] - 0.5 * er[0]) + con + c * (1.0 - 3.0 * r) / 3.0, Gm_q)


def _mitc3p_bubble(pts, x_nd, e3, phi_qn, perm):
    """Rows of the MITC3+ bubble columns at the Gauss points: curvature from the gradient of f4, transverse shear
    tied as the corner columns (Eq. 16-17).  Out: (Q, 8, 2)."""
    Gm = pts[7]
    xi_q = phi_qn @ jnp.asarray(_REF_NODES[3])
    Bq = _bubble_rows(*_f4(xi_q), Gm)
    return Bq.at[:, 6:].set(_mitc3p_tied(x_nd, e3, perm, True, xi_q, Gm))


def _condense(S, Bq, C_ss, dA_q):
    """Static condensation of the MITC3+ bubble on the element (Lee, Lee and Bathe 2014, sec. 2.2): the bubble
    columns q take the energy minimum for every strain source S, q = -Kqq^-1 int Bq^T C S dA, so the strain left is
    S - Bq Kqq^-1 int Bq^T C S dA. Every product int A^T C S~ dA of the kernels is then the condensed one.
    In:  S (Q, 8, K), Bq (Q, 8, 2) or None, C_ss (8, 8), dA_q (Q,).  Out: (Q, 8, K)."""
    if Bq is None:
        return S
    CBq = jnp.einsum("ij,qjb,q->qib", C_ss, Bq, dA_q)
    Kqq = jnp.einsum("qia,qib->ab", Bq, CBq)
    return S - jnp.einsum("qib,bk->qik", Bq, jnp.linalg.solve(Kqq, jnp.einsum("qib,qik->bk", CBq, S)))


def _shell_bubble(shear, T, pts, x_nd, e3, phi_qn, perm):
    """Out: the MITC3+ bubble rows in the material frame (Q, 8, 2) for shear "mitc3p", else None."""
    return _turn(T, _mitc3p_bubble(pts, x_nd, e3, phi_qn, perm)) if shear == "mitc3p" else None


def _mitc4p_membrane(x_nd, e3, phi_qn, perm, Gq):
    """MITC4+ assumed membrane strains (Ko, Lee and Bathe 2017). Characteristic vectors x_r, x_s, x_d (Eq. 9),
    dual vectors m^r, m^s on the plane of x_r, x_s (Eq. 11), in-plane distortions c_r = x_d.m^r, c_s = x_d.m^s and
    d = c_r^2 + c_s^2 - 1 (Eq. 24), the covariant membrane strains at A to E (Eq. 17), interpolated by Eq. 27a-c,
    turned back to [e11 e22 2e12] with the Gauss-point metric. Bending and shear rows are not changed (Eq. 7).
    In:  Gq (Q, 4) metric at the Gauss points.  Out: (Q, 3, 6N)."""
    B, Gt, _, _, _ = _tied_points(x_nd, e3, perm, 4, _M4P_TIE)
    B_t = B[:, :3]
    ref = np.array(_REF_NODES[4])
    xr, xs, xd = (jnp.asarray(c / 4.0) @ x_nd for c in (ref[:, 0], ref[:, 1], ref[:, 0] * ref[:, 1]))
    Mi = jnp.linalg.inv(jnp.array([[xr @ xr, xr @ xs], [xs @ xr, xs @ xs]]))
    mr, ms = Mi[0, 0] * xr + Mi[0, 1] * xs, Mi[1, 0] * xr + Mi[1, 1] * xs
    cr, cs = xd @ mr, xd @ ms
    d = cr * cr + cs * cs - 1.0
    aA, aB, aC, aD, aE = cr * (cr - 1) / (2 * d), cr * (cr + 1) / (2 * d), cs * (cs - 1) / (2 * d), \
        cs * (cs + 1) / (2 * d), 2 * cr * cs / d

    def cov(k, u, v):                                       # g_u . E . g_v at tying point k from [e11 e22 2e12]
        G = Gt[k]
        gu, gv = (G[0], G[2]) if u == "r" else (G[1], G[3]), (G[0], G[2]) if v == "r" else (G[1], G[3])
        return gu[0] * gv[0] * B_t[k, 0] + gu[1] * gv[1] * B_t[k, 1] + 0.5 * (gu[0] * gv[1] + gu[1] * gv[0]) * B_t[k, 2]
    eA, eB, eC, eD, eE = cov(0, "r", "r"), cov(1, "r", "r"), cov(2, "s", "s"), cov(3, "s", "s"), cov(4, "r", "s")
    xi_q = phi_qn @ jnp.asarray(_REF_NODES[4])
    r, s = xi_q[:, 0:1], xi_q[:, 1:2]
    err = (0.5 * (1 - 2 * aA + s + 2 * aA * s * s) * eA + 0.5 * (1 - 2 * aB - s + 2 * aB * s * s) * eB
           + (s * s - 1) * (aC * eC + aD * eD + aE * eE))                                       # Eq. 27a
    ess = ((r * r - 1) * (aA * eA + aB * eB + aE * eE) + 0.5 * (1 - 2 * aC + r + 2 * aC * r * r) * eC
           + 0.5 * (1 - 2 * aD - r + 2 * aD * r * r) * eD)                                       # Eq. 27b
    ers = (0.25 * (r + 4 * aA * r * s) * eA + 0.25 * (-r + 4 * aB * r * s) * eB + 0.25 * (s + 4 * aC * r * s) * eC
           + 0.25 * (-s + 4 * aD * r * s) * eD + (1 + aE * r * s) * eE)                          # Eq. 27c
    return _from_tensor(err, ess, ers, Gq)


def _from_tensor(err, ess, ers, Gq):
    """Covariant in-plane strains e_rr, e_ss, e_rs (Q, K) turned back to [e11 e22 2e12] (Q, 3, K) with the
    Gauss-point metric Gq (Q, 4)."""
    G11, G12, G21, G22 = (Gq[:, i:i + 1] for i in range(4))
    det = G11 * G22 - G12 * G21
    P00, P01, P10, P11 = G22 / det, -G12 / det, -G21 / det, G11 / det
    return jnp.stack([P00 * P00 * err + 2 * P00 * P10 * ers + P10 * P10 * ess,
                      P01 * P01 * err + 2 * P01 * P11 * ers + P11 * P11 * ess,
                      2 * (P00 * P01 * err + (P00 * P11 + P10 * P01) * ers + P10 * P11 * ess)], axis=1)


def _shell_tied_plane(x_nd, e3, phi_qn, perm, Gq):
    """In-plane rows of the 8- and 9-node quad, MITC9: each triple [t11, t22, 2t12] of the membrane rows and of the
    curvature rows turned to the covariant components of _PLANE_9 at their tying points, interpolated, turned back
    at the Gauss points.
    In:  Gq (Q, 4) metric at the Gauss points.  Out: (Q, 6, 6N) rows [e11 e22 2e12 K11 K22 K12+K21]."""
    nn = x_nd.shape[0]
    xi_q = phi_qn @ jnp.asarray(_REF_NODES[nn])
    B, Gt, _, _, _ = _tied_points(x_nd, e3, perm, nn, np.concatenate([p for _, p, _, _ in _PLANE_9]))
    g = {"r": (Gt[:, 0:1], Gt[:, 2:3]), "s": (Gt[:, 1:2], Gt[:, 3:4])}
    out = []
    for k in (0, 3):
        a, b, c = B[:, k], B[:, k + 1], B[:, k + 2]
        E, i0 = {}, 0
        for comp, p, f, inv in _PLANE_9:
            u, v = g[comp[0]], g[comp[1]]
            m = (u[0] * v[0] * a + u[1] * v[1] * b + 0.5 * (u[0] * v[1] + u[1] * v[0]) * c)[i0:i0 + len(p)]
            E[comp] = f(xi_q[:, 0], xi_q[:, 1], jnp) @ (jnp.asarray(inv) @ m)
            i0 += len(p)
        out.append(_from_tensor(E["rr"], E["ss"], E["rs"], Gq))
    return jnp.concatenate(out, axis=1)


def _shell_drill_restore(T, Dr, yv):
    """Tied shear rows of a quad (MITC4+, MITC9) with the drilling part taken out: the rotation
    coefficients c of each node become c - (c.n) n at the Gauss point, and the removed part (c.n) om.n is put back
    through the drilling kinematics om.n = 1/2 [(w.a2),1 - (w.a1),2].
    In:  T (Q, 2, 6N) tied rows, Dr (Q, 6N) drilling rows, yv (Q, 3) normal.  Out: (Q, 2, 6N)."""
    Q = T.shape[0]
    T4 = T.reshape(Q, 2, -1, SHELL_NDOF)
    c = T4[..., 3:]
    cn = jnp.einsum("qiak,qk->qia", c, yv)
    kap_w = -Dr.reshape(Q, -1, SHELL_NDOF)[..., :3]         # w coefficients of 1/2 [(w.a2),1 - (w.a1),2]
    tr = T4[..., :3] + jnp.sum(cn, axis=2)[:, :, None, None] * kap_w[:, None]
    return jnp.concatenate([tr, c - cn[..., None] * yv[:, None, None, :]], axis=3).reshape(Q, 2, -1)


def _line_tied_rows(x_nd, e3, phi_qn, perm, rows):
    """MITC tying of a line element strip with nl = N / 2 nodes along the contour (r) and 2 along the beam axis (s):
    the rows are sampled at the nl - 1 Gauss-Legendre points of r on the two strip edges s = -1, 1 (frame rebuilt
    there) and interpolated by the Lagrange polynomials of degree nl - 2 through those r points, linear in s
    (Bathe, Finite Element Procedures 2014, sec. 5.4, and Bucalem and Bathe 1993, MITC9/MITC16).
    In:  rows strain row indices to tie (static).  Out: (Q, len(rows), 6N) tied rows at the Gauss points."""
    nl = x_nd.shape[0] // 2
    rt = np.polynomial.legendre.leggauss(nl - 1)[0]
    tie = np.array([(a, b) for b in (-1.0, 1.0) for a in rt])
    phi_tn, dphi_tnp = (jnp.asarray(a) for a in strip_basis(nl, tie))
    D1, D2, _, xi1, xi2, yv, _, _ = _shell_points(x_nd, e3, phi_tn, dphi_tnp, perm)
    Bt = jax.vmap(partial(_shell_op_rows, "h"))(phi_tn, D1, D2, xi1, xi2, yv)[0][:, list(rows)]
    rn = np.linspace(-1.0, 1.0, nl)
    ref = np.concatenate([np.stack([rn, -np.ones(nl)], 1), np.stack([rn[::-1], np.ones(nl)], 1)])
    xi_q = phi_qn @ jnp.asarray(ref)
    r, sq = xi_q[:, 0], xi_q[:, 1]
    M = []
    for k in range(nl - 1):
        m = jnp.ones_like(r)
        for j in range(nl - 1):
            if j != k:
                m = m * (r - rt[j]) / (rt[k] - rt[j])
        M.append(m)
    M = jnp.stack(M, axis=1)
    P = jnp.concatenate([M * (0.5 * (1.0 - sq))[:, None], M * (0.5 * (1.0 + sq))[:, None]], axis=1)
    return jnp.einsum("qt,tin->qin", P, Bt)


def _shell_B(op, pts, x_nd, e3, phi_qn, perm, shear):
    """op None or 0: "h" with MITC shear, 1: "1". A traced op selects at run time.
    pts: _shell_points at the Gauss points.  Out: B (Q, 8, 6N) strain rows at the Gauss points."""
    D1, D2, _, xi1, xi2, yv, _, Gm = pts

    def rows_h():
        B, Dr = jax.vmap(partial(_shell_op_rows, "h"))(phi_qn, D1, D2, xi1, xi2, yv)
        if shear == "mitc_line":                            # line element strip of 3 to 5 nodes, g23 tied
            return B.at[:, 7, :].set(_line_tied_rows(x_nd, e3, phi_qn, perm, (7,))[:, 0])
        if shear == "none":                                 # 6-node triangle, untied
            return B
        T = _shell_tied_shear(x_nd, e3, phi_qn, perm, shear, Gm)
        if shear != "mitc3p":                               # quads: drilling part of the tied rotation columns
            T = _shell_drill_restore(T, Dr, yv)
        if shear == "mitc9":                                # in-plane rows tied too (full MITC9)
            B = B.at[:, :6].set(_shell_tied_plane(x_nd, e3, phi_qn, perm, Gm))
        elif shear == "mitc4p":                             # MITC4+ membrane rows
            B = B.at[:, :3].set(_mitc4p_membrane(x_nd, e3, phi_qn, perm, Gm))
        return jnp.concatenate([B[:, :6], T], axis=1)

    def rows_1():
        return jax.vmap(partial(_shell_op_rows, "1"))(phi_qn, D1, D2, xi1, xi2, yv)[0]
    return rows_h() if op is None else jax.lax.switch(op, (rows_h, rows_1))


def _shell_macro_rows(n_model, xi1, xi2, yv, x):
    """Out: (8, H) macro strain rows at one point, H = 6 (n_model 3, e = [G11 G22 G33 2G23 2G13 2G12])
    | 4 (n_model 1, e = [g11 k1 k2 k3])."""
    X11, X21, X31 = xi1
    X12, X22, X32 = xi2
    C31, C32, C33 = yv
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
        raise ValueError("msg: shell n_model is 1 or 3, got %r" % (n_model,))
    x2, x3 = x[1], x[2]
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
    """pts: _shell_points at the Gauss points.  Out: (Q, 8, H) macro strain map at the Gauss points."""
    _, _, _, xi1, xi2, yv, x, _ = pts
    return jax.vmap(partial(_shell_macro_rows, n_model))(xi1, xi2, yv, x)


def _shell_material_turn(pts, e1, perm):
    """Strain rows of the element frame (a1, a2, n of _shell_points) turned to the material frame m1 = e1 projected
    on the tangent plane at each Gauss point, m2 = n x m1, n kept. m1 = c a1 + s a2.
    In:  pts at the Gauss points, e1 (3,) yaml fiber direction (x, y, z), perm.  Out: T (Q, 8, 8), rows
    [e11 e22 2e12 K11 K22 K12+K21 2g13 2g23] of the material frame from those of the element frame."""
    _, _, _, xi1, xi2, yv, _, _ = pts
    e = e1[np.array(perm)]
    m = e[None, :] - (yv @ e)[:, None] * yv
    m = m / jnp.linalg.norm(m, axis=1, keepdims=True)
    c, s = jnp.einsum("qi,qi->q", m, xi1), jnp.einsum("qi,qi->q", m, xi2)
    cc, ss, cs = c * c, s * s, c * s
    P = jnp.stack([jnp.stack([cc, ss, cs], -1), jnp.stack([ss, cc, -cs], -1),
                   jnp.stack([-2 * cs, 2 * cs, cc - ss], -1)], 1)          # (Q, 3, 3) tensor rows, engineering shear
    S = jnp.stack([jnp.stack([c, s], -1), jnp.stack([-s, c], -1)], 1)
    T = jnp.zeros((c.shape[0], 8, 8), c.dtype)
    return T.at[:, 0:3, 0:3].set(P).at[:, 3:6, 3:6].set(P).at[:, 6:8, 6:8].set(S)


def _turn(T, A):
    """T (Q, 8, 8) or None, A (Q, 8, K).  Out: T A (A when T is None)."""
    return A if T is None else jnp.einsum("qij,qjk->qik", T, A)


def _shell_residual(Bt, Bs, C_ss, dA_q, u_k, e_m, m):
    """In:  Bt, Bs (Q, 8, K) trial and test rows, C_ss (8, 8), dA_q (Q,), u_k (m, K) | (K,) one for every column
         | None, e_m (m, 8) | (m, Q, 8) strain columns or None, m columns
    Out: (m, K) R = sum_q Bs^T C (Bt u + e) dA, one row per column."""
    def one(u, e):
        eps_qs = jnp.einsum("qin,n->qi", Bt, u) + e
        stress = jnp.einsum("ij,qj,q->qi", C_ss, eps_qs, dA_q)
        return jnp.einsum("qin,qi->n", Bs, stress)
    u_ax = None if u_k is None or u_k.ndim == 1 else 0
    e_ax = None if e_m is None else 0
    u_k = jnp.zeros(Bt.shape[2], Bt.dtype) if u_k is None else u_k
    e_m = jnp.zeros(8, Bt.dtype) if e_m is None else e_m
    return jax.vmap(one, in_axes=(u_ax, e_ax), axis_size=m)(u_k, e_m)

def shell_C_ess(D_by, G_by, sec, n_elem, h=1.0):
    """In:  D_by (S, 6, 6), G_by (S, 2, 2), sec (E,) or None, n_elem, h strip depth (line elements)
    Out: (E, 8, 8) wall law of each element per unit length, block diagonal [D 0, 0 G] / h."""
    D_by = np.asarray(D_by, float).reshape(-1, 6, 6)
    C8 = np.zeros((len(D_by), 8, 8))
    C8[:, :6, :6] = D_by
    C8[:, 6:, 6:] = np.asarray(G_by, float).reshape(-1, 2, 2)
    sec = np.zeros(n_elem, np.int64) if sec is None else np.asarray(sec, np.int64)
    return jnp.asarray(C8[sec] / h)


@partial(jax.jit, static_argnames=("n_model", "perm", "shear"))
def calculate_RHS_and_Ke_batch_periodic_shell(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, e3, periodic_cells,
                                              u_g_flat, n_model, perm=(0, 1, 2), shear="mitc_line", e1=None):
    """In:  x_end (E, N, 3), basis tables, C_ess (E, 8, 8), e3 (E, 3), periodic_cells (E, N),
         u_g_flat (n_unique,) zero seed, n_model static 1 | 3, perm, shear, e1 (E, 3) or None
    Out: rhs (n_unique, H) macro columns, J_euu (E, 6N, 6N) element stiffness (MITC3+: bubble condensed), no pinned
         rows."""
    u_end = transform_global_unraveled_to_element_node(periodic_cells, u_g_flat, U=SHELL_NDOF)
    N = x_end.shape[1]

    def element(t):
        u_nd, x_nd, C_ss, e3_e, e1_e = t
        pts = _shell_points(x_nd, e3_e, phi_qn, dphi_dxi_qnp, perm)
        T = None if e1_e is None else _shell_material_turn(pts, e1_e, perm)
        B, dA_q = _turn(T, _shell_B(None, pts, x_nd, e3_e, phi_qn, perm, shear)), pts[2] * W_q
        Bq = _shell_bubble(shear, T, pts, x_nd, e3_e, phi_qn, perm)
        Bc = _condense(B, Bq, C_ss, dA_q)
        Ge = jnp.moveaxis(_condense(_turn(T, _shell_macro_Ge(pts, n_model)), Bq, C_ss, dA_q), 2, 0)
        R = _shell_residual(Bc, B, C_ss, dA_q, u_nd.reshape(-1), Ge, Ge.shape[0])
        CB = jnp.einsum("ij,qjn->qin", C_ss, Bc * dA_q[:, None, None])
        return R.reshape(-1, N, SHELL_NDOF), jnp.einsum("qim,qin->mn", B, CB)

    chunk = max(1, int(slab_budget() / (int(W_q.shape[0]) * 8 * N * SHELL_NDOF * 8 * 4)))
    R_e, J_euu = _slab_map(jax.vmap(element), (u_end, x_end, C_ess, e3, e1), x_end.shape[0], chunk)
    return _scatter(R_e, periodic_cells, u_g_flat.shape[0]), J_euu


@partial(jax.jit, static_argnames=("n_model", "perm", "shear"))
def compute_homogenized_constants_shell(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, e3, n_model, perm=(0, 1, 2),
                                        e1=None, shear="mitc_line"):
    """In:  x_end (E, N, 3), basis tables, C_ess (E, 8, 8), e3 (E, 3), n_model, perm, e1 (E, 3) or None, shear
    Out: D_bar (H, H) = sum int Ge^T C Ge dA (MITC3+: bubble condensed), area () = sum dA."""
    def one(x_nd, C_ss, e3_e, e1_e):
        pts = _shell_points(x_nd, e3_e, phi_qn, dphi_dxi_qnp, perm)
        T = None if e1_e is None else _shell_material_turn(pts, e1_e, perm)
        Ge, dA_q = _turn(T, _shell_macro_Ge(pts, n_model)), pts[2] * W_q
        Bq = _shell_bubble(shear, T, pts, x_nd, e3_e, phi_qn, perm)
        return jnp.einsum("qip,ij,qjr,q->pr", Ge, C_ss, _condense(Ge, Bq, C_ss, dA_q), dA_q), jnp.sum(dA_q)
    D, A = jax.vmap(one)(x_end, C_ess, e3, e1)
    return jnp.sum(D, axis=0), jnp.sum(A)


@partial(jax.jit, static_argnames=("n_unique", "n_model", "mode", "perm", "shear"))
def _shell_kernel_columns(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, e3, periodic_cells, Ucols, eps_arr, trial,
                          test, n_unique, n_model, mode, perm, shear, e1=None):
    """Ucols (n, m) or None, eps_arr (E, 8, m) or None, mode macro | elem | none, trial, test traced indices,
    e1 (E, 3) or None."""
    N = int(x_end.shape[1])
    m = _n_columns(Ucols, eps_arr, mode, 4 if n_model == 1 else 6)
    e_e = None if eps_arr is None else jnp.transpose(eps_arr, (0, 2, 1))

    def element(t):
        u_mn6, x_nd, C_ss, e3_e, e_m, e1_e = t
        pts = _shell_points(x_nd, e3_e, phi_qn, dphi_dxi_qnp, perm)
        T = None if e1_e is None else _shell_material_turn(pts, e1_e, perm)
        Bt = _turn(T, _shell_B(trial, pts, x_nd, e3_e, phi_qn, perm, shear))
        Bs = jax.lax.cond(test == trial, lambda: Bt,
                          lambda: _turn(T, _shell_B(test, pts, x_nd, e3_e, phi_qn, perm, shear)))
        dA_q = pts[2] * W_q
        Bq = _shell_bubble(shear, T, pts, x_nd, e3_e, phi_qn, perm)
        if mode == "macro":
            e_m = jnp.moveaxis(_condense(_turn(T, _shell_macro_Ge(pts, n_model)), Bq, C_ss, dA_q), 2, 0)
        elif e_m is not None and Bq is not None:            # (m, 8) element columns, condensed on every Gauss point
            e_m = jnp.moveaxis(_condense(jnp.broadcast_to(e_m.T[None], (dA_q.shape[0], 8, m)), Bq, C_ss, dA_q), 2, 0)
        u_mk = None if u_mn6 is None else u_mn6.reshape(m, -1)
        return _shell_residual(_condense(Bt, Bq, C_ss, dA_q), Bs, C_ss, dA_q, u_mk, e_m, m).reshape(m, N, SHELL_NDOF)

    chunk = max(1, int(slab_budget() / (int(W_q.shape[0]) * 8 * N * SHELL_NDOF * 8 * (m + 4))))
    R_e = _slab_map(jax.vmap(element), (_gather(Ucols, periodic_cells, SHELL_NDOF), x_end, C_ess, e3, e_e, e1),
                    x_end.shape[0], chunk)
    return _scatter(R_e, periodic_cells, n_unique)


def shell_kernel_columns(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, e3, periodic_cells, n_unique, n_model, *,
                         U=None, eps=None, trial="h", test="h", perm=(0, 1, 2), shear="mitc_line", e1=None):
    """In:  x_end, basis tables, C_ess, e3, periodic_cells, n_unique, n_model, U (n, m), eps "macro" | (E, 8)
         | (E, 8, m), trial, test, perm, shear, e1 (E, 3) yaml fiber direction of surface elements or None
    Out: (n_unique, m), sum_e int B_test^T C (B_trial u_e + eps) dA.
    Dhe: eps="macro". K U: U. Dhl U: U, trial="1". Dhl^T U: U, test="1". Dll U: U, "1", "1".
    Dle: eps="macro", test="1". One compiled program per input shape serves every trial and test."""
    x_end = jnp.asarray(x_end)
    Ucols, eps_arr, mode, i_trial, i_test = _column_inputs(U, eps, trial, test, _SHELL_OPS,
                                                           4 if n_model == 1 else 6, x_end.dtype)
    return _shell_kernel_columns(x_end, jnp.asarray(dphi_dxi_qnp), jnp.asarray(phi_qn), jnp.asarray(W_q),
                                 jnp.asarray(C_ess, x_end.dtype), jnp.asarray(e3, x_end.dtype),
                                 jnp.asarray(periodic_cells), Ucols, eps_arr, i_trial, i_test,
                                 n_unique=int(n_unique), n_model=int(n_model), mode=mode,
                                 perm=tuple(int(a) for a in perm), shear=shear,
                                 e1=None if e1 is None else jnp.asarray(e1, x_end.dtype))


def shell_system(batches, n_unique, n_model, perm):
    """In:  shell batches (x_end, basis tables, C, e3, periodic_cells, shear, e1 when given), n_unique, n_model, perm
    Out: J [(J_euu, periodic_cells)], Dhe (n, H), D_bar (H, H)"""
    J, Dhe, D_bar = [], 0.0, 0.0
    for b in batches:
        rhs, J_b = calculate_RHS_and_Ke_batch_periodic_shell(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"],
                                                             b["C"], b["e3"], b["periodic_cells"],
                                                             jnp.zeros(n_unique), n_model, perm, b["shear"],
                                                             b.get("e1"))
        J.append((J_b, np.asarray(b["periodic_cells"])))
        Dhe = Dhe + np.asarray(rhs)
        D_bar = D_bar + np.asarray(compute_homogenized_constants_shell(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"],
                                                                       b["W_q"], b["C"], b["e3"], n_model, perm,
                                                                       b.get("e1"), b["shear"])[0])
    return J, Dhe, D_bar


def shell_system_columns(batches, n_unique, n_model, perm, U=None, eps=None, trial="h", test="h"):
    """In:  shell batches, n_unique, n_model, perm, U (n, m), eps, trial, test as in shell_kernel_columns
    Out: (n, m) shell_kernel_columns summed over the batches, K U with the defaults"""
    return sum(np.asarray(shell_kernel_columns(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"], b["C"], b["e3"],
                                               b["periodic_cells"], n_unique, n_model, U=U, eps=eps, trial=trial,
                                               test=test, perm=perm, shear=b["shear"], e1=b.get("e1")))
               for b in batches)
