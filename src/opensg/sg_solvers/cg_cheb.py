"""cg_cheb.py -- block-Jacobi + Chebyshev preconditioned CG, matrix-free on the element tangents.

batches:        element batches, [(J_euu (E, N*nd, N*nd), periodic_cells (E, N))]
n_unique:       number of fluctuation dofs (int)
pin_dofs:       Dirichlet dofs, identity rows of the operator (n_pin,)
rtol:           relative residual of each column (float)
max_iter:       iteration cap, the last iterate is returned when it is reached (int)
C_rows:         Lagrange constraint columns, None = no rows (n, k)
B:              right-hand side columns (n, m)
"""
from functools import partial

import numpy as np

import jax
import jax.numpy as jnp

from fe_jax.setup import (transform_global_unraveled_to_element_node,
                          transform_element_node_to_global_unraveled_sum)

_CG_PREC = jax.lax.Precision.HIGHEST     # jax's own _vdot precision
_BLOCK_SHIFT = 1e-8      # added to the diagonal of every node block before its inverse
_CHEB_DEGREE = 4         # Chebyshev steps of the cg_cheb preconditioner
_CHEB_LOW = 1.0 / 25.0   # lower end of their Chebyshev interval, a fraction of the upper end


def cap_warning(solver, n_iter, res_rel, rtol):
    """Print one line when a CG solver stops at its iteration cap above its tolerance.

    Parameters
    ----------
    solver : str
        Solver name.
    n_iter : int
        Iterations run.
    res_rel : float
        Largest relative residual reached over the columns.
    rtol : float
        Relative residual asked for.
    """
    print("%s: iteration cap reached after %d iterations, relative residual %.1e above %.0e, the last iterate is"
          " returned" % (solver, n_iter, res_rel, rtol))


# ------------------------------------------------------------ shared by the iterative solvers
def batch_node_blocks(batches, n_unique, nd):
    """Node-diagonal blocks of the stiffness, summed from the element tangents of every batch.

    Parameters
    ----------
    batches : list of tuple
        (J_euu (E, N*nd, N*nd), periodic_cells (E, N)) of each batch.
    n_unique : int
        Number of fluctuation dofs n.
    nd : int
        Dofs per node.

    Returns
    -------
    ndarray, shape (n/nd, nd, nd)
    """
    n_nodes = n_unique // nd
    blocks_vpq = np.zeros((n_nodes, nd, nd))
    for J, pc in batches:
        N = pc.shape[1]
        bl_enpq = np.einsum("enpnq->enpq", np.asarray(J).reshape(-1, N, nd, N, nd))
        nodes_z = np.asarray(pc, np.int64).ravel()
        for p in range(nd):
            for q in range(nd):
                blocks_vpq[:, p, q] += np.bincount(nodes_z, weights=bl_enpq[:, :, p, q].ravel(), minlength=n_nodes)
    return blocks_vpq


def batch_abs_row_sums(batches, n_unique, nd):
    """Sum over the elements of the row sums of ``|J_euu|``, at least the row sums of ``|K|``.

    Parameters
    ----------
    batches : list of tuple
        (J_euu (E, N*nd, N*nd), periodic_cells (E, N)) of each batch.
    n_unique : int
        Number of fluctuation dofs n.
    nd : int
        Dofs per node.

    Returns
    -------
    ndarray, shape (n,)
    """
    r_n = np.zeros(n_unique)
    for J, pc in batches:
        dofs_z = (np.asarray(pc, np.int64)[:, :, None] * nd + np.arange(nd)).ravel()
        r_n += np.bincount(dofs_z, weights=np.abs(np.asarray(J)).sum(axis=2).ravel(), minlength=n_unique)
    return r_n


def inverse_node_blocks(blocks_vpq):
    """Inverses of the node blocks, _BLOCK_SHIFT added to their diagonal.

    Parameters
    ----------
    blocks_vpq : ndarray, shape (nodes, nd, nd)

    Returns
    -------
    ndarray, shape (nodes, nd, nd)
    """
    return np.linalg.inv(blocks_vpq + _BLOCK_SHIFT * np.eye(blocks_vpq.shape[-1])[None])


def block_jacobi(inv_blocks_vpq, X):
    """Apply the inverse node blocks node by node.

    Parameters
    ----------
    inv_blocks_vpq : array, shape (nodes, nd, nd)
    X : array, shape (n,) or (n, h)

    Returns
    -------
    array, same shape as X
    """
    nd = inv_blocks_vpq.shape[-1]
    return (inv_blocks_vpq @ X.reshape(X.shape[0] // nd, nd, -1)).reshape(X.shape)


def chebyshev_shifts(lo, hi, degree):
    """Chebyshev points of [lo, hi], the inverse step lengths of chebyshev_steps.

    Parameters
    ----------
    lo, hi : float
        Ends of the interval.
    degree : int
        Number of points.

    Returns
    -------
    ndarray, shape (degree,)
    """
    i_d = np.arange(1, degree + 1)
    return 0.5 * (hi + lo) + 0.5 * (hi - lo) * np.cos(np.pi * (2 * i_d - 1) / (2 * degree))


def chebyshev_steps(A_op, M_op, theta_d, b, x=None):
    """One Richardson step x + M_op(b - A_op(x)) / th for every shift th.

    Parameters
    ----------
    A_op, M_op : callable
        Operator and preconditioner, (n,) -> (n,).
    theta_d : array, shape (degree,)
        Shifts of chebyshev_shifts.
    b : array, shape (n,)
        Right-hand side.
    x : array or None, shape (n,)
        Start, None = zero.

    Returns
    -------
    array, shape (n,)
    """
    if x is None:
        x, theta_d = M_op(b) / theta_d[0], theta_d[1:]
    for th in theta_d:
        x = x + M_op(b - A_op(x)) / th
    return x


def cheb_shifts(abs_rows_n, blocks_vpq):
    """Shifts of the cg_cheb preconditioner on [_CHEB_LOW hi, hi], hi the Gershgorin estimate (at least 1).

    Parameters
    ----------
    abs_rows_n : ndarray, shape (n,)
        Row sums of ``|A|``, 1 on an identity row.
    blocks_vpq : ndarray, shape (nodes, nd, nd)
        Node blocks of the preconditioner.

    Returns
    -------
    ndarray, shape (_CHEB_DEGREE,)
    """
    hi = max(float((abs_rows_n / np.einsum("npp->np", blocks_vpq).ravel()).max()), 1.0)
    return chebyshev_shifts(_CHEB_LOW * hi, hi, _CHEB_DEGREE)


# ------------------------------------------------------------ the CG loop
def _vdotH(x, y):
    """Dot product at _CG_PREC.

    Parameters
    ----------
    x, y : array, shape (n,)

    Returns
    -------
    array, shape ()
    """
    return jnp.vdot(x, y, precision=_CG_PREC)


def _cg(A_op, M_op, b, tol, kcap):
    """PCG of one column from x0 = 0, stops at <r, r> <= tol^2 <b, b> or after kcap iterations.

    Parameters
    ----------
    A_op, M_op : callable
        Operator and preconditioner, (n,) -> (n,).
    b : array, shape (n,)
    tol : float
        Relative residual.
    kcap : int
        Iteration cap.

    Returns
    -------
    x : array, shape (n,)
        Last iterate.
    k : array of int, shape ()
        Iterations run.
    res_rel : array, shape ()
        Relative residual reached.
    """
    x0 = jnp.zeros_like(b)
    r0 = b - A_op(x0)
    z0 = M_op(r0)
    bb = _vdotH(b, b)
    atol2 = jnp.maximum(jnp.square(tol) * bb, 0.0)

    def cond(v):
        return (_vdotH(v[1], v[1]) > atol2) & (v[4] < kcap)

    def body(v):
        x, r, gamma, p, k = v
        Ap = A_op(p)
        alpha = gamma / _vdotH(p, Ap)
        x_ = x + alpha * p
        r_ = r - alpha * Ap
        z_ = M_op(r_)
        gamma_ = _vdotH(r_, z_)
        return (x_, r_, gamma_, z_ + (gamma_ / gamma) * p, k + 1)

    s = jax.lax.while_loop(
        cond, body, (x0, r0, _vdotH(r0, z0), z0, jnp.zeros((), jnp.int64)))
    return s[0], s[4], jnp.sqrt(_vdotH(s[1], s[1]) / jnp.where(bb > 0, bb, 1.0))


def _cheb_cg(A_op, M_blk, theta_d, B_mn, tol, kcap):
    """CG of every column with the Chebyshev preconditioner.

    Parameters
    ----------
    A_op : callable
        Operator, (n,) -> (n,).
    M_blk : callable
        Block-Jacobi preconditioner, (n,) -> (n,).
    theta_d : array, shape (degree,)
        Chebyshev shifts.
    B_mn : array, shape (m, n)
        Right-hand sides as rows.
    tol : float
    kcap : int

    Returns
    -------
    tuple
        X (m, n), iterations (m,), relative residuals (m,).
    """
    M_op = partial(chebyshev_steps, A_op, M_blk, theta_d)
    return jax.vmap(lambda b: _cg(A_op, M_op, b, tol, kcap))(B_mn)


# ------------------------------------------------------------ EBE form
def ebe_product(batches, mask_n, n_unique, z):
    """y = K z element by element through the periodic gather and scatter, the pinned dofs as identity rows.

    Parameters
    ----------
    batches : tuple of tuple
        (J_euu, periodic_cells) of each batch.
    mask_n : array, shape (n,)
        0 on the pinned dofs, 1 elsewhere.
    n_unique : int
        Number of fluctuation dofs n.
    z : array, shape (n,)

    Returns
    -------
    array, shape (n,)
    """
    f = jnp.zeros_like(z)
    for J_euu, periodic_cells in batches:
        nd = J_euu.shape[1] // periodic_cells.shape[1]     # dofs per node
        z_enu = transform_global_unraveled_to_element_node(periodic_cells, z * mask_n, U=nd)
        _, N, U = z_enu.shape
        f_eu = jnp.einsum('eij,ej->ei', J_euu, z_enu.reshape(-1, N * U))
        f = f + transform_element_node_to_global_unraveled_sum(
            periodic_cells=periodic_cells, v_en=f_eu.reshape(-1, N, U), num_nodes=n_unique // U)
    return jnp.where(mask_n > 0, f, z)


def device_batches(batches):
    """The element batches as jax arrays, one device copy shared by every product built on it.

    Parameters
    ----------
    batches : list of tuple
        (J_euu, periodic_cells) of each batch.

    Returns
    -------
    tuple of tuple of jax.Array
    """
    return tuple((jnp.asarray(J), jnp.asarray(pc, jnp.int64)) for J, pc in batches)


@partial(jax.jit, static_argnames=["n_unique"])
def _ebe_columns(batches, mask_n, Z_nm, n_unique):
    """ebe_product of every column.

    Parameters
    ----------
    batches : tuple of tuple
    mask_n : array, shape (n,)
    Z_nm : array, shape (n, m)
    n_unique : int

    Returns
    -------
    array, shape (n, m)
    """
    return jax.vmap(lambda z: ebe_product(batches, mask_n, n_unique, z), in_axes=1, out_axes=1)(Z_nm)


def ebe_matmul(batches, n_unique):
    """Element-by-element product K X on the host, no pinned dof.

    Parameters
    ----------
    batches : list or tuple of tuple
        Host batches or device_batches.
    n_unique : int

    Returns
    -------
    callable
        K_mv(X (n, m)) -> ndarray (n, m).
    """
    jb = device_batches(batches)
    mask_n = jnp.ones(int(n_unique))

    def K_mv(X_nm):
        return np.asarray(_ebe_columns(jb, mask_n, jnp.asarray(X_nm), n_unique=int(n_unique)))
    return K_mv


def _proj(Q_nk, x):
    """x - Q Q^T x.

    Parameters
    ----------
    Q_nk : array, shape (n, k)
        Orthonormal columns of the constraint rows.
    x : array, shape (n,)

    Returns
    -------
    array, shape (n,)
    """
    return x - Q_nk @ (Q_nk.T @ x)


@partial(jax.jit, static_argnames=["n_unique"])
def _ebe_solve(batches, mask_n, Q_nk, inv_blocks_vpq, theta_d, B_mn, tol, kcap, n_unique):
    """Vmapped CG of every column in one program, projected on Q^T X = 0 when Q_nk is given.

    Parameters
    ----------
    batches : tuple of tuple
    mask_n : array, shape (n,)
    Q_nk : array or None, shape (n, k)
    inv_blocks_vpq : array, shape (nodes, nd, nd)
    theta_d : array, shape (degree,)
    B_mn : array, shape (m, n)
    tol : float
    kcap : int
    n_unique : int

    Returns
    -------
    tuple
        X (m, n), iterations (m,), relative residuals (m,).
    """
    K_op = partial(ebe_product, batches, mask_n, n_unique)
    M_blk = partial(block_jacobi, inv_blocks_vpq)
    if Q_nk is None:
        return _cheb_cg(K_op, M_blk, theta_d, B_mn, tol, kcap)
    proj = partial(_proj, Q_nk)
    S = partial(chebyshev_steps, K_op, M_blk, theta_d)

    def A_op(x):
        px = proj(x)
        return proj(K_op(px)) + (x - px)

    def M_op(x):
        px = proj(x)
        return proj(S(px)) + (x - px)

    X_mn, k_m, res_m = jax.vmap(lambda b: _cg(A_op, M_op, b, tol, kcap))(jax.vmap(proj)(B_mn))
    return jax.vmap(proj)(X_mn), k_m, res_m


def make_cg_cheb(batches, n_unique, pin_dofs, rtol, max_iter, C_rows=None):
    """Matrix-free CG solver on the element tangents of every batch, projected on the rows when C_rows is given.

    Parameters
    ----------
    batches : list of tuple
        (J_euu (E, N*nd, N*nd), periodic_cells (E, N)) of each batch.
    n_unique : int
        Number of fluctuation dofs n.
    pin_dofs : array_like of int, shape (n_pin,)
        Dirichlet dofs.
    rtol : float
        Relative residual of each column.
    max_iter : int
        Iteration cap.
    C_rows : ndarray or None, shape (n, k)
        Lagrange constraint columns.

    Returns
    -------
    callable
        inner(B (n, m)) -> X (n, m).
    """
    nd = batches[0][0].shape[1] // batches[0][1].shape[1]
    pin_p = np.asarray(pin_dofs, np.int64)
    mask_n = np.ones(n_unique)
    mask_n[pin_p] = 0.0
    blocks_vpq = batch_node_blocks(batches, n_unique, nd)
    abs_rows_n = batch_abs_row_sums(batches, n_unique, nd)
    abs_rows_n[pin_p] = 1.0
    theta_d = jnp.asarray(cheb_shifts(abs_rows_n, blocks_vpq))
    Q_nk = None if C_rows is None else jnp.asarray(np.linalg.qr(np.asarray(C_rows, float))[0])
    jb = tuple((jnp.asarray(J), jnp.asarray(np.asarray(pc, np.int64))) for J, pc in batches)
    solve = partial(_ebe_solve, jb, jnp.asarray(mask_n), Q_nk, jnp.asarray(inverse_node_blocks(blocks_vpq)), theta_d,
                    n_unique=int(n_unique))

    def inner(B_nm):
        X_mn, k_m, res_m = solve(jnp.asarray(np.asarray(B_nm, float).T), rtol, int(max_iter))
        k_m, res_m = np.asarray(k_m), np.asarray(res_m)
        if np.any((k_m >= int(max_iter)) & (res_m > rtol)):
            cap_warning("cg_cheb", int(k_m.max()), float(res_m.max()), rtol)
        return np.asarray(X_mn).T
    return inner
