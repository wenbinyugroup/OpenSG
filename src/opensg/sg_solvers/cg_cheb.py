"""cg_cheb.py -- block-Jacobi + Chebyshev preconditioned CG, matrix-free on the element tangents, the Chebyshev step
cg_amg uses too, and the element-by-element product of the cg_amg fine level.
batches:        element tangents and their connectivity, [(J_euu (E, N*nd, N*nd), periodic_cells (E, N))]
J_euu:          element tangents of one batch, nd dofs per node read from the shape (E, N*nd, N*nd)
periodic_cells: element connectivity on the periodic nodes (E, N)
n_unique:       number of fluctuation dofs ()
ndof:           dofs per node nd ()
pin_dofs:       Dirichlet dofs (aperiodic boundary), identity rows of the operator (n_pin,)
C_rows:         Lagrange constraint columns, CG on P K P + (I - P), P = I - Q Q^T, Q orthonormal columns of C_rows (n, k)
rtol:           relative residual of each column ()
max_iter:       iteration cap, the last iterate is returned when it is reached ()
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


# ------------------------------------------------------------ shared by the iterative solvers
def batch_node_blocks(batches, n_unique, nd):
    """(n/nd, nd, nd) node-diagonal blocks summed from the element tangents of every batch."""
    n_nodes = n_unique // nd
    blocks = np.zeros((n_nodes, nd, nd))
    for J, pc in batches:
        N = pc.shape[1]
        bl = np.einsum("enpnq->enpq", np.asarray(J).reshape(-1, N, nd, N, nd))
        nodes = np.asarray(pc, np.int64).ravel()
        for p in range(nd):
            for q in range(nd):
                blocks[:, p, q] += np.bincount(nodes, weights=bl[:, :, p, q].ravel(), minlength=n_nodes)
    return blocks


def batch_abs_row_sums(batches, n_unique, nd):
    """(n,) sum over the elements of the row sums of |J_euu|, one scatter per batch: at least the row sums of |K|."""
    r = np.zeros(n_unique)
    for J, pc in batches:
        dofs = (np.asarray(pc, np.int64)[:, :, None] * nd + np.arange(nd)).ravel()
        r += np.bincount(dofs, weights=np.abs(np.asarray(J)).sum(axis=2).ravel(), minlength=n_unique)
    return r


def inverse_node_blocks(blocks):
    """(nodes, nd, nd) inverses of the node blocks, _BLOCK_SHIFT added to their diagonal."""
    return np.linalg.inv(blocks + _BLOCK_SHIFT * np.eye(blocks.shape[-1])[None])


def block_jacobi(inv_blocks, X):
    """X (n,) or (n, h) -> the node blocks of inv_blocks applied node by node, same shape."""
    nd = inv_blocks.shape[-1]
    return (inv_blocks @ X.reshape(X.shape[0] // nd, nd, -1)).reshape(X.shape)


def chebyshev_shifts(lo, hi, degree):
    """(degree,) the Chebyshev points of [lo, hi], the inverse step lengths of chebyshev_steps."""
    i = np.arange(1, degree + 1)
    return 0.5 * (hi + lo) + 0.5 * (hi - lo) * np.cos(np.pi * (2 * i - 1) / (2 * degree))


def chebyshev_steps(A_op, M_op, theta, b, x=None):
    """In:  A_op, M_op, theta shifts of chebyshev_shifts, b right-hand side, x start (None = zero)
    Out: x after one Richardson step x + M_op(b - A_op(x)) / th for every shift th."""
    if x is None:
        x, theta = M_op(b) / theta[0], theta[1:]
    for th in theta:
        x = x + M_op(b - A_op(x)) / th
    return x


def cheb_shifts(abs_rows, blocks):
    """In:  abs_rows (n,) row sums of |A| (1 on an identity row), blocks (nodes, nd, nd) node blocks of the preconditioner
    Out: the shifts of the cg_cheb preconditioner on [_CHEB_LOW hi, hi], hi the Gershgorin estimate of
         the largest eigenvalue: the largest row sum of |A| divided by its diagonal entry, at least 1."""
    hi = max(float((abs_rows / np.einsum("npp->np", blocks).ravel()).max()), 1.0)
    return chebyshev_shifts(_CHEB_LOW * hi, hi, _CHEB_DEGREE)


# ------------------------------------------------------------ the CG loop
def _vdotH(x, y):
    return jnp.vdot(x, y, precision=_CG_PREC)


def _cg(A_op, M_op, b, tol, kcap):
    """In:  A_op, M_op (n,) -> (n,), b (n,), tol, kcap iteration cap
    Out: x (n,) PCG from x0 = 0, stops at <r, r> <= tol^2 <b, b> or after kcap iterations."""
    x0 = jnp.zeros_like(b)
    r0 = b - A_op(x0)
    z0 = M_op(r0)
    atol2 = jnp.maximum(jnp.square(tol) * _vdotH(b, b), 0.0)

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
    return s[0]


def _cheb_cg(A_op, M_blk, theta, Bcols, tol, kcap):
    """Out: X (m, n) CG of every column (rows of Bcols) with the Chebyshev preconditioner."""
    M_op = partial(chebyshev_steps, A_op, M_blk, theta)
    return jax.vmap(lambda b: _cg(A_op, M_op, b, tol, kcap))(Bcols)


# ------------------------------------------------------------ EBE form
def ebe_product(batches, mask, n_unique, z):
    """In:  batches tuple of (J_euu, periodic_cells), mask (n,) 0 on the pinned dofs, n_unique, z (n,)
    Out: (n,) y = K z summed over the batches through the periodic gather and scatter, the pinned dofs as identity
         rows."""
    f = jnp.zeros_like(z)
    for J_euu, periodic_cells in batches:
        nd = J_euu.shape[1] // periodic_cells.shape[1]     # dofs per node
        z_enu = transform_global_unraveled_to_element_node(periodic_cells, z * mask, U=nd)
        _, N, U = z_enu.shape
        f_loc = jnp.einsum('eij,ej->ei', J_euu, z_enu.reshape(-1, N * U))
        f = f + transform_element_node_to_global_unraveled_sum(
            periodic_cells=periodic_cells, v_en=f_loc.reshape(-1, N, U), num_nodes=n_unique // U)
    return jnp.where(mask > 0, f, z)


def device_batches(batches):
    """The element batches as jax arrays, one device copy shared by every product built on it."""
    return tuple((jnp.asarray(J), jnp.asarray(pc, jnp.int64)) for J, pc in batches)


@partial(jax.jit, static_argnames=["n_unique"])
def _ebe_columns(batches, mask, Z, n_unique):
    return jax.vmap(lambda z: ebe_product(batches, mask, n_unique, z), in_axes=1, out_axes=1)(Z)


def ebe_matmul(batches, n_unique):
    """In:  batches (host or device_batches), n_unique
    Out: K_mv(X (n, m)) -> (n, m) host array K X, element by element, no pinned dof."""
    jb = device_batches(batches)
    mask = jnp.ones(int(n_unique))

    def K_mv(X):
        return np.asarray(_ebe_columns(jb, mask, jnp.asarray(X), n_unique=int(n_unique)))
    return K_mv


def _proj(Q, x):
    """x - Q Q^T x, Q orthonormal columns of the constraint rows."""
    return x - Q @ (Q.T @ x)


@partial(jax.jit, static_argnames=["n_unique"])
def _ebe_solve(batches, mask, Q, inv_blocks, theta, Bcols, tol, kcap, n_unique):
    """ONE program: vmapped CG of every column (rows of Bcols), projected on Q^T X = 0 when Q is given: CG on
    P K P + (I - P), preconditioner P S P + (I - P), S the Chebyshev steps on K itself (symmetric positive, so the
    projection is applied twice per CG iteration and not inside every Chebyshev step)."""
    K_op = partial(ebe_product, batches, mask, n_unique)
    M_blk = partial(block_jacobi, inv_blocks)
    if Q is None:
        return _cheb_cg(K_op, M_blk, theta, Bcols, tol, kcap)
    proj = partial(_proj, Q)
    S = partial(chebyshev_steps, K_op, M_blk, theta)

    def A_op(x):
        px = proj(x)
        return proj(K_op(px)) + (x - px)

    def M_op(x):
        px = proj(x)
        return proj(S(px)) + (x - px)

    X = jax.vmap(lambda b: _cg(A_op, M_op, b, tol, kcap))(jax.vmap(proj)(Bcols))
    return jax.vmap(proj)(X)


def make_cg_cheb(batches, n_unique, pin_dofs, rtol, max_iter, C_rows=None):
    """In:  batches, n_unique, pin_dofs, rtol, max_iter, C_rows (see the header, None = no rows)
    Out: inner(B (n, m)) -> X (n, m), matrix-free on the element tangents of every batch, projected on the rows."""
    nd = batches[0][0].shape[1] // batches[0][1].shape[1]
    pin = np.asarray(pin_dofs, np.int64)
    mask = np.ones(n_unique)
    mask[pin] = 0.0
    blocks = batch_node_blocks(batches, n_unique, nd)
    abs_rows = batch_abs_row_sums(batches, n_unique, nd)
    abs_rows[pin] = 1.0
    theta = jnp.asarray(cheb_shifts(abs_rows, blocks))
    Q = None if C_rows is None else jnp.asarray(np.linalg.qr(np.asarray(C_rows, float))[0])
    jb = tuple((jnp.asarray(J), jnp.asarray(np.asarray(pc, np.int64))) for J, pc in batches)
    solve = partial(_ebe_solve, jb, jnp.asarray(mask), Q, jnp.asarray(inverse_node_blocks(blocks)), theta,
                    n_unique=int(n_unique))

    def inner(B):
        return np.asarray(solve(jnp.asarray(np.asarray(B, float).T), rtol, int(max_iter))).T
    return inner
