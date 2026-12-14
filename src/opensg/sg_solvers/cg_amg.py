"""cg_amg.py -- smoothed-aggregation AMG (pyamg setup) preconditioned CG in jax, fine level element by element on GPU.

A_pinned:       pinned SPD stiffness, csr (n, n)
B:              near-null space of the AMG setup, the rigid modes zero on the pinned dofs (n, r)
modes:          rigid modes (n, r)
pin:            pinned dofs (n_pin,)
rtol:           relative residual of each column (float)
max_iter:       iteration cap (int)
P_mat:          SPD matrix the preconditioner of the projected CG is built on, csr (n, n)
RHS:            right-hand side columns (n, m)
jb:             element batches on the device, cg_cheb.device_batches (tuple of (J_euu, periodic_cells))
CC:             local Lagrange rows C_l C_l^T / max|K| added to the fine operator, csr (n, n)
fine:           fine operator of the element-by-element route, ebe_level (dict), None = the assembled matrix
"""
import numpy as np

import jax
import jax.numpy as jnp
from scipy.sparse import diags

from .cg_cheb import cap_warning, chebyshev_shifts, chebyshev_steps, ebe_product

_CHEB_DEG = 3      # Chebyshev smoothing degree each side of the V-cycle
_CHEB_LO = 1/30.   # smoothing interval [rho/30, 1.1 rho] (pyamg default)
_CHEB_HI = 1.1
_MAX_COARSE = 200  # dense-inverse size of the coarsest level
_COL_BYTES = 4e9   # RHS-block transient budget of the batched CG
_SEED = 0          # numpy random seed of the setup (pyamg starts its spectral radius estimates from np.random)
# fine level element by element: None = on GPU only, True or False forces the route
EBE = None


def pyamg_available():
    """True when pyamg can be imported.

    Returns
    -------
    bool
    """
    try:
        import pyamg  # noqa: F401
    except ImportError:
        return False
    return True


def ebe_route():
    """True when the fine level runs element by element (EBE, or on GPU when EBE is None).

    Returns
    -------
    bool
    """
    return jax.default_backend() == "gpu" if EBE is None else bool(EBE)


def ebe_level(jb, n_unique, pin=(), CC=None):
    """Fine operator x -> K x + CC x element by element, pinned rows and columns as in the assembled matrix.

    Parameters
    ----------
    jb : tuple of tuple
        Element batches on the device.
    n_unique : int
        Number of fluctuation dofs n.
    pin : array_like of int, shape (n_pin,)
        Pinned dofs, identity rows and zero columns.
    CC : scipy.sparse.csr_matrix or None, shape (n, n)
        Local Lagrange rows.

    Returns
    -------
    dict
        "J": tuple of the element batches, "mask": jax.Array (n,) 0 on pin, "CC": csr_triplets of CC when CC has
        entries.
    """
    mask_n = np.ones(int(n_unique))
    mask_n[np.asarray(pin, np.int64)] = 0.0
    T = {"J": tuple(jb), "mask": jnp.asarray(mask_n)}
    if CC is not None and CC.nnz:
        T["CC"] = csr_triplets(CC)
    return T


def _require_pyamg():
    """Import pyamg.

    Returns
    -------
    module

    Raises
    ------
    ImportError
        When pyamg is not installed.
    """
    try:
        import pyamg
    except ImportError as e:
        raise ImportError("solver cg_amg needs pyamg: pip install pyamg"
                          ) from e
    return pyamg


def near_nullspace(modes, pin):
    """The rigid modes zero on the pinned dofs, unit columns, the columns the pin empties dropped.

    Parameters
    ----------
    modes : ndarray, shape (n, r)
    pin : array_like of int, shape (n_pin,)

    Returns
    -------
    ndarray, shape (n, r')
    """
    B_nr = np.array(modes, float)
    B_nr[np.asarray(pin, np.int64)] = 0.0
    norm_r = np.linalg.norm(B_nr, axis=0)
    keep_r = norm_r > 1e-8 * max(float(norm_r.max()), 1.0)
    return np.ascontiguousarray(B_nr[:, keep_r] / norm_r[keep_r])


def csr_triplets(A):
    """Sorted csr triplets of a sparse matrix as jax arrays.

    Parameters
    ----------
    A : scipy.sparse matrix, shape (n, n)

    Returns
    -------
    dict
        "d": values (nnz,), "c": column indices (nnz,) int64, "r": row indices (nnz,) int64.
    """
    A = A.tocsr()
    A.sort_indices()
    row_z = np.repeat(np.arange(A.shape[0], dtype=np.int64), np.diff(A.indptr))
    return {"d": jnp.asarray(A.data),
            "c": jnp.asarray(A.indices.astype(np.int64)),
            "r": jnp.asarray(row_z)}


def build_hierarchy(A_csr, B, fine=None):
    """pyamg smoothed-aggregation setup on the device, the numpy random state seeded with _SEED and restored.

    Parameters
    ----------
    A_csr : scipy.sparse.csr_matrix, shape (n, n)
        SPD matrix of the setup.
    B : ndarray, shape (n, r)
        Near-null space.
    fine : dict or None
        ebe_level operator that replaces the finest level matrix.

    Returns
    -------
    levels : tuple of dict
        Per level: "d", "c", "r" (or the fine operator keys), "Di" inverse diagonal, "th" Chebyshev shifts,
        "Pd", "Pc", "Pr" prolongation triplets.
    coarse : dict
        "Ainv": dense symmetric inverse of the coarsest level.
    """
    state = np.random.get_state()
    np.random.seed(_SEED)
    try:
        return _hierarchy(A_csr, B, fine)
    finally:
        np.random.set_state(state)


def _hierarchy(A_csr, B, fine):
    """The setup of build_hierarchy.

    Parameters
    ----------
    A_csr : scipy.sparse.csr_matrix, shape (n, n)
    B : ndarray, shape (n, r)
    fine : dict or None

    Returns
    -------
    tuple
        (levels, coarse) of build_hierarchy.
    """
    pyamg = _require_pyamg()
    from pyamg.util.linalg import approximate_spectral_radius
    ml = pyamg.smoothed_aggregation_solver(
        A_csr, B=B, max_coarse=_MAX_COARSE, smooth="energy", keep=False)
    levels = []
    for lv in ml.levels[:-1]:
        A = lv.A.tocsr()
        d = A.diagonal()
        rho = float(approximate_spectral_radius(diags(1.0 / d) @ A))
        ld = csr_triplets(A) if fine is None or levels else dict(fine)
        ld["Di"] = jnp.asarray(1.0 / d)
        ld["th"] = jnp.asarray(chebyshev_shifts(_CHEB_LO * rho, _CHEB_HI * rho, _CHEB_DEG))
        P = lv.P.tocsr()
        P.sort_indices()
        ld["Pd"] = jnp.asarray(P.data)
        ld["Pc"] = jnp.asarray(P.indices.astype(np.int64))
        ld["Pr"] = jnp.asarray(np.repeat(
            np.arange(P.shape[0], dtype=np.int64), np.diff(P.indptr)))
        levels.append(ld)
    Ainv = np.linalg.inv(ml.levels[-1].A.toarray())
    return tuple(levels), {"Ainv": jnp.asarray(0.5 * (Ainv + Ainv.T))}


def _spmv(T, x, n):
    """y = A x from csr triplets.

    Parameters
    ----------
    T : dict
        csr_triplets.
    x : array, shape (n,)
    n : int

    Returns
    -------
    array, shape (n,)
    """
    return jax.ops.segment_sum(T["d"] * x[T["c"]], T["r"],
                               num_segments=n, indices_are_sorted=True)


def _apply(T, x, n):
    """y = A x of a level: csr triplets, or the element-by-element fine operator of ebe_level.

    Parameters
    ----------
    T : dict
        Level operator.
    x : array, shape (n,)
    n : int

    Returns
    -------
    array, shape (n,)
    """
    if "d" in T:
        return _spmv(T, x, n)
    y = ebe_product(T["J"], T["mask"], n, x)
    return y + _spmv(T["CC"], x, n) if "CC" in T else y


def _smooth(lv, r, n, x=None):
    """Chebyshev smoothing of one level with the Jacobi preconditioner.

    Parameters
    ----------
    lv : dict
        Level of build_hierarchy.
    r : array, shape (n,)
        Right-hand side.
    n : int
    x : array or None, shape (n,)
        Start, None = zero.

    Returns
    -------
    array, shape (n,)
    """
    return chebyshev_steps(lambda v: _apply(lv, v, n), lambda v: lv["Di"] * v, lv["th"], r, x)


def _vcycle(levels, coarse, r0):
    """One symmetric V-cycle, an SPD preconditioner.

    Parameters
    ----------
    levels : tuple of dict
    coarse : dict
    r0 : array, shape (n,)

    Returns
    -------
    array, shape (n,)
    """
    ns = [lv["Di"].shape[0] for lv in levels] + [coarse["Ainv"].shape[0]]
    xs, rs = [], []
    r = r0
    for i, lv in enumerate(levels):
        x = _smooth(lv, r, ns[i])
        res = r - _apply(lv, x, ns[i])
        xs.append(x)
        rs.append(r)
        r = jax.ops.segment_sum(lv["Pd"] * res[lv["Pr"]], lv["Pc"],
                                num_segments=ns[i + 1])
    x = coarse["Ainv"] @ r
    for i in range(len(levels) - 1, -1, -1):
        lv = levels[i]
        xf = xs[i] + jax.ops.segment_sum(
            lv["Pd"] * x[lv["Pc"]], lv["Pr"], num_segments=ns[i],
            indices_are_sorted=True)
        x = _smooth(lv, rs[i], ns[i], xf)
    return x


def _pcg(levels, coarse, fine, b, rtol, kcap):
    """V-cycle preconditioned CG of one column from x0 = 0, the last iterate after kcap iterations.

    Parameters
    ----------
    levels, coarse : tuple of dict, dict
        Hierarchy of build_hierarchy.
    fine : dict
        Fine operator.
    b : array, shape (n,)
    rtol : float
    kcap : int

    Returns
    -------
    x : array, shape (n,)
        Last iterate.
    k : array of int, shape ()
        Iterations run.
    res_rel : array, shape ()
        Relative residual reached.
    """
    n = b.shape[0]
    normb = jnp.linalg.norm(b)
    normb_safe = jnp.where(normb > 0, normb, 1.0)
    tolb = rtol * normb_safe
    z0 = _vcycle(levels, coarse, b)
    s = (jnp.zeros_like(b), b, z0, z0, b @ z0, jnp.zeros((), jnp.int64))

    def cond(st):
        return (jnp.linalg.norm(st[1]) > tolb) & (st[5] < kcap)

    def body(st):
        x, r, z, p, rz, k = st
        Ap = _apply(fine, p, n)
        alpha = rz / (p @ Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        z = _vcycle(levels, coarse, r)
        rz2 = r @ z
        return (x, r, z, z + (rz2 / rz) * p, rz2, k + 1)

    st = jax.lax.while_loop(cond, body, s)
    return st[0], st[5], jnp.linalg.norm(st[1]) / normb_safe


@jax.jit
def _pcg_block(levels, coarse, fine, B_nm, rtol, kcap):
    """_pcg of every column.

    Parameters
    ----------
    levels, coarse, fine : hierarchy and fine operator
    B_nm : array, shape (n, m)
    rtol : float
    kcap : int

    Returns
    -------
    tuple
        X (n, m), iterations (m,), relative residuals (m,).
    """
    return jax.vmap(lambda b: _pcg(levels, coarse, fine, b, rtol, kcap),
                    in_axes=1, out_axes=(1, 0, 0))(B_nm)


def solve_columns(levels, coarse, fine, RHS, rtol, maxiter):
    """CG of every column in blocks of at most _COL_BYTES, one warning line when a column stops at the cap.

    Parameters
    ----------
    levels, coarse : tuple of dict, dict
        Hierarchy of build_hierarchy.
    fine : dict
        Fine operator, csr_triplets or ebe_level.
    RHS : ndarray, shape (n, m)
    rtol : float
    maxiter : int

    Returns
    -------
    ndarray, shape (n, m)
    """
    n, m = RHS.shape
    per_col = fine["d"].shape[0] if "d" in fine else sum(J.shape[0] * J.shape[1] for J, _ in fine["J"])
    bs = max(1, min(m, int(_COL_BYTES / (8 * per_col + 1))))
    X_nm = np.zeros_like(RHS)
    k_max, res_max = 0, 0.0
    for j0 in range(0, m, bs):
        X_blk, k_b, res_b = _pcg_block(levels, coarse, fine, jnp.asarray(RHS[:, j0:j0 + bs]), rtol, maxiter)
        X_nm[:, j0:j0 + bs] = np.asarray(X_blk)
        k_b, res_b = np.asarray(k_b), np.asarray(res_b)
        miss = (k_b >= maxiter) & (res_b > rtol)
        if miss.any():
            k_max, res_max = max(k_max, int(k_b.max())), max(res_max, float(res_b[miss].max()))
    if k_max:
        cap_warning("cg_amg", k_max, res_max, rtol)
    return X_nm


@jax.jit
def _vcycle_columns(levels, coarse, R_nm):
    """One V-cycle of every column.

    Parameters
    ----------
    levels, coarse : tuple of dict, dict
    R_nm : array, shape (n, m)

    Returns
    -------
    array, shape (n, m)
    """
    return jax.vmap(lambda r: _vcycle(levels, coarse, r), in_axes=1, out_axes=1)(R_nm)


def amg_precond(P_mat, B, fine=None):
    """AMG preconditioner of the projected CG, one V-cycle per column.

    Parameters
    ----------
    P_mat : scipy.sparse.csr_matrix, shape (n, n)
        SPD matrix the hierarchy is built on.
    B : ndarray, shape (n, r)
        Near-null space.
    fine : dict or None
        P_mat element by element (ebe_level).

    Returns
    -------
    callable
        M(R (n, k)) -> ndarray (n, k).
    """
    levels, coarse = build_hierarchy(P_mat, B, fine)

    def M(R_nm):
        return np.asarray(_vcycle_columns(levels, coarse, jnp.asarray(R_nm)))
    return M


def make_cg_amg(A_pinned, B, rtol, max_iter, fine=None):
    """AMG preconditioned CG solver of the pinned system on one hierarchy.

    Parameters
    ----------
    A_pinned : scipy.sparse.csr_matrix, shape (n, n)
        Pinned SPD stiffness.
    B : ndarray, shape (n, r)
        Near-null space.
    rtol : float
    max_iter : int
    fine : dict or None
        A_pinned element by element (ebe_level).

    Returns
    -------
    callable
        inner(RHS (n, k)) -> ndarray (n, k).
    """
    levels, coarse = build_hierarchy(A_pinned, B, fine)
    if fine is None:
        fine = csr_triplets(A_pinned)      # the true operator (any level count)

    def inner(RHS):
        return solve_columns(levels, coarse, fine, np.asarray(RHS, float), rtol, max_iter)
    return inner
