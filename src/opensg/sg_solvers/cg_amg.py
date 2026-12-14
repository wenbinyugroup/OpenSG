"""cg_amg.py -- smoothed-aggregation AMG (pyamg setup) preconditioned CG in jax, fine level element by element on GPU.
A_pinned:       pinned SPD csr (n, n)
B:              coarse hints of the AMG setup (the rigid modes), not a constraint (n, m)
modes:          rigid modes, translations and the rotations the model allows (n, r)
pin:            pinned dofs, zero in the coarse hints (n_pin,)
rtol:           relative residual of each column ()
max_iter:       iteration cap ()
P_mat:          SPD matrix the preconditioner of the projected CG is built on (n, n)
RHS:            right-hand side columns (n, m)
jb:             element batches on the device, cg_cheb.device_batches (tuple of (J_euu, periodic_cells))
CC:             local Lagrange rows C_l C_l^T / max|K| added to the fine operator, csr (n, n)
fine:           fine operator of the element-by-element route, ebe_level (dict), None = the assembled matrix
"""
import numpy as np

import jax
import jax.numpy as jnp
from scipy.sparse import diags

from .cg_cheb import chebyshev_shifts, chebyshev_steps, ebe_product

_CHEB_DEG = 3      # Chebyshev smoothing degree each side of the V-cycle
_CHEB_LO = 1/30.   # smoothing interval [rho/30, 1.1 rho] (pyamg default)
_CHEB_HI = 1.1
_MAX_COARSE = 200  # dense-inverse size of the coarsest level
_COL_BYTES = 4e9   # RHS-block transient budget of the batched CG
_SEED = 0          # numpy random seed of the setup (pyamg starts its spectral radius estimates from np.random)
# fine level element by element: None = on GPU only (jax.default_backend() == "gpu"), True or False forces the route
EBE = None


def ebe_route():
    """True when the fine level runs element by element (EBE, or on GPU when EBE is None)."""
    return jax.default_backend() == "gpu" if EBE is None else bool(EBE)


def ebe_level(jb, n_unique, pin=(), CC=None):
    """In:  jb, n_unique, pin dofs with an identity row and a zero column, CC or None
    Out: fine operator {J element batches, mask (n,) 0 on pin, CC triplets}: x -> K x element by element (the
         product of cg_cheb), pinned rows and columns as in the assembled matrix, plus CC x."""
    mask = np.ones(int(n_unique))
    mask[np.asarray(pin, np.int64)] = 0.0
    T = {"J": tuple(jb), "mask": jnp.asarray(mask)}
    if CC is not None and CC.nnz:
        T["CC"] = csr_triplets(CC)
    return T


def _require_pyamg():
    try:
        import pyamg
    except ImportError as e:
        raise ImportError("solver cg_amg needs pyamg: pip install pyamg"
                          ) from e
    return pyamg


def near_nullspace(modes, pin):
    """In:  modes (n, r) rigid modes, pin (n_pin,) pinned dofs
    Out: (n, r') the modes zero on pin, unit columns, columns the pin empties dropped."""
    B = np.array(modes, float)
    B[np.asarray(pin, np.int64)] = 0.0
    nrm = np.linalg.norm(B, axis=0)
    keep = nrm > 1e-8 * max(float(nrm.max()), 1.0)
    return np.ascontiguousarray(B[:, keep] / nrm[keep])


def csr_triplets(A):
    """Sorted csr triplets {d, c, r} as jnp arrays."""
    A = A.tocsr()
    A.sort_indices()
    r = np.repeat(np.arange(A.shape[0], dtype=np.int64), np.diff(A.indptr))
    return {"d": jnp.asarray(A.data),
            "c": jnp.asarray(A.indices.astype(np.int64)),
            "r": jnp.asarray(r)}


def build_hierarchy(A_csr, B, fine=None):
    """pyamg SA setup (energy-minimized prolongation) -> device levels {d, c, r, Di, th, Pd,
    Pc, Pr} and the dense symmetric coarsest inverse. fine given: the finest level keeps no matrix, its products run
    element by element (fine replaces d, c, r), its diagonal, Chebyshev shifts and prolongation come from A_csr.
    The numpy random state is seeded with _SEED for the setup and restored after it, so the same SG gives the same
    hierarchy and the same law bit for bit."""
    state = np.random.get_state()
    np.random.seed(_SEED)
    try:
        return _hierarchy(A_csr, B, fine)
    finally:
        np.random.set_state(state)


def _hierarchy(A_csr, B, fine):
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
    return jax.ops.segment_sum(T["d"] * x[T["c"]], T["r"],
                               num_segments=n, indices_are_sorted=True)


def _apply(T, x, n):
    """y = A x of a level: csr triplets, or the element-by-element fine operator of ebe_level."""
    if "d" in T:
        return _spmv(T, x, n)
    y = ebe_product(T["J"], T["mask"], n, x)
    return y + _spmv(T["CC"], x, n) if "CC" in T else y


def _smooth(lv, r, n, x=None):
    """Chebyshev smoothing of level lv on r with the diagonal (Jacobi) preconditioner, from x (None = zero)."""
    return chebyshev_steps(lambda v: _apply(lv, v, n), lambda v: lv["Di"] * v, lv["th"], r, x)


def _vcycle(levels, coarse, r0):
    """One symmetric V-cycle (an SPD preconditioner)."""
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
    """In:  b (n,) one column, rtol, kcap iteration cap
    Out: x (n,) V-cycle preconditioned CG from x0 = 0, the last iterate after kcap iterations."""
    n = b.shape[0]
    normb = jnp.linalg.norm(b)
    tolb = rtol * jnp.where(normb > 0, normb, 1.0)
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

    return jax.lax.while_loop(cond, body, s)[0]


@jax.jit
def _pcg_block(levels, coarse, fine, Bcols, rtol, kcap):
    return jax.vmap(lambda b: _pcg(levels, coarse, fine, b, rtol, kcap),
                    in_axes=1, out_axes=1)(Bcols)


def solve_columns(levels, coarse, fine, RHS, rtol, maxiter):
    """In:  levels, coarse hierarchy of build_hierarchy, fine csr_triplets of the operator, RHS (n, m), rtol, maxiter
    Out: X (n, m), the columns in blocks of at most _COL_BYTES."""
    n, m = RHS.shape
    per_col = fine["d"].shape[0] if "d" in fine else sum(J.shape[0] * J.shape[1] for J, _ in fine["J"])
    bs = max(1, min(m, int(_COL_BYTES / (8 * per_col + 1))))
    X = np.zeros_like(RHS)
    for j0 in range(0, m, bs):
        X[:, j0:j0 + bs] = np.asarray(_pcg_block(levels, coarse, fine, jnp.asarray(RHS[:, j0:j0 + bs]), rtol,
                                                 maxiter))
    return X


@jax.jit
def _vcycle_columns(levels, coarse, R):
    return jax.vmap(lambda r: _vcycle(levels, coarse, r), in_axes=1, out_axes=1)(R)


def amg_precond(P_mat, B, fine=None):
    """In:  P_mat (n, n) SPD csr the hierarchy is built on, B coarse hints (n, m), fine (= P_mat element by element)
    Out: M(R (n, k)) -> (n, k) one V-cycle per column."""
    levels, coarse = build_hierarchy(P_mat, B, fine)

    def M(R):
        return np.asarray(_vcycle_columns(levels, coarse, jnp.asarray(R)))
    return M


def make_cg_amg(A_pinned, B, rtol, max_iter, fine=None):
    """In:  A_pinned (n, n) pinned SPD csr, B coarse hints (n, m), rtol, max_iter, fine (= A_pinned element by element)
    Out: inner(RHS (n, k)) -> X (n, k) on ONE hierarchy."""
    levels, coarse = build_hierarchy(A_pinned, B, fine)
    if fine is None:
        fine = csr_triplets(A_pinned)      # the true operator (any level count)

    def inner(RHS):
        return solve_columns(levels, coarse, fine, np.asarray(RHS, float), rtol, max_iter)
    return inner
