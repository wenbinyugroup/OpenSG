"""direct.py -- stiffness csr from the element tangents and a sparse direct solve, one factorization per system.
batches:        element tangents and their connectivity, [(J_euu (E, N*ndof, N*ndof), periodic_cells (E, N))]
n_unique:       number of fluctuation dofs ()
ndof:           dofs per node, 3 solid, 6 shell ()
pin_dofs:       pinned dofs, unit diagonal and no coupling (n_pin,)
upper:          keep only the upper triangle with every diagonal entry (PARDISO symmetric reads only that) (bool)
Ku:             upper triangle of the stiffness with every diagonal entry (n, n)
C:              scaled Lagrange constraint columns (n, k)
B:              right-hand side columns (n, m)
g:              right-hand side of the constraint rows (k, m)
scaled:         factor the KKT matrix of a shell SG scaled by _jacobi_kkt (bool)
K:              full stiffness csr, SuperLU (n, n)
"""
import os

import numpy as np
import scipy.sparse as sp

_RES_GUARD = 1e-8      # largest accepted residual of a direct solve, relative to |B|
_RES_FLOOR = 1e-12     # residual relative to |B| below which no refinement step runs
_N_REFINE = 4          # most refinement steps with the same factor
# PARDISO settings, 1-based iparm numbers: 1 own values, 2 METIS ordering, 10 pivot perturbation 1e-8,
# 11 symmetric scaling and 13 weighted matching (they pair each zero-diagonal Lagrange row with a dof of
# its column), 21 Bunch-Kaufman 1x1 and 2x2 pivots (the paired rows factor as one 2x2 pivot, with 1x1 pivots
# only nearly every Lagrange row is perturbed)
_IPARM = {1: 1, 2: 2, 10: 8, 11: 1, 13: 1, 21: 1}
# the KKT matrix of a shell SG, scaled by _jacobi_kkt: 1x1 pivots (2x2 pivots fail on it with or without the scaling,
# measured on the box, web, step box and IEA-22 SGs with wall links)
_IPARM_SCALED = {1: 1, 2: 2, 10: 8, 11: 1, 13: 1, 21: 0}
_NO_STIFFNESS = 1e-12  # a diagonal entry below this share of the largest is a dof without stiffness of its own
_PATTERNS = {}         # sparsity patterns of the meshes seen, at most _N_PATTERNS
_N_PATTERNS = 4


def _pattern(pcs, n_eds, n_unique, ndof, pin, upper):
    """csr pattern once per mesh.
    Out: indptr (n+1,), indices (nnz,) int32 (int64 past 2^31 entries), slot list (E_b*n_ed^2,) position of each
         element entry in the data array, -1 dropped, pin_slot (n_pin,) position of the pinned diagonals."""
    key = (n_unique, ndof, upper, pin.tobytes()) + tuple((pc.shape, hash(pc.tobytes())) for pc in pcs)
    if key in _PATTERNS:
        return _PATTERNS[key]
    pinned = np.zeros(n_unique, bool)
    pinned[pin] = True
    keys, keeps = [], []
    for pc, n_ed in zip(pcs, n_eds):
        dm = (pc[:, :, None] * ndof + np.arange(ndof)).reshape(len(pc), n_ed)
        r = np.repeat(dm, n_ed, axis=1).ravel()
        c = np.tile(dm, (1, n_ed)).ravel()
        keep = ~(pinned[r] | pinned[c])
        if upper:
            keep &= r <= c
        keys.append(r[keep] * np.int64(n_unique) + c[keep])
        keeps.append(keep)
    diag = np.arange(n_unique, dtype=np.int64) * (n_unique + 1)
    uniq, inv = np.unique(np.concatenate(keys + [diag]), return_inverse=True)
    rows, cols = uniq // n_unique, uniq % n_unique
    itype = np.int32 if len(uniq) < 2 ** 31 - 1 else np.int64
    indptr = np.zeros(n_unique + 1, itype)
    np.cumsum(np.bincount(rows, minlength=n_unique), out=indptr[1:])
    inv = inv.astype(np.int64)
    slots, at = [], 0
    for keep, k in zip(keeps, keys):
        s = np.full(keep.size, -1, np.int64)
        s[keep] = inv[at:at + len(k)]
        slots.append(s)
        at += len(k)
    pin_slot = inv[at:][pin]
    if len(_PATTERNS) >= _N_PATTERNS:
        _PATTERNS.pop(next(iter(_PATTERNS)))
    _PATTERNS[key] = (indptr, cols.astype(itype), slots, pin_slot)
    return _PATTERNS[key]


def assemble_csr(batches, n_unique, pin_dofs=(), ndof=3, upper=False):
    """In:  batches, n_unique, pin_dofs, ndof, upper
    Out: (n, n) csr of the stiffness, pinned rows and columns replaced by a unit diagonal,
         upper=True: its upper triangle with every diagonal entry stored."""
    pin = np.asarray(pin_dofs, np.int64).ravel()
    Js = [np.asarray(J) for J, _ in batches]
    pcs = [np.asarray(pc, np.int64) for _, pc in batches]
    indptr, indices, slots, pin_slot = _pattern(pcs, [J.shape[1] for J in Js], int(n_unique), int(ndof), pin,
                                                bool(upper))
    nnz = len(indices)
    data = np.zeros(nnz)
    for J, s in zip(Js, slots):
        keep = s >= 0
        data += np.bincount(s[keep], weights=J.reshape(-1)[keep], minlength=nnz)
    data[pin_slot] = 1.0
    return sp.csr_matrix((data, indices, indptr), shape=(n_unique, n_unique))


def sym_matvec(Ku, X):
    """Full product of the symmetric matrix stored as its upper triangle Ku, X (n, m)."""
    return Ku @ X + Ku.T @ X - Ku.diagonal()[:, None] * X


def _pardiso_solver(iparm=_IPARM):
    """A fresh symmetric indefinite PyPardisoSolver (mtype -2) with iparm, the mkl_rt path found by the first one is
    reused (pypardiso otherwise globs sys.prefix on every construction)."""
    from pypardiso import PyPardisoSolver
    slv = PyPardisoSolver(mtype=-2)
    for i, v in iparm.items():
        slv.set_iparm(i, v)
    if not os.environ.get("PYPARDISO_MKL_RT"):
        os.environ["PYPARDISO_MKL_RT"] = slv.libmkl._name
    return slv


class DirectFactor:
    """One PARDISO factorization of the symmetric matrix stored as its upper triangle Au, reused by every solve.
    Every solve is checked by its residual."""

    def __init__(self, Au, iparm=_IPARM):
        self.Au = Au.tocsr()
        self.slv = _pardiso_solver(iparm)

    def solve(self, B):
        """In:  B (n, m).  Out: X (n, m) with Au X = B."""
        B = np.asarray(B, float)
        # first call: analysis + factor + solve in one phase-13 call (the
        # pypardiso factorize() phase 12 is ~30x slower on small systems),
        # then mark the matrix factorized so later calls run phase 33 only
        X = np.asarray(self.slv.solve(self.Au, B)).reshape(B.shape)
        if self.slv.factorized_A is None or not self.slv._is_already_factorized(self.Au):
            self.slv.factorized_A = (self.slv._hash_csr_matrix(self.Au)
                                     if self.Au.nnz > self.slv.size_limit_storage else self.Au.copy())
        bn = np.linalg.norm(B)
        R = B - sym_matvec(self.Au, X)
        res = np.linalg.norm(R)
        # refinement with the same factor while each step at least halves the residual (a perturbed pivot
        # leaves a residual above _RES_FLOOR)
        for _ in range(_N_REFINE):
            if res <= _RES_FLOOR * bn:
                break
            Xn = X + np.asarray(self.slv.solve(self.Au, R)).reshape(B.shape)
            Rn = B - sym_matvec(self.Au, Xn)
            rn = np.linalg.norm(Rn)
            if rn > 0.5 * res:
                break
            X, R, res = Xn, Rn, rn
        if bn > 0.0 and res > _RES_GUARD * bn:
            raise RuntimeError("direct: residual %.1e of |B| above %.0e, the system is singular or badly posed"
                               % (res / bn, _RES_GUARD))
        return X

    def free(self):
        self.slv.free_memory(everything=True)


def kkt_upper(Ku, C):
    """In:  Ku (n, n) upper triangle with every diagonal entry, C (n, k) scaled constraint columns
    Out: (n+k, n+k) csr upper triangle of the KKT matrix [[K, C], [C^T, 0]] with every diagonal entry stored."""
    n, k = Ku.shape[0], C.shape[1]
    Kc, Cc = Ku.tocoo(), sp.csc_matrix(C).tocoo()
    return sp.csr_matrix((np.concatenate([Kc.data, Cc.data, np.zeros(k)]),
                          (np.concatenate([Kc.row, Cc.row, n + np.arange(k)]),
                           np.concatenate([Kc.col, Cc.col + n, n + np.arange(k)]))),
                         shape=(n + k, n + k))


def _jacobi_kkt(Ku, C):
    """Symmetric scaling of the KKT matrix: K by S = diag(|K_ii|)^-1/2 (dofs without stiffness of their own, the
    drilling rotations, by the largest K_ii), then each constraint column of S C to unit length.
    Out: Au (n+k, n+k) csr upper triangle of [[S K S, S C c], [c C^T S, 0]], S (n,), c (k,)."""
    d = np.abs(Ku.diagonal())
    S = 1.0 / np.sqrt(np.where(d > _NO_STIFFNESS * d.max(), d, d.max()))
    Cs = sp.diags(S) @ sp.csc_matrix(C)
    c = 1.0 / np.sqrt(np.asarray(Cs.multiply(Cs).sum(axis=0)).ravel())
    Kc = sp.coo_matrix(Ku)                               # keeps the stored zero diagonal entries
    Ks = sp.csr_matrix((Kc.data * S[Kc.row] * S[Kc.col], (Kc.row, Kc.col)), shape=Ku.shape)
    return kkt_upper(Ks, Cs @ sp.diags(c)), S, c


def make_direct(Ku, C=None, scaled=False):
    """In:  Ku (n, n) upper triangle, C (n, k) or None, scaled (shell SGs with Lagrange rows: rotation dofs whose
         stiffness is 1e-4 to 1e-9 of the translation stiffness, tied by unit rows) factor the KKT matrix scaled by
         _jacobi_kkt with _IPARM_SCALED (1x1 pivots), the only factorization
    Out: inner(B (n, m), g (k, m) or None) -> X (n, m) on ONE factorization, .free()."""
    n = Ku.shape[0]
    S = c = None
    if C is None:
        fac = DirectFactor(Ku)
    elif scaled:
        Au, S, c = _jacobi_kkt(Ku, C)
        fac = DirectFactor(Au, _IPARM_SCALED)
    else:
        fac = DirectFactor(kkt_upper(Ku, C))

    def inner(B, g=None):
        if C is None:
            return fac.solve(B)
        Ba = np.zeros((n + C.shape[1],) + B.shape[1:])
        Ba[:n] = B
        if g is not None:
            Ba[n:] = g
        if S is None:
            return fac.solve(Ba)[:n]
        Ba[:n] *= S.reshape((n,) + (1,) * (Ba.ndim - 1))
        Ba[n:] *= c.reshape((-1,) + (1,) * (Ba.ndim - 1))
        return S.reshape((n,) + (1,) * (Ba.ndim - 1)) * fac.solve(Ba)[:n]

    inner.free = fac.free
    return inner


def make_superlu(K, C=None):
    """SuperLU (scipy splu, partial pivoting) on the full matrix, for a Python without PARDISO.
    In:  K (n, n) full csr, C (n, k) or None.  Out: inner(B (n, m), g (k, m) or None) -> X (n, m), .free()."""
    from scipy.sparse.linalg import splu
    n = K.shape[0]
    A = sp.csc_matrix(K if C is None else sp.bmat([[K, sp.csc_matrix(C)], [sp.csc_matrix(C).T, None]]))
    lu = splu(A, permc_spec="COLAMD")

    def inner(B, g=None):
        Ba = np.zeros((A.shape[0],) + B.shape[1:])
        Ba[:n] = B
        if g is not None:
            Ba[n:] = g
        X = lu.solve(Ba)
        bn, res = np.linalg.norm(Ba), np.linalg.norm(Ba - A @ X)
        if bn > 0.0 and res > _RES_GUARD * bn:
            raise RuntimeError("superlu: residual %.1e of |B| above %.0e, the system is singular or badly posed"
                               % (res / bn, _RES_GUARD))
        return X[:n]

    inner.free = lambda: None
    return inner
