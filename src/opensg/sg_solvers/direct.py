"""direct.py -- stiffness csr from the element tangents and a sparse direct solve, one factorization per system.

batches:        element batches, [(J_euu (E, N*ndof, N*ndof), periodic_cells (E, N))]
n_unique:       number of fluctuation dofs (int)
pin_dofs:       pinned dofs, unit diagonal and no coupling (n_pin,)
ndof:           dofs per node, 3 solid, 6 shell (int)
upper:          keep only the upper triangle with every diagonal entry (bool)
Ku:             upper triangle of the stiffness with every diagonal entry, csr (n, n)
K:              full stiffness, csr (n, n)
C:              scaled Lagrange constraint columns (n, k)
scaled:         factor the KKT matrix of a shell SG scaled by _jacobi_kkt (bool)
B:              right-hand side columns (n, m)
g:              right-hand side of the constraint rows (k, m)
"""
import os

import numpy as np
import scipy.sparse as sp
from opensg.sg_errors import SolverError

_RES_GUARD = 1e-8      # largest accepted residual of a direct solve, relative to |B|
_RES_FLOOR = 1e-12     # residual relative to |B| below which no refinement step runs
_N_REFINE = 4          # most refinement steps with the same factor
# PARDISO iparm (1-based): own values, METIS ordering, pivot perturbation 1e-8, scaling and matching, 2x2 pivots
_IPARM = {1: 1, 2: 2, 10: 8, 11: 1, 13: 1, 21: 1}
# the scaled KKT matrix of a shell SG: 1x1 pivots
_IPARM_SCALED = {1: 1, 2: 2, 10: 8, 11: 1, 13: 1, 21: 0}
_NO_STIFFNESS = 1e-12  # a diagonal entry below this share of the largest is a dof without stiffness of its own
_PATTERNS = {}         # sparsity patterns of the meshes seen, at most _N_PATTERNS
_N_PATTERNS = 4


def pardiso_available():
    """True when pypardiso can be imported.

    Returns
    -------
    bool
    """
    try:
        import pypardiso  # noqa: F401
    except ImportError:
        return False
    return True


def _pattern(pcs, n_eds, n_unique, ndof, pin_p, upper):
    """csr pattern of the stiffness, built once per mesh and kept in _PATTERNS.

    Parameters
    ----------
    pcs : list of ndarray of int, each shape (E_b, N_b)
        periodic_cells of each batch.
    n_eds : list of int
        Element dofs N_b*ndof of each batch.
    n_unique : int
        Number of fluctuation dofs n.
    ndof : int
        Dofs per node.
    pin_p : ndarray of int, shape (n_pin,)
        Pinned dofs.
    upper : bool
        Upper triangle only.

    Returns
    -------
    indptr : ndarray of int, shape (n + 1,)
        csr row pointer, int32 (int64 past 2^31 entries).
    indices : ndarray of int, shape (nnz,)
        csr column indices.
    slots : list of ndarray of int, each shape (E_b*n_ed^2,)
        Position of each element entry in the data array, -1 for a dropped entry.
    pin_slot : ndarray of int, shape (n_pin,)
        Position of the pinned diagonal entries.
    """
    key = (n_unique, ndof, upper, pin_p.tobytes()) + tuple((pc.shape, hash(pc.tobytes())) for pc in pcs)
    if key in _PATTERNS:
        return _PATTERNS[key]
    pinned_n = np.zeros(n_unique, bool)
    pinned_n[pin_p] = True
    keys, keeps = [], []
    for pc, n_ed in zip(pcs, n_eds):
        dof_ed = (pc[:, :, None] * ndof + np.arange(ndof)).reshape(len(pc), n_ed)
        row_z = np.repeat(dof_ed, n_ed, axis=1).ravel()
        col_z = np.tile(dof_ed, (1, n_ed)).ravel()
        keep_z = ~(pinned_n[row_z] | pinned_n[col_z])
        if upper:
            keep_z &= row_z <= col_z
        keys.append(row_z[keep_z] * np.int64(n_unique) + col_z[keep_z])
        keeps.append(keep_z)
    diag_n = np.arange(n_unique, dtype=np.int64) * (n_unique + 1)
    uniq, inv = np.unique(np.concatenate(keys + [diag_n]), return_inverse=True)
    rows, cols = uniq // n_unique, uniq % n_unique
    itype = np.int32 if len(uniq) < 2 ** 31 - 1 else np.int64
    indptr = np.zeros(n_unique + 1, itype)
    np.cumsum(np.bincount(rows, minlength=n_unique), out=indptr[1:])
    inv = inv.astype(np.int64)
    slots, at = [], 0
    for keep_z, k in zip(keeps, keys):
        slot_z = np.full(keep_z.size, -1, np.int64)
        slot_z[keep_z] = inv[at:at + len(k)]
        slots.append(slot_z)
        at += len(k)
    pin_slot = inv[at:][pin_p]
    if len(_PATTERNS) >= _N_PATTERNS:
        _PATTERNS.pop(next(iter(_PATTERNS)))
    _PATTERNS[key] = (indptr, cols.astype(itype), slots, pin_slot)
    return _PATTERNS[key]


def assemble_csr(batches, n_unique, pin_dofs=(), ndof=3, upper=False):
    """Stiffness csr summed from the element tangents, pinned rows and columns replaced by a unit diagonal.

    Parameters
    ----------
    batches : list of tuple
        (J_euu (E, N*ndof, N*ndof), periodic_cells (E, N)) of each element batch.
    n_unique : int
        Number of fluctuation dofs n.
    pin_dofs : array_like of int, shape (n_pin,)
        Pinned dofs.
    ndof : int
        Dofs per node.
    upper : bool
        Store only the upper triangle with every diagonal entry.

    Returns
    -------
    scipy.sparse.csr_matrix, shape (n, n)
    """
    pin_p = np.asarray(pin_dofs, np.int64).ravel()
    Js = [np.asarray(J) for J, _ in batches]
    pcs = [np.asarray(pc, np.int64) for _, pc in batches]
    indptr, indices, slots, pin_slot = _pattern(pcs, [J.shape[1] for J in Js], int(n_unique), int(ndof), pin_p,
                                                bool(upper))
    nnz = len(indices)
    data_z = np.zeros(nnz)
    for J, slot_z in zip(Js, slots):
        keep_z = slot_z >= 0
        data_z += np.bincount(slot_z[keep_z], weights=J.reshape(-1)[keep_z], minlength=nnz)
    data_z[pin_slot] = 1.0
    return sp.csr_matrix((data_z, indices, indptr), shape=(n_unique, n_unique))


def sym_matvec(Ku, X_nm):
    """Product of the symmetric matrix stored as its upper triangle with X.

    Parameters
    ----------
    Ku : scipy.sparse.csr_matrix, shape (n, n)
        Upper triangle with every diagonal entry.
    X_nm : ndarray, shape (n, m)

    Returns
    -------
    ndarray, shape (n, m)
    """
    return Ku @ X_nm + Ku.T @ X_nm - Ku.diagonal()[:, None] * X_nm


def _pardiso_solver(iparm=_IPARM):
    """A fresh symmetric indefinite PyPardisoSolver (mtype -2), the mkl_rt path of the first one reused.

    Parameters
    ----------
    iparm : dict
        PARDISO iparm values by 1-based number.

    Returns
    -------
    pypardiso.PyPardisoSolver
    """
    from pypardiso import PyPardisoSolver
    slv = PyPardisoSolver(mtype=-2)
    for i, v in iparm.items():
        slv.set_iparm(i, v)
    if not os.environ.get("PYPARDISO_MKL_RT"):
        os.environ["PYPARDISO_MKL_RT"] = slv.libmkl._name
    return slv


class DirectFactor:
    """One PARDISO factorization of a symmetric matrix, reused by every solve, each solve checked by its residual.

    Parameters
    ----------
    Au : scipy.sparse matrix, shape (n, n)
        Upper triangle with every diagonal entry.
    iparm : dict
        PARDISO iparm values by 1-based number.
    """

    def __init__(self, Au, iparm=_IPARM):
        self.Au = Au.tocsr()
        self.slv = _pardiso_solver(iparm)

    def solve(self, B):
        """Solve Au X = B with residual refinement on the same factor.

        Parameters
        ----------
        B : ndarray, shape (n, m)

        Returns
        -------
        ndarray, shape (n, m)

        Raises
        ------
        SolverError
            When the residual stays above _RES_GUARD of ``|B|``.
        """
        B_nm = np.asarray(B, float)
        # first call: analysis + factor + solve in one phase-13 call, later calls run phase 33 only
        X_nm = np.asarray(self.slv.solve(self.Au, B_nm)).reshape(B_nm.shape)
        if self.slv.factorized_A is None or not self.slv._is_already_factorized(self.Au):
            self.slv.factorized_A = (self.slv._hash_csr_matrix(self.Au)
                                     if self.Au.nnz > self.slv.size_limit_storage else self.Au.copy())
        bnorm = np.linalg.norm(B_nm)
        R_nm = B_nm - sym_matvec(self.Au, X_nm)
        res = np.linalg.norm(R_nm)
        # refinement while each step at least halves the residual
        for _ in range(_N_REFINE):
            if res <= _RES_FLOOR * bnorm:
                break
            Xn_nm = X_nm + np.asarray(self.slv.solve(self.Au, R_nm)).reshape(B_nm.shape)
            Rn_nm = B_nm - sym_matvec(self.Au, Xn_nm)
            rnorm = np.linalg.norm(Rn_nm)
            if rnorm > 0.5 * res:
                break
            X_nm, R_nm, res = Xn_nm, Rn_nm, rnorm
        if bnorm > 0.0 and res > _RES_GUARD * bnorm:
            raise SolverError("direct: residual %.1e of |B| above %.0e, the system is singular or badly posed:"
                              " look for a part of the mesh that is free or disconnected"
                              % (res / bnorm, _RES_GUARD))
        return X_nm

    def free(self):
        """Release the PARDISO memory."""
        self.slv.free_memory(everything=True)


def kkt_upper(Ku, C):
    """Upper triangle of the KKT matrix [[K, C], [C^T, 0]] with every diagonal entry stored.

    Parameters
    ----------
    Ku : scipy.sparse matrix, shape (n, n)
        Upper triangle of K with every diagonal entry.
    C : array or sparse matrix, shape (n, k)
        Scaled constraint columns.

    Returns
    -------
    scipy.sparse.csr_matrix, shape (n + k, n + k)
    """
    n, k = Ku.shape[0], C.shape[1]
    Kc, Cc = Ku.tocoo(), sp.csc_matrix(C).tocoo()
    return sp.csr_matrix((np.concatenate([Kc.data, Cc.data, np.zeros(k)]),
                          (np.concatenate([Kc.row, Cc.row, n + np.arange(k)]),
                           np.concatenate([Kc.col, Cc.col + n, n + np.arange(k)]))),
                         shape=(n + k, n + k))


def _jacobi_kkt(Ku, C):
    """Symmetric diagonal scaling of the KKT matrix of a shell SG.

    Parameters
    ----------
    Ku : scipy.sparse matrix, shape (n, n)
        Upper triangle of K with every diagonal entry.
    C : array or sparse matrix, shape (n, k)
        Scaled constraint columns.

    Returns
    -------
    Au : scipy.sparse.csr_matrix, shape (n + k, n + k)
        Upper triangle of [[S K S, S C c], [c C^T S, 0]].
    S_n : ndarray, shape (n,)
        Scale of the dofs.
    c_k : ndarray, shape (k,)
        Scale of the constraint columns.
    """
    d_n = np.abs(Ku.diagonal())
    S_n = 1.0 / np.sqrt(np.where(d_n > _NO_STIFFNESS * d_n.max(), d_n, d_n.max()))
    Cs = sp.diags(S_n) @ sp.csc_matrix(C)
    c_k = 1.0 / np.sqrt(np.asarray(Cs.multiply(Cs).sum(axis=0)).ravel())
    Kc = sp.coo_matrix(Ku)                               # keeps the stored zero diagonal entries
    Ks = sp.csr_matrix((Kc.data * S_n[Kc.row] * S_n[Kc.col], (Kc.row, Kc.col)), shape=Ku.shape)
    return kkt_upper(Ks, Cs @ sp.diags(c_k)), S_n, c_k


def make_direct(Ku, C=None, scaled=False):
    """PARDISO solver of K X = B, or of the KKT system with C^T X = g, on one factorization.

    Parameters
    ----------
    Ku : scipy.sparse matrix, shape (n, n)
        Upper triangle of K with every diagonal entry.
    C : array or sparse matrix or None, shape (n, k)
        Scaled constraint columns.
    scaled : bool
        Factor the KKT matrix scaled by _jacobi_kkt with 1x1 pivots (shell SGs).

    Returns
    -------
    callable
        inner(B (n, m), g (k, m) or None) -> X (n, m), with inner.free().
    """
    n = Ku.shape[0]
    S_n = c_k = None
    if C is None:
        fac = DirectFactor(Ku)
    elif scaled:
        Au, S_n, c_k = _jacobi_kkt(Ku, C)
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
        if S_n is None:
            return fac.solve(Ba)[:n]
        Ba[:n] *= S_n.reshape((n,) + (1,) * (Ba.ndim - 1))
        Ba[n:] *= c_k.reshape((-1,) + (1,) * (Ba.ndim - 1))
        return S_n.reshape((n,) + (1,) * (Ba.ndim - 1)) * fac.solve(Ba)[:n]

    inner.free = fac.free
    return inner


def make_superlu(K, C=None):
    """SuperLU (scipy splu, partial pivoting) on the full matrix, the direct solver without PARDISO.

    Parameters
    ----------
    K : scipy.sparse.csr_matrix, shape (n, n)
        Full stiffness.
    C : array or sparse matrix or None, shape (n, k)
        Scaled constraint columns.

    Returns
    -------
    callable
        inner(B (n, m), g (k, m) or None) -> X (n, m), with inner.free().

    Raises
    ------
    SolverError
        From inner, when the residual is above _RES_GUARD of ``|B|``.
    """
    from scipy.sparse.linalg import splu
    n = K.shape[0]
    A = sp.csc_matrix(K if C is None else sp.bmat([[K, sp.csc_matrix(C)], [sp.csc_matrix(C).T, None]]))
    lu = splu(A, permc_spec="COLAMD")

    def inner(B, g=None):
        Ba = np.zeros((A.shape[0],) + B.shape[1:])
        Ba[:n] = B
        if g is not None:
            Ba[n:] = g
        Xa = lu.solve(Ba)
        bnorm, res = np.linalg.norm(Ba), np.linalg.norm(Ba - A @ Xa)
        if bnorm > 0.0 and res > _RES_GUARD * bnorm:
            raise SolverError("superlu: residual %.1e of |B| above %.0e, the system is singular or badly posed:"
                              " look for a part of the mesh that is free or disconnected"
                              % (res / bnorm, _RES_GUARD))
        return Xa[:n]

    inner.free = lambda: None
    return inner
