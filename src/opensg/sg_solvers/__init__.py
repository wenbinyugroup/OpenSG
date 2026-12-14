"""sg_solvers -- linear solvers of the fluctuation system K X = B, one interface (make_solver -> solve).

name:           solver, a key of SOLVERS, "auto" or "iterative" (str)
J_euu:          element batches, a list of (element tangents (E, N*ndof, N*ndof), periodic_cells (E, N))
n_unique:       number of fluctuation dofs (int)
ndof:           dofs per node, 1 conduction, 3 solid, 6 shell (int)
pin_dofs:       Dirichlet dofs of the aperiodic boundary route (n_pin,)
C:              Lagrange constraint columns (n, k)
g:              right-hand side of the constraint rows C^T X = g (k, m)
modes:          rigid modes, the near-null space of the cg_amg coarse levels, None = unit translations (n, r)
B:              right-hand side columns of solve (n, m) or (n,)
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from opensg.sg_constraints import live_constraint_rows
from opensg.sg_errors import InputError

# relative residual and iteration cap of each iterative solver, None for the direct solvers
SOLVERS = {
    "direct": None,
    "superlu": None,
    "cg_cheb": (1e-10, 10000),
    "cg_amg": (1e-10, 500),
}
# solves above this many dofs go to cg_amg in resolve_auto_solver (memory of the direct factorization)
_DIRECT_WALL = 1_200_000
# the solver of "solver: iterative" in the yaml and of auto above _DIRECT_WALL
ITERATIVE_DEFAULT = "cg_amg"


class _Rows:
    """Live constraint rows of C scaled to ref, the same for every solver.

    Parameters
    ----------
    C : array or sparse matrix, shape (n, k)
        Lagrange constraint columns.
    ref : float
        2-norm every kept row is scaled to.
    """

    def __init__(self, C, ref):
        G = sp.csr_matrix(sp.csr_matrix(C).T)
        Gs, self.kept_k = live_constraint_rows(G, ref)
        norm_k = np.sqrt(np.asarray(G.multiply(G).sum(axis=1)).ravel())[self.kept_k]
        self.scale_k = float(ref) / norm_k
        self.dropped = np.setdiff1d(np.arange(G.shape[0]), self.kept_k)
        self.Cs = sp.csc_matrix(Gs.T)
        self._lu = None

    def rhs(self, g, m):
        """Scaled right-hand side of the kept constraint rows.

        Parameters
        ----------
        g : array or None, shape (k, m)
            Right-hand side of the constraint rows.
        m : int
            Number of right-hand side columns.

        Returns
        -------
        ndarray or None, shape (k', m)
            Scaled right-hand side of the kept rows, None when g is None.

        Raises
        ------
        InputError
            When a dropped (empty) row has a nonzero right-hand side.
        """
        if g is None:
            return None
        g_km = np.asarray(g, float).reshape(-1, m)
        if len(self.dropped) and np.any(g_km[self.dropped] != 0.0):
            raise InputError("constraint rows without entries have a nonzero right-hand side")
        return self.scale_k[:, None] * g_km[self.kept_k]

    def _solve_gram(self, Y_km):
        """Solve (Cs^T Cs) Z = Y with one SuperLU factor kept on the object.

        Parameters
        ----------
        Y_km : ndarray, shape (k', m)

        Returns
        -------
        ndarray, shape (k', m)
        """
        if self._lu is None:
            self._lu = splu(sp.csc_matrix(self.Cs.T @ self.Cs))
        return self._lu.solve(np.asarray(Y_km))

    def proj(self, X_nm):
        """Projection of X on the null space of the rows, X - Cs (Cs^T Cs)^-1 Cs^T X.

        Parameters
        ----------
        X_nm : ndarray, shape (n, m)

        Returns
        -------
        ndarray, shape (n, m)
        """
        return X_nm - self.Cs @ self._solve_gram(self.Cs.T @ X_nm)

    def particular(self, gs_km):
        """Particular solution X_p = Cs (Cs^T Cs)^-1 gs with Cs^T X_p = gs.

        Parameters
        ----------
        gs_km : ndarray, shape (k', m)
            Scaled right-hand side of the kept rows.

        Returns
        -------
        ndarray, shape (n, m)
        """
        return self.Cs @ self._solve_gram(gs_km)

    def precond_matrix(self, K, modes_nr):
        """Matrix the cg_amg preconditioner is built on: K with one dof per rigid mode pinned, plus the local rows.

        Parameters
        ----------
        K : scipy.sparse.csr_matrix, shape (n, n)
            Full stiffness.
        modes_nr : ndarray, shape (n, r)
            Rigid modes.

        Returns
        -------
        P : scipy.sparse.csr_matrix, shape (n, n)
            Preconditioner matrix.
        pin_r : ndarray of int, shape (r,)
            Pinned dofs, one per rigid mode.
        CC : scipy.sparse.csr_matrix, shape (n, n)
            Local rows C_l C_l^T / max|K| added to P.
        """
        from scipy.linalg import qr
        ref = float(np.abs(K.data).max())
        local_l = np.flatnonzero(self.Cs.getnnz(axis=0) <= np.diff(K.indptr).max())
        CC = (self.Cs[:, local_l] @ self.Cs[:, local_l].T / ref).tocoo()
        pin_r = np.sort(qr(modes_nr.T, mode="r", pivoting=True)[1][:modes_nr.shape[1]])
        Kc = K.tocoo()
        cut_n = np.zeros(K.shape[0], bool)
        cut_n[pin_r] = True
        keep_z = ~(cut_n[Kc.row] | cut_n[Kc.col])
        # coo sums keep the stored zeros of K: the AMG setup needs the full node blocks of the pin route
        P = sp.coo_matrix((np.concatenate([Kc.data[keep_z], np.ones(len(pin_r)), CC.data]),
                           (np.concatenate([Kc.row[keep_z], pin_r, CC.row]),
                            np.concatenate([Kc.col[keep_z], pin_r, CC.col]))), shape=K.shape).tocsr()
        return P, pin_r, CC.tocsr()


def _pcg(A_op, M_op, B_nm, tol, maxiter, solver):
    """Multi-column preconditioned CG from X0 = 0, the last iterate at the iteration cap.

    Parameters
    ----------
    A_op : callable
        Operator, (n, m) -> (n, m).
    M_op : callable
        Preconditioner, (n, m) -> (n, m).
    B_nm : ndarray, shape (n, m)
        Right-hand side columns.
    tol : float
        Relative residual of each column.
    maxiter : int
        Iteration cap.
    solver : str
        Solver name of the cap warning.

    Returns
    -------
    ndarray, shape (n, m)
        Solution columns.
    """
    from .cg_cheb import cap_warning
    X_nm = np.zeros_like(B_nm)
    R_nm = B_nm.copy()
    Z_nm = M_op(R_nm)
    P_nm = Z_nm.copy()
    rz_m = np.einsum("nh,nh->h", R_nm, Z_nm)
    bnorm_m = np.linalg.norm(B_nm, axis=0)
    bnorm_m = np.where(bnorm_m == 0.0, 1.0, bnorm_m)
    done_m = np.linalg.norm(R_nm, axis=0) <= tol * bnorm_m
    k = 0
    while k < maxiter and not done_m.all():
        k += 1
        AP_nm = A_op(P_nm)
        pAp_m = np.einsum("nh,nh->h", P_nm, AP_nm)
        alpha_m = np.where(done_m | (pAp_m == 0.0), 0.0,
                           rz_m / np.where(pAp_m == 0.0, 1.0, pAp_m))
        X_nm += alpha_m * P_nm
        R_nm -= alpha_m * AP_nm
        rnorm_m = np.linalg.norm(R_nm, axis=0)
        done_m |= rnorm_m <= tol * bnorm_m
        if done_m.all():
            break
        Z_nm = M_op(R_nm)
        rz_new_m = np.einsum("nh,nh->h", R_nm, Z_nm)
        beta_m = np.where(done_m, 0.0, rz_new_m / np.where(rz_m == 0.0, 1.0, rz_m))
        rz_m = np.where(done_m, rz_m, rz_new_m)
        P_nm = Z_nm + beta_m * P_nm
    if not done_m.all():
        cap_warning(solver, k, float((np.linalg.norm(R_nm, axis=0) / bnorm_m).max()), tol)
    return X_nm


def _projected(K_mv, M, rows, rtol, max_iter, solver):
    """Projected preconditioned CG on P K P X = P B with the preconditioner P M P.

    Parameters
    ----------
    K_mv : callable
        Stiffness product, (n, m) -> (n, m).
    M : callable
        Preconditioner, (n, m) -> (n, m).
    rows : _Rows
        Live constraint rows, the projection P.
    rtol : float
        Relative residual of each column.
    max_iter : int
        Iteration cap.
    solver : str
        Solver name of the cap warning.

    Returns
    -------
    callable
        inner(B (n, m)) -> X (n, m), X in the null space of the rows.
    """

    def A_op(X_nm):
        PX_nm = rows.proj(X_nm)
        return rows.proj(K_mv(PX_nm)) + (X_nm - PX_nm)

    def M_op(X_nm):
        PX_nm = rows.proj(X_nm)
        return rows.proj(M(PX_nm)) + (X_nm - PX_nm)

    def inner(B_nm):
        return rows.proj(_pcg(A_op, M_op, rows.proj(B_nm), rtol, max_iter, solver))
    return inner


def make_solver(name, *, J_euu, n_unique, ndof=3, pin_dofs=None, C=None, g=None, modes=None):
    """Build one solver of K X = B (with C^T X = g, or X = 0 on pin_dofs), one factorization or hierarchy per object.

    Parameters
    ----------
    name : str
        A key of SOLVERS, "auto" or "iterative".
    J_euu : list of tuple
        Element batches, (element tangents (E, N*ndof, N*ndof), periodic_cells (E, N)).
    n_unique : int
        Number of fluctuation dofs n.
    ndof : int
        Dofs per node.
    pin_dofs : array_like of int or None, shape (n_pin,)
        Dirichlet dofs, given instead of C.
    C : array or sparse matrix or None, shape (n, k)
        Lagrange constraint columns, given instead of pin_dofs.
    g : ndarray or None, shape (k, m)
        Right-hand side of the constraint rows, None = zero.
    modes : ndarray or None, shape (n, r)
        Rigid modes of the cg_amg coarse levels, None = unit translations.

    Returns
    -------
    callable
        solve(B (n, m) or (n,)) -> X of the same shape, with the attribute solve.free() that releases the factor.

    Raises
    ------
    InputError
        For an unknown name, g without C, cg_cheb on a shell SG with C, or both or neither of C and pin_dofs.
    """
    from .direct import assemble_csr, make_direct, make_superlu, pardiso_available
    n = int(n_unique)
    nd = int(ndof)
    batches = [(np.asarray(J), np.asarray(pc, np.int64)) for J, pc in J_euu]
    if name == "auto":
        name = resolve_auto_solver(n, len(batches) == 1 and nd != 6)
    elif name == "iterative":
        name = ITERATIVE_DEFAULT
    if name not in SOLVERS:
        raise InputError("unknown solver %r (one of %s, auto, iterative)"
                         % (name, ", ".join(SOLVERS)))
    if name == "direct" and not pardiso_available():
        print("direct: pypardiso cannot be imported, solving with superlu (scipy SuperLU)")
        name = "superlu"
    if name == "cg_amg":
        from .cg_amg import pyamg_available
        if not pyamg_available():
            print("cg_amg: pyamg cannot be imported, solving with cg_cheb")
            name = "cg_cheb"
    if g is not None and C is None:
        raise InputError("g needs the Lagrange rows C")
    if name == "cg_cheb" and nd == 6 and C is not None:
        raise InputError("cg_cheb does not converge on shell SGs (6 dofs per node with drilling rows, measured on"
                         " the line-element SGs deo and iea_s10). Use direct or cg_amg.")
    dofs = np.asarray(() if pin_dofs is None else pin_dofs, np.int64).ravel()
    if (C is None) == (len(dofs) == 0):
        raise InputError("give the Lagrange rows C or the Dirichlet dofs pin_dofs, one of them (K alone is singular)")
    rtol, max_iter = SOLVERS[name] or (None, None)
    free = None
    if modes is None:               # unit translations (shell: and unit om1 om2 om3)
        modes = np.tile(np.eye(nd), (n // nd, 1))
    modes_nr = np.asarray(modes, float)

    def hints(pin):
        from .cg_amg import near_nullspace
        return near_nullspace(modes_nr, pin)

    rows = K_mv = None
    if C is not None:
        if name == "direct":
            Ku = assemble_csr(batches, n, dofs, nd, True)
            rows = _Rows(C, np.abs(Ku.data).max())
            # shell SGs (6 dofs per node): the KKT matrix is scaled before its one factorization
            inner = make_direct(Ku, rows.Cs, scaled=nd == 6)
            free = inner.free
        elif name == "superlu":
            K = assemble_csr(batches, n, dofs, nd, False)
            rows = _Rows(C, np.abs(K.data).max())
            inner = make_superlu(K, rows.Cs)
        elif name == "cg_cheb":                         # element by element, no assembled matrix
            from .cg_cheb import ebe_matmul, make_cg_cheb
            rows = _Rows(C, 1.0)

            def K_mv(X_nm):                             # only for a nonzero g
                return ebe_matmul(batches, n)(X_nm)
            inner = make_cg_cheb(batches, n, (), rtol, max_iter, rows.Cs.toarray())
        else:                                           # cg_amg
            from .cg_amg import amg_precond, ebe_level, ebe_route
            K = assemble_csr(batches, n, dofs, nd, False)
            rows = _Rows(C, np.abs(K.data).max())
            P, pin_r, CC = rows.precond_matrix(K, modes_nr)
            if ebe_route():
                # the fine level element by element, K and P freed when make_solver returns, coarse levels assembled
                from .cg_cheb import device_batches, ebe_matmul
                jb = device_batches(J_euu)                # no copy of tangents already on the device
                K_mv = ebe_matmul(jb, n)
                M = amg_precond(P, hints(pin_r), ebe_level(jb, n, pin_r, CC))
                del K, P
            else:
                K_mv = K.__matmul__
                M = amg_precond(P, hints(pin_r))
            inner = _projected(K_mv, M, rows, rtol, max_iter, "cg_amg")
    elif name == "direct":
        inner = make_direct(assemble_csr(batches, n, dofs, nd, True), None)
        free = inner.free
    elif name == "superlu":
        inner = make_superlu(assemble_csr(batches, n, dofs, nd, False), None)
    elif name == "cg_cheb":
        from .cg_cheb import make_cg_cheb
        inner = make_cg_cheb(batches, n, dofs, rtol, max_iter)
    else:                                               # cg_amg
        from .cg_amg import ebe_level, ebe_route, make_cg_amg
        from .cg_cheb import device_batches
        fine = ebe_level(device_batches(J_euu), n, dofs) if ebe_route() else None
        inner = make_cg_amg(assemble_csr(batches, n, dofs, nd, False), hints(dofs), rtol, max_iter, fine)

    def solve(B):
        B = np.asarray(B, float)
        one = B.ndim == 1
        B_nm = np.array(B[:, None] if one else B, float)
        B_nm[dofs] = 0.0
        if rows is None:
            X_nm = np.asarray(inner(B_nm))
        else:
            gs_km = rows.rhs(g, B_nm.shape[1])
            if name in ("direct", "superlu"):
                X_nm = np.asarray(inner(B_nm, gs_km))
            elif gs_km is None:
                X_nm = np.asarray(inner(B_nm))
            else:
                Xp_nm = rows.particular(gs_km)
                X_nm = Xp_nm + np.asarray(inner(B_nm - K_mv(Xp_nm)))
        return X_nm[:, 0] if one else X_nm

    solve.free = free if free is not None else (lambda: None)
    return solve


def resolve_auto_solver(dofs, iter_ok):
    """Solver name of "auto": direct below _DIRECT_WALL dofs, ITERATIVE_DEFAULT above it when iter_ok.

    Parameters
    ----------
    dofs : int
        Size of the solve.
    iter_ok : bool
        True for one element batch of a plate or solid SG (cg_amg covers it).

    Returns
    -------
    str
        "direct" or ITERATIVE_DEFAULT.

    Raises
    ------
    SystemExit
        Above _DIRECT_WALL with iter_ok when pyamg is not installed.
    """
    if dofs < _DIRECT_WALL or not iter_ok:
        return "direct"
    from importlib.util import find_spec
    if find_spec("pyamg") is None:
        raise SystemExit("auto: %d dofs is above the %d direct wall and pyamg is missing (pip install pyamg), or set"
                         " solver: cg_cheb (slow) or solver: direct (may exhaust the memory) in the yaml"
                         % (dofs, _DIRECT_WALL))
    return ITERATIVE_DEFAULT
