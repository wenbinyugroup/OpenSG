"""sg_solvers -- linear solvers of the fluctuation system K X = B, one interface (make_solver -> solve).
J_euu:          element batches, a list of (element tangents (E, N*ndof, N*ndof), periodic_cells (E, N))
n_unique:       number of fluctuation dofs ()
ndof:           dofs per node, 1 conduction, 3 solid (w1 w2 w3), 6 shell (w1 w2 w3 om1 om2 om3) ()
pin_dofs:       Dirichlet dofs of the aperiodic boundary route, the system without C (n_pin,)
C:              Lagrange constraint columns, KKT for direct and projected CG for the others, no pin then (n, k)
B:              right-hand side columns (n, m)
g:              right-hand side of the constraint rows, C^T X = g, given once to make_solver (k, m)
modes:          rigid modes the rows remove (translations, beam twist), the near-null space of the cg_amg coarse
                levels, never a constraint, None = unit translations (n, r)
name:           solver, a key of SOLVERS, "auto" (direct below _DIRECT_WALL dofs, cg_amg above it) or "iterative"
                (= ITERATIVE_DEFAULT), direct = PARDISO, superlu = scipy SuperLU for a Python without PARDISO
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from opensg.sg_constraints import live_constraint_rows

# relative residual and iteration cap of each iterative solver, None: the direct solver reads none. At the cap a
# solver returns its last iterate.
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
    """The live constraint rows of C scaled to ref (sg_constraints.live_constraint_rows), the same for every solver.
    Cs (n, k') csc, kept (k',) columns of C kept, s (k',) their scale, proj(X) and particular(g) for the CG solvers."""

    def __init__(self, C, ref):
        G = sp.csr_matrix(sp.csr_matrix(C).T)
        Gs, self.kept = live_constraint_rows(G, ref)
        nrm = np.sqrt(np.asarray(G.multiply(G).sum(axis=1)).ravel())[self.kept]
        self.s = float(ref) / nrm
        self.dropped = np.setdiff1d(np.arange(G.shape[0]), self.kept)
        self.Cs = sp.csc_matrix(Gs.T)
        self._lu = None

    def rhs(self, g, m):
        """g (k, m) or None -> scaled (k', m) or None."""
        if g is None:
            return None
        g = np.asarray(g, float).reshape(-1, m)
        if len(self.dropped) and np.any(g[self.dropped] != 0.0):
            raise ValueError("constraint rows without entries have a nonzero right-hand side")
        return self.s[:, None] * g[self.kept]

    def _solve_gram(self, Y):
        if self._lu is None:
            self._lu = splu(sp.csc_matrix(self.Cs.T @ self.Cs))
        return self._lu.solve(np.asarray(Y))

    def proj(self, X):
        return X - self.Cs @ self._solve_gram(self.Cs.T @ X)

    def particular(self, gs):
        """Out: (n, m) X_p = C (C^T C)^-1 g with C^T X_p = g."""
        return self.Cs @ self._solve_gram(gs)

    def precond_matrix(self, K, modes):
        """Matrix of the preconditioner: K with one dof per rigid mode pinned (unit diagonal, the pivots of a
        column-pivoted QR of modes^T, so no rigid mode is left in its kernel) + CC = C_l C_l^T / max|K|, C_l the
        columns of Cs with at most as many entries as a row of K.
        Out: (csr (n, n), pinned dofs (r,), CC csr (n, n))"""
        from scipy.linalg import qr
        ref = float(np.abs(K.data).max())
        local = np.flatnonzero(self.Cs.getnnz(axis=0) <= np.diff(K.indptr).max())
        CC = (self.Cs[:, local] @ self.Cs[:, local].T / ref).tocoo()
        pin = np.sort(qr(modes.T, mode="r", pivoting=True)[1][:modes.shape[1]])
        Kc = K.tocoo()
        cut = np.zeros(K.shape[0], bool)
        cut[pin] = True
        keep = ~(cut[Kc.row] | cut[Kc.col])
        # coo sums keep the stored zeros of K: the AMG setup needs the full node blocks of the pin route
        P = sp.coo_matrix((np.concatenate([Kc.data[keep], np.ones(len(pin)), CC.data]),
                           (np.concatenate([Kc.row[keep], pin, CC.row]),
                            np.concatenate([Kc.col[keep], pin, CC.col]))), shape=K.shape).tocsr()
        return P, pin, CC.tocsr()


def _pcg(A_op, M_op, B, tol, maxiter):
    """In:  A_op, M_op (n, m) -> (n, m), B (n, m), tol relative residual of each column, maxiter
    Out: X (n, m) multi-column PCG from X0 = 0. Stops when every column meets tol or after maxiter iterations (the
         last iterate is returned)."""
    X = np.zeros_like(B)
    R = B.copy()
    Z = M_op(R)
    P = Z.copy()
    rz = np.einsum("nh,nh->h", R, Z)
    bnorm = np.linalg.norm(B, axis=0)
    bnorm = np.where(bnorm == 0.0, 1.0, bnorm)
    done = np.linalg.norm(R, axis=0) <= tol * bnorm
    k = 0
    while k < maxiter and not done.all():
        k += 1
        AP = A_op(P)
        pAp = np.einsum("nh,nh->h", P, AP)
        alpha = np.where(done | (pAp == 0.0), 0.0,
                         rz / np.where(pAp == 0.0, 1.0, pAp))
        X += alpha * P
        R -= alpha * AP
        rn = np.linalg.norm(R, axis=0)
        done |= rn <= tol * bnorm
        if done.all():
            break
        Z = M_op(R)
        rz_new = np.einsum("nh,nh->h", R, Z)
        beta = np.where(done, 0.0, rz_new / np.where(rz == 0.0, 1.0, rz))
        rz = np.where(done, rz, rz_new)
        P = Z + beta * P
    return X


def _projected(K_mv, M, rows, rtol, max_iter):
    """Projected PCG: inner(B) -> P X with P K P X = P B, preconditioner P M P."""

    def A_op(X):
        PX = rows.proj(X)
        return rows.proj(K_mv(PX)) + (X - PX)

    def M_op(X):
        PX = rows.proj(X)
        return rows.proj(M(PX)) + (X - PX)

    def inner(B):
        return rows.proj(_pcg(A_op, M_op, rows.proj(B), rtol, max_iter))
    return inner


def make_solver(name, *, J_euu, n_unique, ndof=3, pin_dofs=None, C=None, g=None, modes=None):
    """In:  name in SOLVERS or "auto", and the inputs of the header (C or pin_dofs, one of them)
    Out: solve(B (n, m) or (n,)) -> X same shape with K X = B and C^T X = g (or X = 0 on pin_dofs),
         solve.free(), one factorization / hierarchy per object."""
    from .direct import assemble_csr, make_direct, make_superlu
    n = int(n_unique)
    nd = int(ndof)
    batches = [(np.asarray(J), np.asarray(pc, np.int64)) for J, pc in J_euu]
    if name == "auto":
        name = resolve_auto_solver(n, len(batches) == 1 and nd != 6)
    elif name == "iterative":
        name = ITERATIVE_DEFAULT
    if name not in SOLVERS:
        raise ValueError("unknown solver %r (one of %s, auto, iterative)"
                         % (name, ", ".join(SOLVERS)))
    if g is not None and C is None:
        raise ValueError("g needs the Lagrange rows C")
    if name == "cg_cheb" and nd == 6 and C is not None:
        raise ValueError("cg_cheb does not converge on shell SGs (6 dofs per node with drilling rows, measured on"
                         " the line-element SGs deo and iea_s10). Use direct or cg_amg.")
    dofs = np.asarray(() if pin_dofs is None else pin_dofs, np.int64).ravel()
    if (C is None) == (len(dofs) == 0):
        raise ValueError("give the Lagrange rows C or the Dirichlet dofs pin_dofs, one of them (K alone is singular)")
    rtol, max_iter = SOLVERS[name] or (None, None)
    free = None
    if modes is None:               # unit translations (shell: and unit om1 om2 om3)
        modes = np.tile(np.eye(nd), (n // nd, 1))
    modes = np.asarray(modes, float)

    def hints(pin):
        from .cg_amg import near_nullspace
        return near_nullspace(modes, pin)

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

            def K_mv(X):                                # only for a nonzero g
                return ebe_matmul(batches, n)(X)
            inner = make_cg_cheb(batches, n, (), rtol, max_iter, rows.Cs.toarray())
        else:                                           # cg_amg
            from .cg_amg import amg_precond, ebe_level, ebe_route
            K = assemble_csr(batches, n, dofs, nd, False)
            rows = _Rows(C, np.abs(K.data).max())
            P, pin, CC = rows.precond_matrix(K, modes)
            if ebe_route():
                # the fine level element by element, K and P freed when make_solver returns, coarse levels assembled
                from .cg_cheb import device_batches, ebe_matmul
                jb = device_batches(J_euu)                # no copy of tangents already on the device
                K_mv = ebe_matmul(jb, n)
                M = amg_precond(P, hints(pin), ebe_level(jb, n, pin, CC))
                del K, P
            else:
                K_mv = K.__matmul__
                M = amg_precond(P, hints(pin))
            inner = _projected(K_mv, M, rows, rtol, max_iter)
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
        Bm = np.array(B[:, None] if one else B, float)
        Bm[dofs] = 0.0
        if rows is None:
            X = np.asarray(inner(Bm))
        else:
            gs = rows.rhs(g, Bm.shape[1])
            if name in ("direct", "superlu"):
                X = np.asarray(inner(Bm, gs))
            elif gs is None:
                X = np.asarray(inner(Bm))
            else:
                Xp = rows.particular(gs)
                X = Xp + np.asarray(inner(Bm - K_mv(Xp)))
        return X[:, 0] if one else X

    solve.free = free if free is not None else (lambda: None)
    return solve


def resolve_auto_solver(dofs, iter_ok):
    """In:  dofs solve size, iter_ok one element batch of a plate or solid SG (cg_amg covers it)
    Out: solver name: direct below _DIRECT_WALL dofs, ITERATIVE_DEFAULT (cg_amg) above it when iter_ok and pyamg is
         installed, direct otherwise (the factorization may then exhaust the memory)."""
    if dofs < _DIRECT_WALL or not iter_ok:
        return "direct"
    from importlib.util import find_spec
    if find_spec("pyamg") is None:
        raise SystemExit("auto: %d dofs is above the %d direct wall and pyamg is missing (pip install pyamg), or set"
                         " solver: cg_cheb (slow) or solver: direct (may exhaust the memory) in the yaml"
                         % (dofs, _DIRECT_WALL))
    return ITERATIVE_DEFAULT
