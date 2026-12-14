"""test_solvers.py -- every solver of opensg.sg_solvers against the old code's saved results.
data/solvers/s11.dat:  UDcomp 2-D SG (n_model 3): element tangents, Dhe, D_bar, omega, old C of each solver, old direct X
ndof 6:   a random chain of SPD elements with 6 dofs per node, built in the test
"""
import os
import struct

import numpy as np
import pytest

import jax
jax.config.update("jax_enable_x64", True)

from opensg.sg_solvers import SOLVERS, make_solver, resolve_auto_solver
from conftest import read_dat

assert struct.calcsize("P") == 8
D = read_dat(os.path.join(os.path.dirname(__file__), "data", "solvers", "s11.dat"))
N = int(D["n_unique"])


def _rel(Ca, Cb):
    s = np.sqrt(np.outer(np.abs(np.diag(Cb)), np.abs(np.diag(Cb))))
    return float(np.max(np.abs(Ca - Cb) / s))


def _solver(name, **kw):
    kw.setdefault("pin_dofs", None if "C" in kw else (0, 1, 2))
    return make_solver(name, J_euu=[(D["J_euu"], D["pc"])], n_unique=N, **kw)


@pytest.mark.parametrize("name", list(SOLVERS))
def test_const_law_vs_old(name):
    """C = (D_bar + X^T Dhe)/omega equals the old direct law to 1e-10, X equals old direct to the tolerance. Every
    iterative solver now stops at relative residual 1e-10 (UPDATE 24): the old law of each iterative solver was made
    at its old, looser stop (cg_cheb 5.4e-7 from the old direct law), so the old direct law is the reference."""
    s = _solver(name)
    X = s(-D["Dhe"])
    s.free()
    C = (D["D_bar"] + X.T @ D["Dhe"]) / float(D["omega"])
    assert _rel(C, D["C_direct"]) < 1e-10
    tol = 1e-12 if name == "direct" else 1e-9
    assert np.max(np.abs(X - D["X_direct"])) <= tol * np.max(np.abs(D["X_direct"]))


def test_reuse_and_vector():
    """A second solve on the same object (phase 33) and a 1-D right-hand side."""
    s = _solver("direct")
    X1 = s(-D["Dhe"])
    X2 = s(-D["Dhe"][:, 0])
    s.free()
    assert np.allclose(X1[:, 0], X2, rtol=0, atol=1e-13 * np.max(np.abs(X1)))


@pytest.mark.parametrize("name", list(SOLVERS))
def test_lagrange_rows(name):
    """C = the 3 translation columns, no pin: direct KKT and projected CG give the
    pinned solution moved to zero mean."""
    T = np.zeros((N, 3))
    T[0::3, 0] = T[1::3, 1] = T[2::3, 2] = 1.0
    B = -D["Dhe"].copy()
    B[0:3] = -B.reshape(-1, 3, B.shape[1])[1:].sum(axis=0)    # the pinned rows' implied load
    X = _solver(name, C=T)(B)
    Xp = D["X_direct"]
    ref = Xp - Xp.reshape(-1, 3, Xp.shape[1]).mean(axis=0)[None].repeat(N // 3, 0).reshape(Xp.shape)
    assert np.max(np.abs(X - ref)) < 1e-7 * np.max(np.abs(ref))


def _random_6dof(E=10, N=4, seed=0):
    """A chain of E random SPD elements with N nodes and 6 dofs per node
    (the msg: shell layout w1 w2 w3 om1 om2 om3), and k = 5 Lagrange columns."""
    rng = np.random.default_rng(seed)
    nd = 6
    cells = np.array([[e * (N - 1) + j for j in range(N)] for e in range(E)])
    n = (cells.max() + 1) * nd
    A = rng.standard_normal((E, N * nd, N * nd))
    J = np.einsum("eij,ekj->eik", A, A) + N * nd * np.eye(N * nd)[None]
    Kd = np.zeros((n, n))
    dof = (cells[:, :, None] * nd + np.arange(nd)).reshape(E, -1)
    for e in range(E):
        Kd[np.ix_(dof[e], dof[e])] += J[e]
    C = rng.standard_normal((n, 5))
    points = rng.standard_normal((cells.max() + 1, 3))
    return J, cells, n, Kd, C, points


def test_ndof6_direct_with_C():
    """6 dofs per node, Lagrange columns, no pin: direct (KKT upper triangle) against the dense KKT solve."""
    J, cells, n, Kd, C, _ = _random_6dof()
    B = np.random.default_rng(1).standard_normal((n, 3))
    KKT = np.block([[Kd, C], [C.T, np.zeros((5, 5))]])
    ref = np.linalg.solve(KKT, np.vstack([B, np.zeros((5, 3))]))[:n]
    Xd = make_solver("direct", J_euu=[(J, cells)], n_unique=n, ndof=6, C=C)(B)
    assert np.max(np.abs(Xd - ref)) < 1e-11 * np.max(np.abs(ref))


def test_shell_rows_refused():
    """cg_cheb refuses 6 dofs per node with Lagrange rows (it does not converge on shell SGs)."""
    J, cells, n, _, C, _ = _random_6dof()
    with pytest.raises(ValueError, match="does not converge on shell SGs"):
        make_solver("cg_cheb", J_euu=[(J, cells)], n_unique=n, ndof=6, C=C)


def test_scaled_kkt():
    """The scaled KKT factor of the shell route equals the unscaled factor to 1e-12 on a system both solve."""
    from opensg.sg_solvers.direct import assemble_csr, make_direct
    J, cells, n, _, C, _ = _random_6dof()
    Ku = assemble_csr([(J, cells)], n, (), 6, upper=True)
    B = np.random.default_rng(6).standard_normal((n, 3))
    X0 = make_direct(Ku, C)(B)
    X1 = make_direct(Ku, C, scaled=True)(B)
    assert np.max(np.abs(X1 - X0)) < 1e-12 * np.max(np.abs(X0))


@pytest.mark.parametrize("name", list(SOLVERS))
def test_ndof6_pinned(name):
    """6 dofs per node, Dirichlet dofs (the first node's w1 w2 w3): every solver
    against the dense pinned solve."""
    J, cells, n, Kd, _, points = _random_6dof()
    B = np.random.default_rng(2).standard_normal((n, 2))
    B[:3] = 0.0
    Kp = Kd.copy()
    Kp[:3, :] = 0.0
    Kp[:, :3] = 0.0
    Kp[:3, :3] = np.eye(3)
    ref = np.linalg.solve(Kp, B)
    X = make_solver(name, J_euu=[(J, cells)], n_unique=n, ndof=6, pin_dofs=(0, 1, 2))(B)
    assert np.max(np.abs(X - ref)) < 1e-8 * np.max(np.abs(ref))


def test_auto_policy():
    """auto: direct below the direct wall or for shell and mixed-batch SGs, cg_amg above it (needs pyamg)."""
    from importlib.util import find_spec
    assert resolve_auto_solver(1000, True) == "direct"
    assert resolve_auto_solver(2e6, False) == "direct"
    if find_spec("pyamg") is None:
        with pytest.raises(SystemExit):
            resolve_auto_solver(2e6, True)
    else:
        assert resolve_auto_solver(2e6, True) == "cg_amg"


@pytest.mark.parametrize("name", ["direct", "cg_amg"])
def test_ndof6_C_and_g(name):
    """6 dofs per node, Lagrange columns with a nonzero right-hand side g (C^T X = g, given to make_solver): every
    solver that takes shell rows against the dense KKT solve."""
    J, cells, n, Kd, C, _ = _random_6dof()
    rng = np.random.default_rng(3)
    B, g = rng.standard_normal((n, 2)), rng.standard_normal((5, 2))
    KKT = np.block([[Kd, C], [C.T, np.zeros((5, 5))]])
    ref = np.linalg.solve(KKT, np.vstack([B, g]))[:n]
    s = make_solver(name, J_euu=[(J, cells)], n_unique=n, ndof=6, C=C, g=g)
    X = s(B)
    s.free()
    tol = 1e-11 if name == "direct" else 1e-8
    assert np.max(np.abs(X - ref)) < tol * np.max(np.abs(ref))
    assert np.max(np.abs(C.T @ X - g)) < tol * np.max(np.abs(g))


@pytest.mark.parametrize("name", list(SOLVERS))
def test_mixed_batches(name):
    """A list of (J_euu, periodic_cells) element batches gives the solution of the single batch."""
    J, cells, n, Kd, _, _ = _random_6dof()
    B = np.random.default_rng(4).standard_normal((n, 2))
    B[:3] = 0.0
    one = make_solver(name, J_euu=[(J, cells)], n_unique=n, ndof=6, pin_dofs=(0, 1, 2))(B)
    two = make_solver(name, J_euu=[(J[:4], cells[:4]), (J[4:], cells[4:])], n_unique=n, ndof=6,
                      pin_dofs=(0, 1, 2))(B)
    assert np.max(np.abs(one - two)) < 1e-9 * np.max(np.abs(one))


def test_csr_pattern():
    """assemble_csr: full, upper triangle and pinned forms equal the dense sum, int32 indices, the pattern is
    reused by the next call on the same mesh."""
    from opensg.sg_solvers.direct import _PATTERNS, assemble_csr
    J, cells, n, Kd, _, _ = _random_6dof()
    assert np.allclose(assemble_csr([(J, cells)], n, (), 6).toarray(), Kd, rtol=0, atol=1e-13 * np.abs(Kd).max())
    Ku = assemble_csr([(J, cells)], n, (0, 1, 2), 6, upper=True)
    Kp = Kd.copy()
    Kp[:3], Kp[:, :3] = 0.0, 0.0
    Kp[:3, :3] = np.eye(3)
    assert Ku.indices.dtype == np.int32 and np.all(Ku.diagonal() != 0.0)
    assert np.allclose(Ku.toarray(), np.triu(Kp), rtol=0, atol=1e-13 * np.abs(Kd).max())
    k = len(_PATTERNS)
    assemble_csr([(2.0 * J, cells)], n, (0, 1, 2), 6, upper=True)
    assert len(_PATTERNS) == k


def test_empty_constraint_row():
    """A constraint column without entries is dropped, a nonzero g on it is an error."""
    J, cells, n, Kd, C, _ = _random_6dof()
    C0 = np.hstack([C, np.zeros((n, 1))])
    s = make_solver("direct", J_euu=[(J, cells)], n_unique=n, ndof=6, C=C0)
    B = np.random.default_rng(5).standard_normal((n, 1))
    ref = make_solver("direct", J_euu=[(J, cells)], n_unique=n, ndof=6, C=C)(B)
    assert np.max(np.abs(s(B) - ref)) < 1e-12 * np.max(np.abs(ref))
    with pytest.raises(ValueError):
        make_solver("direct", J_euu=[(J, cells)], n_unique=n, ndof=6, C=C0, g=np.ones((6, 1)))(B)


def test_needs_rows_or_pin():
    """make_solver refuses K alone (singular) and C together with Dirichlet dofs."""
    J, cells, n, _, C, _ = _random_6dof()
    with pytest.raises(ValueError, match="one of them"):
        make_solver("direct", J_euu=[(J, cells)], n_unique=n, ndof=6)
    with pytest.raises(ValueError, match="one of them"):
        make_solver("direct", J_euu=[(J, cells)], n_unique=n, ndof=6, C=C, pin_dofs=(0, 1, 2))


def test_cg_cheb_rows_batches():
    """cg_cheb with Lagrange rows on the element-by-element route, the S11 elements split in two batches: equals the
    direct KKT solve."""
    T = np.zeros((N, 3))
    T[0::3, 0] = T[1::3, 1] = T[2::3, 2] = 1.0
    E = len(D["pc"]) // 2
    two = [(D["J_euu"][:E], D["pc"][:E]), (D["J_euu"][E:], D["pc"][E:])]
    X = make_solver("cg_cheb", J_euu=two, n_unique=N, C=T)(-D["Dhe"])
    ref = _solver("direct", C=T)(-D["Dhe"])
    assert np.max(np.abs(X - ref)) < 1e-8 * np.max(np.abs(ref))


def test_rigid_modes():
    """The rigid modes as the AMG near-null space change only the preconditioner: the solve with C = the 3
    translations equals the direct KKT solve."""
    T = np.zeros((N, 3))
    T[0::3, 0] = T[1::3, 1] = T[2::3, 2] = 1.0
    X = _solver("cg_amg", C=T, modes=T)(-D["Dhe"])
    ref = _solver("direct", C=T)(-D["Dhe"])
    assert np.max(np.abs(X - ref)) < 1e-8 * np.max(np.abs(ref))


def test_iterative_name():
    """The yaml name "iterative" is the iterative default cg_amg, the same solve bit for bit."""
    from opensg.sg_solvers import ITERATIVE_DEFAULT
    assert ITERATIVE_DEFAULT == "cg_amg"
    T = np.zeros((N, 3))
    T[0::3, 0] = T[1::3, 1] = T[2::3, 2] = 1.0
    assert np.array_equal(_solver("iterative", C=T)(-D["Dhe"]), _solver("cg_amg", C=T)(-D["Dhe"]))


@pytest.mark.parametrize("rows", [True, False])
def test_cg_amg_ebe(rows, monkeypatch):
    """cg_amg with the fine level element by element (the GPU route, forced on CPU) equals the assembled fine level to
    1e-10, with the Lagrange rows (projected CG) and with pinned dofs (the jitted CG)."""
    import opensg.sg_solvers.cg_amg as A
    T = np.zeros((N, 3))
    T[0::3, 0] = T[1::3, 1] = T[2::3, 2] = 1.0
    kw = dict(C=T, modes=T) if rows else {}
    monkeypatch.setattr(A, "EBE", False)
    ref = _solver("cg_amg", **kw)(-D["Dhe"])
    monkeypatch.setattr(A, "EBE", True)
    X = _solver("cg_amg", **kw)(-D["Dhe"])
    assert np.max(np.abs(X - ref)) < 1e-10 * np.max(np.abs(ref))


def test_cg_amg_ebe_C_and_g(monkeypatch):
    """6 dofs per node, Lagrange rows with a nonzero g (local rows enter the fine operator), element-by-element fine
    level forced on CPU: equals the dense KKT solve and the assembled fine level."""
    import opensg.sg_solvers.cg_amg as A
    monkeypatch.setattr(A, "EBE", True)
    J, cells, n, Kd, _, _ = _random_6dof()
    rng = np.random.default_rng(3)
    C = np.zeros((n, 5))                       # local rows: column j on the 6 dofs of node 2 j
    for j in range(5):
        C[12 * j:12 * j + 6, j] = rng.standard_normal(6)
    B, g = rng.standard_normal((n, 2)), rng.standard_normal((5, 2))
    ref = np.linalg.solve(np.block([[Kd, C], [C.T, np.zeros((5, 5))]]), np.vstack([B, g]))[:n]
    X = make_solver("cg_amg", J_euu=[(J, cells)], n_unique=n, ndof=6, C=C, g=g)(B)
    assert np.max(np.abs(X - ref)) < 1e-8 * np.max(np.abs(ref))
    monkeypatch.setattr(A, "EBE", False)
    Xa = make_solver("cg_amg", J_euu=[(J, cells)], n_unique=n, ndof=6, C=C, g=g)(B)
    assert np.max(np.abs(X - Xa)) < 1e-10 * np.max(np.abs(Xa))


def test_direct_falls_back_to_superlu(monkeypatch, capsys):
    """direct without pypardiso: one screen line, then the superlu solve, bit for bit."""
    import sys
    T = np.zeros((N, 3))
    T[0::3, 0] = T[1::3, 1] = T[2::3, 2] = 1.0
    ref = _solver("superlu", C=T)(-D["Dhe"])
    monkeypatch.setitem(sys.modules, "pypardiso", None)
    capsys.readouterr()
    X = _solver("direct", C=T)(-D["Dhe"])
    assert "pypardiso cannot be imported, solving with superlu" in capsys.readouterr().out
    assert np.array_equal(X, ref)


def test_cg_amg_falls_back_to_cg_cheb(monkeypatch, capsys):
    """cg_amg without pyamg: one screen line, then the cg_cheb solve, bit for bit."""
    import sys
    ref = _solver("cg_cheb")(-D["Dhe"])
    monkeypatch.setitem(sys.modules, "pyamg", None)
    capsys.readouterr()
    X = _solver("cg_amg")(-D["Dhe"])
    assert "pyamg cannot be imported, solving with cg_cheb" in capsys.readouterr().out
    assert np.array_equal(X, ref)


@pytest.mark.parametrize("name,rows", [("cg_cheb", False), ("cg_cheb", True), ("cg_amg", False),
                                       ("cg_amg", True)])
def test_cap_warning(name, rows, monkeypatch, capsys):
    """A CG solver stopped at its iteration cap above its tolerance returns the last iterate and prints one line."""
    import opensg.sg_solvers as S
    T = np.zeros((N, 3))
    T[0::3, 0] = T[1::3, 1] = T[2::3, 2] = 1.0
    kw = dict(C=T) if rows else {}
    monkeypatch.setitem(S.SOLVERS, name, (1e-10, 2))
    capsys.readouterr()
    X = _solver(name, **kw)(-D["Dhe"])
    out = capsys.readouterr().out
    assert out.count("iteration cap reached after 2 iterations") == 1 and out.startswith(name + ":")
    assert np.all(np.isfinite(X)) and np.max(np.abs(X)) > 0.0
    monkeypatch.setitem(S.SOLVERS, name, (1e-10, 10000))
    _solver(name, **kw)(-D["Dhe"])
    assert "iteration cap" not in capsys.readouterr().out
