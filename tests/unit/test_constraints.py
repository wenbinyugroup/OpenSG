"""Tests of sg_constraints against saved reference arrays (made once from the old code).

DATA:  tests/unit/data/constraints (solid), tests/unit/data/assembly_shell (msg: shell rows, K, Dhe, Dee of the old code)
"""
import struct
assert struct.calcsize("P") == 8

import os                                         # noqa: E402

import numpy as np                                # noqa: E402
import pytest                                     # noqa: E402
import scipy.sparse as sp                         # noqa: E402

import jax                                        # noqa: E402
import jax.numpy as jnp                           # noqa: E402

from opensg import sg_constraints as SC           # noqa: E402
from opensg import sg_mesh as M                   # noqa: E402
from opensg.sg_solvers import make_solver         # noqa: E402
from conftest import read_dat                     # noqa: E402

jax.config.update("jax_enable_x64", True)

DATA = os.path.join(os.path.dirname(__file__), "data", "constraints")
SHELL = os.path.join(os.path.dirname(__file__), "data", "assembly_shell")
PLATES = ["R06_sandwich_RM", "f1c_cube_plate_n2_r1_v211"]
BEAM = "f1c_prism_sec_n1_r1_v211"


def load(case):
    return read_dat(os.path.join(DATA, case + ".dat"))


def rel(a, b):
    a = a.toarray() if sp.issparse(a) else np.asarray(a, float)
    b = b.toarray() if sp.issparse(b) else np.asarray(b, float)
    assert a.shape == b.shape
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.mark.parametrize("case", PLATES + [BEAM])
def test_periodic_remap(case):
    d = load(case)
    rc, dof_map, n, rep, pts = SC.periodic_remap(d["points"], d["cells"], int(d["n_model"]))
    assert np.array_equal(rc, d["rc_old"]) and np.array_equal(dof_map, d["dof_map_old"])
    assert n == 3 * (int(rc.max()) + 1) and np.array_equal(pts, d["points"])
    assert all(r["decision"] == "periodic" and not r["adjusted"] for r in rep.values())


def test_periodic_remap_mixed_batches():
    d = load("f1c_cube_plate_n2_r1_v211")
    c = d["cells"]
    rc = SC.periodic_remap(d["points"], [c[: len(c) // 2], c[len(c) // 2:]], 2)[0]
    assert np.array_equal(np.concatenate(rc), d["rc_old"])


def test_lagrange_beam():
    d = load(BEAM)
    n = int(d["N_primal"])
    rc, dof_map, n_unique, _, _ = SC.periodic_remap(d["points"], d["cells"], 1)
    assert n_unique == n
    Psi, Dc = SC.rigid_body_rows(d["points"], dof_map, d["b_x_end"], d["b_dphi"], d["b_phi"], d["b_W"], rc)
    assert rel(Psi, d["Psi"]) < 1e-14 and rel(Dc, d["Dc"]) < 1e-14
    K = sp.csr_matrix(d["Dhh"]).toarray()           # the saved K as one element over every node
    V0 = make_solver("direct", J_euu=[(K[None], np.arange(n // 3)[None])], n_unique=n, C=Dc)(-d["Dhe"])
    assert rel(V0, d["V0"]) < 1e-9
    assert rel((d["Dee"] + V0.T @ d["Dhe"]) / float(d["omega"]), d["C_eff_EB"]) < 1e-10
    assert np.abs(Dc.T @ V0).max() < 1e-12 * np.abs(Dc).sum(0).max() * np.abs(V0).max()


def test_live_constraint_rows():
    G = sp.csr_matrix(np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    Gs, kept = SC.live_constraint_rows(G, ref=5.0)
    assert np.array_equal(kept, [0, 2])
    assert np.allclose(np.linalg.norm(Gs.toarray(), axis=1), 5.0)


# ---- msg: shell

def shell_npz(name):
    return read_dat(os.path.join(SHELL, name + ".dat"))


def tables(nn):
    """Basis tables of a surface element in the argument order of shell_constraint_rows."""
    t = M.shell_tables(nn)
    return t["dphi_dxi_qnp"], t["phi_qn"], t["W_q"]


def line_rows(z, n_model):
    """Rows of a line-element SG, its periodic nodes from periodic_remap with 6 dofs per node."""
    ax, cross = int(z["ax"]), [int(c) for c in z["cross"]]
    x_end, quad_nodes, h = M.line_strip(z["rx"], z["cells"], ax)
    if n_model == 1:
        nm = np.arange(len(z["rx"]))
    else:
        rc, dof_map, n, _, _ = SC.periodic_remap(z["rx"][:, cross], z["cells"], 3, ndof=6)
        nm = SC.reduced_node_map(dof_map, 6)
        assert np.array_equal(rc, nm[z["cells"]]) and n == 6 * (int(nm.max()) + 1)
    n = 6 * (int(nm.max()) + 1)
    r = SC.shell_constraint_rows(x_end, *tables(4), jnp.asarray(z["re3"]), nm[quad_nodes], n, n_model,
                                 (ax, cross[0], cross[1]), h, points=z["rx"], line=True)
    return r, nm, n


def test_shell_line_beam_rows():
    z = shell_npz("line_beam_iea_s10")
    r, _, n = line_rows(z, 1)
    E = r["n_drill"]
    assert E == len(z["cells"]) and r["C"].shape == (n, E + 4)
    assert rel(r["C"][:, :E], z["C_drill"]) <= 1e-12
    assert rel(r["C"][:, E:], z["C_avg"]) <= 1e-12
    assert rel(r["Cl"], z["Cl_drill"]) <= 1e-12
    assert rel(r["Ce"], z["Ce_drill"]) <= 1e-12
    assert rel(r["Psi"], z["Psi"]) <= 1e-14


def test_shell_line_solid_rows_and_law():
    """Periodic nodes equal the old map, rows equal the old rows, and the law of the old K, Dhe, Dee with the new
    rows equals the law with the old rows (direct solver with the rows as Lagrange columns)."""
    z = shell_npz("line_solid_deo_square")
    r, nm, n = line_rows(z, 3)
    assert np.array_equal(nm, z["node_master"])
    E = r["n_drill"]
    assert rel(r["C"][:, :E], z["C_drill"]) <= 1e-12
    assert rel(r["C"][:, E:], z["C_avg"]) <= 1e-12
    K = sp.csr_matrix(z["K"]).toarray()             # the saved K as one element over every node
    laws = []
    for C in (r["C"], sp.hstack([z["C_drill"], z["C_avg"]])):
        X = make_solver("direct", J_euu=[(K[None], np.arange(n // 6)[None])], n_unique=n, ndof=6, C=C)(-z["Dhe"])
        D = z["Dee"] + X.T @ z["Dhe"]
        laws.append(0.5 * (D + D.T))
    d = np.sqrt(np.diag(laws[1]))
    assert (np.abs(laws[0] - laws[1]) / np.outer(d, d)).max() <= 1e-10


def test_shell_surface_rows_mixed():
    z = shell_npz("surface_cross_mixed")
    cells = [None] * len(z["e3"])
    for idx, el in ((z["quad_idx"], z["quads"]), (z["tri_idx"], z["tris"])):
        for i, c in zip(idx, el):
            cells[i] = [int(v) for v in c]
    bt = M.shell_batches(cells, z["points"])
    red, dof_map, n, _, _ = SC.periodic_remap(z["points"], [b["cells"] for b in bt], 3, ndof=6)
    assert np.array_equal(SC.reduced_node_map(dof_map, 6), z["node_master"])
    assert [b["nn"] for b in bt] == [4, 3]
    keys = ("dphi_dxi_qnp", "phi_qn", "W_q")
    r = SC.shell_constraint_rows([b["x_end"] for b in bt], *([b[k] for b in bt] for k in keys),
                                 [jnp.asarray(z["e3"][b["idx"]]) for b in bt], red, n, 3)
    E = r["n_drill"]
    assert E == n // 6                              # one drilling row per reduced node
    # the node rows sum to the old element rows (partition of unity), the rigid rows hold the same total area
    assert rel(np.asarray(r["C"][:, :E].sum(axis=1)).ravel(), np.asarray(z["C_drill"].sum(axis=1)).ravel()) <= 1e-12
    assert rel(np.asarray(r["C"][:, E:].sum(axis=0)).ravel(), np.asarray(z["C_avg"].sum(axis=0)).ravel()) <= 1e-12
    Cs, kept = SC.live_constraint_rows(r["C"].T, ref=1.0)
    assert len(kept) == E + 3 and Cs.shape == (E + 3, n)


def test_shell_drill_rows_surface_and_line():
    """One element: the node rows of a surface element sum to the line element row on its strip, a rigid rotation
    about the normal (w = t n x x, om = t n) leaves every int_e N_a DR dA = 0, and the beam row has no macro part
    along g11, k2, k3."""
    t = M.shell_tables(4)
    a = (t["phi_qn"], t["dphi_dxi_qnp"], t["W_q"], (0, 1, 2))
    x = jnp.array([[0.0, 0, 0], [1, 0.1, 0], [1.2, 1, 0.05], [0.1, 0.9, -0.03]])
    e3 = jnp.array([0.0, 0.0, 1.0])
    Ch = np.asarray(SC._drill_surface(x, e3, *a))
    Chl, Cl, Ce = (o[0] for o in SC._drill_beam(x, e3, *a, True))     # one row (P0) on a 2-node strip
    assert Ch.shape == (4, 24) and rel(Ch.sum(axis=0), np.asarray(Chl)) <= 1e-14
    assert Cl.shape == (24,) and float(Ce[0]) == float(Ce[2]) == float(Ce[3]) == 0.0
    # beam model on a surface element of a 3-D segment: one row per node, the node rows sum to the strip row
    Chn, Cln, Cen = (np.asarray(o) for o in SC._drill_beam(x, e3, *a, False))
    assert Chn.shape == (4, 24) and Cln.shape == (4, 24) and Cen.shape == (4, 4)
    assert rel(Chn, Ch) <= 1e-14 and rel(Cln.sum(axis=0), np.asarray(Cl)) <= 1e-14
    assert rel(Cen.sum(axis=0), np.asarray(Ce)) <= 1e-14
    flat = x.at[:, 2].set(0.0)
    u = np.zeros((4, 6))
    u[:, 0], u[:, 1], u[:, 5] = -np.asarray(flat)[:, 1], np.asarray(flat)[:, 0], 1.0
    row = np.asarray(SC._drill_surface(flat, e3, *a))
    assert np.abs(row @ u.ravel()).max() <= 1e-14 * np.abs(row).max()
