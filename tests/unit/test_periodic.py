"""Tests of the periodicity check (adjust and stay periodic), the periodic map, the .ech file, the boundary SGs and the
Dirichlet values of the aperiodic route.

DATA:  tests/unit/data/aperiodic: reference.dat (old periodic maps, the old S13 law and end nodes, the old shell end
       sections, all made once by the OLD code) and the yaml inputs they came from
"""
import struct
assert struct.calcsize("P") == 8

import os                                         # noqa: E402

import numpy as np                                # noqa: E402
import pytest                                     # noqa: E402
import scipy.sparse as sp                         # noqa: E402

import jax                                        # noqa: E402

from opensg import sg_constraints as SC           # noqa: E402
from opensg.sg_mesh import solid_end_faces   # noqa: E402
from opensg.sg_utilities import read_sg           # noqa: E402
from opensg.sg_write import write_ech             # noqa: E402
from conftest import read_dat                     # noqa: E402

jax.config.update("jax_enable_x64", True)

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "aperiodic")
REF = read_dat(os.path.join(DATA, "reference.dat"))
N = 20                  # box of N^3 hex8 elements, (N + 1)^2 = 441 nodes per face
SPACING = 1.0 / N


def _cells(path):
    cells = read_sg(os.path.join(DATA, path))["cells"]
    return [np.array([c for c in cells if len(c) == n]) for n in sorted({len(c) for c in cells})]


def _box(n=N):
    g = np.linspace(0.0, 1.0, n + 1)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    nid = np.arange((n + 1) ** 3).reshape(n + 1, n + 1, n + 1)
    i, j, k = [a.ravel() for a in np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")]
    hexes = np.column_stack([nid[i, j, k], nid[i + 1, j, k], nid[i + 1, j + 1, k], nid[i, j + 1, k],
                             nid[i, j, k + 1], nid[i + 1, j, k + 1], nid[i + 1, j + 1, k + 1], nid[i, j + 1, k + 1]])
    return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]), hexes, nid


def _spread(nid, m, side=N):
    """m interior nodes of the x face at index side, spread over the face."""
    return np.array([nid[side, j, k] for j in range(2, N - 1, 4) for k in range(2, N - 1, 4)])[:m]


@pytest.mark.parametrize("tag, yml", [("S10", "S10_f1_prism_periodic.yaml"), ("S12", "S12_cube_bilayer.yaml"),
                                      ("S18", "S18_R01_square_pack_2d.yaml")])
def test_map_equals_old(tag, yml):
    pts, n_model = REF[tag + "_points"], int(REF[tag + "_n_model"])
    _, dof_map, _, rep, moved = SC.periodic_remap(pts, _cells(yml), n_model)
    assert np.array_equal(dof_map, REF[tag + "_dof_map"]) and np.array_equal(moved, pts)
    assert all(r["decision"] == "periodic" and not r["adjusted"] for r in rep.values())


@pytest.mark.parametrize("m, move, periodic", [(4, 0.3, True), (8, 0.05, True), (13, 0.05, False)])
def test_share_of_displaced_nodes(recwarn, tmp_path, m, move, periodic):
    """1 %, 2 % and 3 % of the 441 nodes of the x = 1 face moved in the face (0.3 h: one-to-one matching,
    0.05 h: pairing window)."""
    pts, hexes, nid = _box()
    moved = _spread(nid, m)
    p = pts.copy()
    p[moved, 1] += move * SPACING
    rep = SC.detect_periodicity(p, hexes, (0, 1, 2), ech="box.ech")
    out = "\n".join(str(w.message) for w in recwarn)
    r = rep[0]
    assert [rep[a]["decision"] for a in (1, 2)] == ["periodic", "periodic"]
    if periodic:
        assert r["decision"] == "periodic" and sorted(a["node"] for a in r["adjusted"]) == sorted(moved)
        assert "%d of 441 face nodes adjusted" % m in out and "see box.ech" in out
        assert max(a["move_h"] for a in r["adjusted"]) == pytest.approx(move / (1.0 - move))   # h = (1 - move) x spacing
        assert np.array_equal(p, pts)            # detect_periodicity moved the nodes in p itself
        _, dof_map, _, _, new2 = SC.periodic_remap(p, hexes, 3, report=rep)
        _, ref_map, _, _, _ = SC.periodic_remap(pts, hexes, 3)
        assert np.array_equal(dof_map, ref_map) and np.array_equal(new2, pts)
        ech = open(write_ech(str(tmp_path / "box.ech"), rep)).read()
        assert all(("%10d" % (k + 1)) in ech for k in moved) and "x1 adjusted nodes (%d)" % m in ech
    else:
        assert r["decision"] == "aperiodic" and not r["nearly"] and not r["unmatched"]
        assert r["reason"].startswith("%d of 441 face nodes are off" % m)
        assert "WARNING" not in out and "nearly periodic" not in out


def test_whole_face_twist_is_aperiodic(recwarn, tmp_path):
    """Every node of the x = 1 face off its partner (more than 2 %): aperiodic, no warning, no node rows."""
    pts, hexes, nid = _box()
    hi = nid[N].ravel()
    t = 1e-3
    y, z = pts[hi, 1] - 0.5, pts[hi, 2] - 0.5
    p = pts.copy()
    p[hi, 1], p[hi, 2] = 0.5 + np.cos(t) * y - np.sin(t) * z, 0.5 + np.sin(t) * y + np.cos(t) * z
    rep = SC.detect_periodicity(p, hexes, (0, 1, 2))
    r = rep[0]
    assert r["decision"] == "aperiodic" and not r["nearly"] and not r["unmatched"]
    assert r["reason"].startswith("440 of 441 face nodes are off")
    assert "nearly periodic" not in "\n".join(str(w.message) for w in recwarn)
    assert "unmatched nodes" not in open(write_ech(str(tmp_path / "twist.ech"), rep)).read()


def test_swept_taper_is_aperiodic():
    pts, hexes, _ = _box()
    p = pts.copy()
    p[:, 1] += 0.3 * pts[:, 0]
    r = SC.detect_periodicity(p, hexes, SC.macro_axes(3, 3), verbose=False)[0]
    assert r["decision"] == "aperiodic" and not r["nearly"] and not r["unmatched"]
    assert (r["n_lo"], r["n_hi"]) == (441, 441) and "bounding boxes differ by 0.3" in r["reason"]


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_nodes_slightly_off_the_face_plane(sign):
    """4 nodes of the x = 0 face moved 0.05 h along the normal: face nodes, moved back onto the plane, named by their
    own ids."""
    pts, hexes, nid = _box()
    moved = _spread(nid, 4, side=0)
    p = pts.copy()
    p[moved, 0] += sign * 0.05 * SPACING
    rep = SC.detect_periodicity(p, hexes, (0, 1, 2), verbose=False)
    r = rep[0]
    assert r["decision"] == "periodic" and sorted(a["node"] for a in r["adjusted"]) == sorted(moved)
    assert all(a["new"][0] == 0.0 for a in r["adjusted"])
    assert np.array_equal(p, pts)                # detect_periodicity moved the nodes in p itself


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_nodes_far_off_the_face_plane_named(tmp_path, recwarn, sign):
    pts, hexes, nid = _box()
    moved = _spread(nid, 4)
    p = pts.copy()
    p[moved, 0] += sign * 0.3 * SPACING
    r = SC.detect_periodicity(p, hexes, (0, 1, 2))[0]
    assert r["decision"] == "aperiodic" and (r["n_lo"], r["n_hi"]) == (441, 437) and r["nearly"]
    assert sorted(u["node"] for u in r["unmatched"]) == sorted(moved)
    assert "nearly periodic" in "\n".join(str(w.message) for w in recwarn)
    ech = open(write_ech(str(tmp_path / "off.ech"), {0: r})).read()
    assert all(("%10d" % (m + 1)) in ech for m in moved)


def test_edge_node_outside_the_other_box():
    """An edge node of the x = 1 face moved 0.3 h outward in y (outside the x = 0 face's box): named and adjusted."""
    pts, hexes, nid = _box()
    node = nid[N, 0, 7]
    p = pts.copy()
    p[node, 1] -= 0.3 * SPACING
    rep = SC.detect_periodicity(p, hexes, (0, 1, 2), verbose=False)
    assert rep[0]["decision"] == "periodic" and [a["node"] for a in rep[0]["adjusted"]] == [node]
    assert all(rep[a]["decision"] == "periodic" and not rep[a]["adjusted"] for a in (1, 2))


def test_move_that_inverts_an_element():
    """A tet whose four nodes lie in the plane y = 0.5 when the mesh is periodic: the x = 1 node sits 0.3 h above
    it, its partner 0.3 h below, so the move onto the partner's image turns the tet inside out."""
    pts, hexes, nid = _box()
    a, partner = nid[N, 10, 10], nid[0, 10, 10]
    tet = np.array([[a, nid[N - 1, 10, 10], nid[N - 1, 10, 11], nid[N, 10, 11]]])
    p = pts.copy()
    p[a, 1] += 0.3 * SPACING
    p[partner, 1] -= 0.3 * SPACING
    r = SC.detect_periodicity(p, [hexes, tet], (0, 1, 2), verbose=False)[0]
    assert r["decision"] == "aperiodic" and "invert" in r["reason"]
    assert [(u["node"], u["partner"]) for u in r["unmatched"]] == [(a, partner)]
    p[a, 1] = 0.5 + 0.1 * SPACING                    # both above the plane: the tet keeps half its volume
    p[partner, 1] = 0.5 + 0.05 * SPACING
    assert SC.detect_periodicity(p, [hexes, tet], (0, 1, 2), verbose=False)[0]["decision"] == "periodic"


def test_leftovers_without_a_partner(monkeypatch):
    """Two x = 1 nodes nearest the same x = 0 node: the one-to-one matching gives the second one a move longer than
    its local spacing (aperiodic, named), and with one candidate per node no one-to-one pairing exists."""
    pts, hexes, nid = _box()
    a, b = nid[N, 10, 7], nid[N, 11, 7]
    p = pts.copy()
    p[a, 1] += 0.2 * SPACING
    p[b, 1] -= 0.55 * SPACING
    r = SC.detect_periodicity(p, hexes, (0,), verbose=False)[0]
    assert r["decision"] == "aperiodic" and "larger than the local spacing" in r["reason"]
    assert [u["node"] for u in r["unmatched"]] == [b]
    monkeypatch.setattr(SC, "MATCH_K", 1)
    r = SC.detect_periodicity(p, hexes, (0,), verbose=False)[0]
    assert r["decision"] == "aperiodic" and r["reason"].startswith("no one-to-one pairing")
    assert sorted(u["node"] for u in r["unmatched"]) == sorted([a, b])


def test_unit_invariance_and_mesh_axes(recwarn):
    """The same decision in mm and m, and the direction named by the yaml mesh axis."""
    pts, hexes, nid = _box()
    moved = _spread(nid, 4)
    p = pts.copy()
    p[moved, 1] += 0.3 * SPACING
    reps = [SC.detect_periodicity(s * p, hexes, (0,), mesh_axes=(2, 0, 1)) for s in (1.0, 1000.0)]
    out = "\n".join(str(w.message) for w in recwarn)
    assert [a["node"] for a in reps[0][0]["adjusted"]] == [a["node"] for a in reps[1][0]["adjusted"]]
    assert reps[0][0]["max_move_h"] == pytest.approx(reps[1][0]["max_move_h"], rel=1e-12)
    assert out.count("periodic along x3: 4 of 441 face nodes adjusted") == 2


def test_header_and_two_aperiodic_directions():
    pts, hexes, _ = _box(8)
    r = SC.detect_periodicity(pts, hexes, (0, 1, 2), aperiodic=1, verbose=False)
    assert r[0]["forced"] and [r[a]["decision"] for a in (0, 1, 2)] == ["aperiodic", "periodic", "periodic"]
    tap = pts.copy()
    tap[:, 1:] *= (1.0 + 0.2 * pts[:, 0] + 0.2 * pts[:, 1])[:, None]
    r = SC.detect_periodicity(tap, hexes, (0, 1, 2), verbose=False)
    assert [r[a]["decision"] for a in (0, 1)] == ["aperiodic", "aperiodic"]


def test_dirichlet_lift_restores_partitioned_solve():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((12, 12))
    K = sp.csr_matrix(A @ A.T + 12 * np.eye(12))
    B = rng.standard_normal((12, 2))
    dep, faces = SC.boundary_values([np.arange(6.0).reshape(6, 1) * [1.0, -1.0]], [np.array([0, 3])], 3)
    free = np.setdiff1d(np.arange(12), dep)
    Kd = K.toarray()
    X_ref = np.zeros((12, 2))
    X_ref[dep] = faces
    X_ref[free] = np.linalg.solve(Kd[np.ix_(free, free)], B[free] - Kd[np.ix_(free, dep)] @ faces)
    Bl = SC.dirichlet_lift(K, B, dep, faces)
    Kp = Kd.copy()
    Kp[dep, :] = 0.0
    Kp[:, dep] = 0.0
    Kp[dep, dep] = 1.0
    Bl[dep] = 0.0
    X = SC.restore_dirichlet(np.linalg.solve(Kp, Bl), dep, faces)
    assert np.allclose(X, X_ref, rtol=0, atol=1e-12)
    assert np.array_equal(SC.reduced_node_map(np.arange(12)), np.arange(4))


def test_s13_segment_route():
    homo = pytest.importorskip("opensg.sg_homo")
    r = homo.msg_homo(os.path.join(DATA, "S13_comp_rect_mixed.yaml"))
    rel = lambda a, b: np.abs(a - b).max() / np.abs(b).max()
    assert rel(np.asarray(r["const_law"]), REF["S13_C_eff"]) < 1e-10


def test_solid_end_faces_kinds():
    sg = read_sg(os.path.join(DATA, "S13_comp_rect_mixed.yaml"))
    pts = np.asarray(sg["nodes"], float)[:, [2, 0, 1]]
    lo = np.flatnonzero(pts[:, 0] == pts[:, 0].min())
    hi = np.flatnonzero(pts[:, 0] == pts[:, 0].max())
    L, R = solid_end_faces(pts, sg["cells"], 0, lo, hi)
    assert np.array_equal(L["nodes"], REF["S13_L_node2seg"]) and L["points"].shape[1] == 2
    assert sum(L["kinds"].values()) == len(L["cells"]) == len(L["parent"])


# ---- element batches: orientation, cached tables, degenerate elements

def test_build_batches_orients_every_element():
    import jax.numpy as jnp
    from opensg import sg_mesh as M
    pts = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [2, 0, 0], [2, 1, 0], [1, 2, 0]])
    tets = [[0, 1, 2, 3], [0, 2, 1, 3], [1, 5, 6, 4], [1, 6, 5, 4]]          # two tets and their mirrored lists
    quads = [[0, 1, 4, 2], [0, 2, 4, 1]]
    for cells, n_sg, x in ((tets, 3, pts), (quads, 2, pts[:, :2]), ([[0, 1], [5, 1]], 1, pts[:, :1])):
        b = M.build_batches(cells, jnp.asarray(x), n_sg)[0]
        J = np.einsum("end,qnp->eqdp", np.asarray(b["x_end"]), np.asarray(b["dphi_dxi_qnp"]))
        assert (np.linalg.det(J) > 0).all()
    assert M.fe_tables(3, 10) is M.fe_tables(3, 10)


def test_degenerate_element_names_the_input_element():
    from opensg import sg_mesh as M
    pts = np.array([[0., 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0]])
    with pytest.raises(ValueError, match="degenerate 4-node element 7 of the input"):
        M.check_element_edges(pts, [[0, 1, 2, 3]], [7])
    with pytest.raises(ValueError, match="line element 1 of the input .* distinct coordinates"):
        M.line_strip(pts, np.array([[0, 1], [1, 2], [2, 4]]), 2)
