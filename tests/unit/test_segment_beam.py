"""Tests of the beam law (n_model 1, refined 1) of a 3-D shell segment of surface elements, periodic along its axis.

The segment: a thin isotropic circular tube, the 3-node line elements of a cross-section extruded along the beam axis
as 9-node quads, wall reference 0.5 (mid-surface). Checks: the beam axis found from the mesh, the drilling and rigid
rows, the law against the line-element route of the same contour and against the thin-wall closed form, and the law
unchanged by the segment length, the elements along the axis and the mesh axis that carries the beam axis.
"""
import struct
assert struct.calcsize("P") == 8

import numpy as np                                # noqa: E402

import jax                                        # noqa: E402
import jax.numpy as jnp                           # noqa: E402

from opensg import sg_constraints as SC           # noqa: E402
from opensg import sg_mesh as M                   # noqa: E402
from opensg.sg_homo import homo_shell             # noqa: E402
from opensg.sg_types import SG                    # noqa: E402

jax.config.update("jax_enable_x64", True)

R, T, E, NU = 1.0, 0.01, 70e9, 0.3
G = E / (2 * (1 + NU))


def tube(n_el):
    """Line-element tube in the (x, y) plane, beam axis z: nodes, cells [a, b, mid], orientation rows e1 e2 e3."""
    q = 2 * n_el
    th = 2 * np.pi * np.arange(q) / q
    nodes = np.stack([R * np.cos(th), R * np.sin(th), 0 * th], 1)
    cells, orient = [], []
    for e in range(n_el):
        cells.append([2 * e, (2 * e + 2) % q, 2 * e + 1])
        tm = 2 * np.pi * (e + 0.5) / n_el
        e3 = np.array([np.cos(tm), np.sin(tm), 0.0])
        e1 = np.array([0.0, 0.0, 1.0])
        orient.append(np.concatenate([e1, np.cross(e3, e1), e3]))
    return nodes, cells, np.array(orient)


def sg_dict(nodes, cells, orient):
    return SG(msg="shell", header=dict(n_model=1, refined=1, reference=0.5), nodes=nodes, cells=cells,
                orientation=orient, sections=[{"type": "shell", "elementSet": "wall", "layup": [["iso", T, 0.0]]}],
                materials=[{"name": "iso", "elastic": {"E": [E] * 3, "G": [G] * 3, "nu": [NU] * 3}}],
                sets={"element": [{"name": "wall", "labels": list(range(1, len(cells) + 1))}]})


def segment(n_el, n_ax=1, length=0.2, turn=False):
    """The tube extruded along z as 9-node quads, n_ax elements along z. turn: mesh axes (x, y, z) -> (y, z, x),
    the beam axis along mesh x, the cross-section axes in the same order."""
    nodes, cells, orient = tube(n_el)
    V = len(nodes)
    X = np.concatenate([nodes + [0.0, 0.0, length * k / (2 * n_ax)] for k in range(2 * n_ax + 1)])
    quads, ori = [], []
    for k in range(n_ax):
        l0, l1, l2 = 2 * k * V, (2 * k + 1) * V, (2 * k + 2) * V
        for (a, b, m), o in zip(cells, orient):
            quads.append([a + l0, b + l0, b + l2, a + l2, m + l0, b + l1, m + l2, a + l1, m + l1])
            ori.append(o)
    ori = np.array(ori)
    if turn:
        X, ori = X[:, [2, 0, 1]], ori.reshape(-1, 3, 3)[:, :, [2, 0, 1]].reshape(-1, 9)
    return sg_dict(X, quads, ori)


def scaled(A, B):
    d = np.sqrt(np.abs(np.diag(B)))
    return float((np.abs(A - B) / np.outer(d, d)).max())


def test_segment_axis():
    sg = segment(8)
    assert M.segment_axis(sg["nodes"], sg["cells"]) == 2
    assert M.segment_axis(segment(8, turn=True)["nodes"], sg["cells"]) == 0
    flat = np.array([[x, y, 0.0] for y in (0.0, 1.0, 2.0) for x in (0.0, 1.0, 2.0)])
    plate = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]]
    try:
        M.segment_axis(flat, plate)
    except ValueError as e:
        assert "axes found" in str(e)
    else:
        raise AssertionError("a flat plate has no single beam axis")


def test_segment_rows():
    """One drilling row per reduced node and the 4 rigid rows (3 translations, twist), live and independent."""
    sg = segment(8)
    X = np.asarray(sg["nodes"])
    bt = M.shell_batches(sg["cells"], X)
    rep = SC.detect_periodicity(X, [b["cells"] for b in bt], (2,), 6, verbose=False)
    red, dof_map, n, _, _ = SC.periodic_remap(X, [b["cells"] for b in bt], 3, report=rep, ndof=6)
    assert rep[2]["decision"] == "periodic" and n == 6 * 2 * 16          # two node layers left of three
    pts = np.zeros((n // 6, 3))
    pts[SC.reduced_node_map(dof_map, 6)] = X
    e3 = np.asarray(sg["orientation"])[:, 6:9]
    keys = ("x_end", "dphi_dxi_qnp", "phi_qn", "W_q")
    r = SC.shell_constraint_rows(*([b[k] for b in bt] for k in keys), [jnp.asarray(e3[b["idx"]]) for b in bt], red, n,
                                 1, (2, 0, 1), 1.0, points=pts, line=False)
    nd = r["n_drill"]
    assert nd == n // 6 and r["C"].shape == (n, nd + 4) and r["Cl"].shape == (n, nd) and r["Ce"].shape == (nd, 4)
    Cs, kept = SC.live_constraint_rows(r["C"].T, ref=1.0)
    assert len(kept) == nd + 4
    assert np.linalg.matrix_rank(Cs.toarray()) == nd + 4
    # the rigid modes leave the drilling rows at zero: a rigid twist about the beam axis is no drilling
    assert np.abs(r["C"][:, :nd].T @ r["Psi"]).max() <= 1e-12 * abs(r["C"][:, :nd]).max()


def test_segment_tube_against_line_and_closed_form():
    seg = homo_shell(segment(16), 1, 1, "direct")["const_law"]
    nodes, cells, orient = tube(16)
    line = homo_shell(sg_dict(nodes, cells, orient), 1, 1, "direct")["const_law"]
    ref = np.diag([2 * np.pi * R * T * E, np.pi * R * T * G * (1 + T * T / 6), np.pi * R * T * G * (1 + T * T / 6),
                   2 * np.pi * R ** 3 * T * G * (1 + T * T / 4), np.pi * R ** 3 * T * E + np.pi * R * E * T ** 3 / 12,
                   np.pi * R ** 3 * T * E + np.pi * R * E * T ** 3 / 12])
    assert np.abs(seg - seg.T).max() < 1e-12 * np.abs(seg).max()
    assert np.linalg.eigvalsh(seg).min() > 0.0
    assert scaled(seg, line) < 1e-4, scaled(seg, line)
    assert scaled(seg, ref) < 1e-3, scaled(seg, ref)


def test_segment_law_does_not_depend_on_the_axial_mesh():
    base = homo_shell(segment(8), 1, 1, "direct")["const_law"]
    for sg in (segment(8, n_ax=2, length=0.5), segment(8, turn=True)):
        assert scaled(homo_shell(sg, 1, 1, "direct")["const_law"], base) < 1e-9
