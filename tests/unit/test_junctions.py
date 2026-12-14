"""test_junctions.py -- wall junctions of line-element shell SGs: links, rigid modes, PARDISO against SuperLU.

box:     square box of 4 walls, 3-node elements, OML reference, isotropic wall
"""
import struct
assert struct.calcsize("P") == 8

import jax
jax.config.update("jax_enable_x64", True)
import numpy as np

from opensg.sg_constraints import rigid_link_rows
from opensg.sg_homo import homo_shell
from opensg.sg_mesh import line_junctions
from opensg.sg_types import SG

E, NU, T = 70e9, 0.3, 0.05


def box(ref, solver="direct"):
    """In: ref wall reference.  Out: SG dict of a unit box, 2 elements of 3 nodes per side, e3 inward."""
    c = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    nodes, cells, orient = [], [], []
    nrm = [(0, 1), (-1, 0), (0, -1), (1, 0)]
    for s in range(4):
        a, b = c[s], c[(s + 1) % 4]
        for k in range(4):
            nodes.append(a + (b - a) * k / 4)
    nodes = np.column_stack([np.array(nodes), np.zeros(16)])
    for s in range(4):
        for j in range(2):
            i0 = 4 * s + 2 * j
            cells.append([i0, (i0 + 2) % 16, i0 + 1])
            n3 = np.array([nrm[s][0], nrm[s][1], 0.0])
            e1 = np.array([0.0, 0.0, 1.0])
            orient.append(np.concatenate([e1, np.cross(n3, e1), n3]))
    G = E / (2 * (1 + NU))
    return SG(msg="shell", header=dict(n_model=1, refined=0, reference=ref, solver=solver), nodes=nodes,
                cells=cells, orientation=np.array(orient),
                sections=[{"type": "shell", "elementSet": "w", "layup": [["iso", T, 0.0]]}],
                materials=[{"name": "iso", "elastic": {"E": [E] * 3, "G": [G] * 3, "nu": [NU] * 3}}],
                sets={"element": [{"name": "w", "labels": list(range(1, 9))}]})


def test_links_and_rigid_modes():
    """4 corners, one link each, every wall end slid T / 2 along its wall, the rows vanish on the rigid modes."""
    sg = box(0.0)
    pts, cells, links, r, clamped = line_junctions(sg["nodes"], np.array([[c[0], c[2], c[1]] for c in sg["cells"]]),
                                                   sg["orientation"][:, 6:9], np.full(8, 0.5 * T), np.zeros(8, int))
    assert len(links) == 4 and clamped == 0
    assert np.allclose(np.unique(np.round(pts[links[:, 1], :2], 12)), [0.0, 0.025, 0.975, 1.0])   # T / 2 along a wall
    n = 6 * len(pts)
    Psi = np.zeros((n, 4))
    for k in range(3):
        Psi[k::6, k] = 1.0
    Psi[1::6, 3], Psi[2::6, 3], Psi[3::6, 3] = -pts[:, 1], pts[:, 0], 1.0
    C = rigid_link_rows(links, r, n, (2, 0, 1)).toarray()
    assert np.linalg.matrix_rank(C) == 24
    assert np.abs(C.T @ Psi).max() < 1e-14


def test_box_oml_equals_centre_and_superlu():
    """OML box (side 1) = centre box of the same solid (side 0.95), PARDISO = SuperLU, GJ near Bredt."""
    L = homo_shell(box(0.0), 1, 0, "direct")["const_law"]
    Ls = homo_shell(box(0.0), 1, 0, "superlu")["const_law"]
    sg = box(0.5)
    sg["nodes"][:, :2] = 0.025 + 0.95 * sg["nodes"][:, :2]
    Lc = homo_shell(sg, 1, 0, "direct")["const_law"]
    assert np.abs(L - Ls).max() < 1e-12 * np.abs(L).max()
    assert np.abs(L - Lc).max() < 1e-12 * np.abs(L).max()
    G = E / (2 * (1 + NU))
    assert abs(L[1, 1] / (G * T * 0.95 ** 3) - 1) < 0.01
