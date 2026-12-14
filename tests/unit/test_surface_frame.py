"""test_surface_frame.py -- surface shell elements take their in-plane frame from the yaml orientation (e1 projected on
the tangent plane, e2 = n x e1): a flat angle-ply wall gives one law for a quad mesh, its split triangles and every
node order, equal to the plane-stress law of its layup.

tmp_path:  pytest folder of the generated yamls
"""
import numpy as np
import yaml

import opensg.sg_homo as H
from opensg.sg_utilities import layup_sgs, read_sg

MAT = {"name": "cfrp", "density": 1600.0,
       "elastic": {"E": [140e9, 10e9, 10e9], "G": [5e9, 5e9, 3.5e9], "nu": [0.3, 0.3, 0.4]}}
T_PLY, ANGLES = 0.0125, (30.0, -60.0, 15.0)


def _flat(path, tri, shift, rev):
    """flat wall [0,1]^2, 2 x 2 quads or each quad split into [c0 c1 c2] [c0 c2 c3], node order turned by shift"""
    nid = lambda i, j: j * 3 + i
    cells = []
    for j in range(2):
        for i in range(2):
            c = [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
            cells += [[c[0], c[1], c[2]], [c[0], c[2], c[3]]] if tri else [c]
    cells = [(c[::-1] if rev else c) for c in cells]
    cells = [c[shift:] + c[:shift] for c in cells]
    Y = {"msg": "shell", "n_model": 3, "refined": 0, "omega": T_PLY * len(ANGLES),
         "solver": "direct", "nodes": ["%r %r 0.0" % (i / 2, j / 2) for j in range(3) for i in range(3)],
         "elements": [" ".join(str(v + 1) for v in c) for c in cells],
         "orientation": [[1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]] * len(cells), "materials": [MAT],
         "sections": [{"elementSet": "layup_0", "type": "shell", "layup": [["cfrp", T_PLY, a] for a in ANGLES]}],
         "sets": {"element": [{"name": "layup_0", "labels": list(range(1, len(cells) + 1))}]}}
    with open(path, "w") as f:
        yaml.safe_dump(Y, f, default_flow_style=None, sort_keys=False)
    return str(path)


def test_frame_from_orientation(tmp_path, monkeypatch):
    detect = H.detect_periodicity
    monkeypatch.setattr(H, "detect_periodicity",           # the flat wall: periodic along x1, x2 only
                        lambda p, c, axes, *a, **k: detect(p, c, (0, 1) if (a[0] if a else k.get("ndof")) == 6 else axes,
                                                           *a, **k))
    C1 = np.asarray(H.homo_solid(layup_sgs(read_sg(_flat(tmp_path / "w.yaml", False, 0, False)), 0.0)[0], 3, 0,
                                 "direct")["const_law"])
    a, b = [0, 1, 5], [2, 3, 4]
    exact = C1[np.ix_(a, a)] - C1[np.ix_(a, b)] @ np.linalg.solve(C1[np.ix_(b, b)], C1[np.ix_(b, a)])
    laws = [np.asarray(H.msg_homo(_flat(tmp_path / ("f%d%d%d.yaml" % (tri, s, rev)), tri, s, rev))["const_law"])
            for tri in (False, True) for s, rev in ((0, False), (1, False), (0, True))]
    for L in laws:
        assert np.max(np.abs(L[np.ix_(a, a)] - exact)) <= 1e-12 * np.max(np.abs(exact))
        assert np.max(np.abs(L - laws[0])) <= 1e-12 * np.max(np.abs(laws[0]))
