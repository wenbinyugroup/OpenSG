"""sg_mesh.py -- basis and quadrature tables, basix node order, element batches of mixed meshes and the boundary SGs of an aperiodic direction.

points:        node coordinates (V, d), shell: (V, 3), also the contour of a line-element SG
cells:         element node ids in gmsh order, a list may mix element types (E, N)
ids:           input element id (0-based) of each row of cells (E,)
axes:          macro directions, columns of points (k,)
lo_nodes:      parent nodes of the low end face (n,), the low end cross-section of a shell segment
hi_nodes:      parent nodes of the high end face (n,), the high end cross-section of a shell segment

solid:
n_sg:          SG dimension 1 | 2 | 3 (int)
nn:            nodes per element (int)
hi:            quadrature of degree 2p+2 instead of 6 (p > 1) or 2 (bool)
axis:          aperiodic direction, column of points (int)

shell:
ax:            beam axis index (int)
e3:            wall normal of each line element (E, 3)
offset:        distance of each element's wall mid-surface from its reference line along e3 (E,)
sec:           section of each element (E,)
"""
from collections import Counter
from functools import lru_cache

import numpy as np

import jax.numpy as jnp

from fe_jax.basis_quadrature import (CellType, ElementFamily,
                                     FiniteElementType, LagrangeVariant,
                                     QuadratureType,
                                     eval_basis_and_derivatives,
                                     get_quadrature)
from fe_jax.setup import mesh_to_jax

EDGE_RTOL = 1e-9    # shortest element edge allowed, relative to the longest edge of its element

_CELL_BASIS = {
    1: {2: (CellType.interval, 1), 3: (CellType.interval, 2),
        4: (CellType.interval, 3), 5: (CellType.interval, 4)},
    2: {3: (CellType.triangle, 1), 4: (CellType.quadrilateral, 1),
        6: (CellType.triangle, 2), 9: (CellType.quadrilateral, 2)},
    3: {4: (CellType.tetrahedron, 1), 8: (CellType.hexahedron, 1),
        10: (CellType.tetrahedron, 2)},
}

_BASIX_ORDER = {
    (2, 4): [0, 1, 3, 2],
    (2, 6): [0, 1, 2, 4, 5, 3],
    (2, 9): [0, 1, 3, 2, 4, 7, 5, 6, 8],
    (3, 8): [0, 1, 3, 2, 4, 5, 7, 6],
    (3, 10): [0, 1, 2, 3, 8, 9, 5, 7, 6, 4],
}

# corner edges from node 0 that span the element, and the node order of the mirrored element (gmsh order)
_SPAN = {(1, 2): [1], (1, 3): [1], (1, 4): [1], (1, 5): [1], (2, 3): [1, 2], (2, 4): [1, 3], (2, 6): [1, 2],
         (2, 9): [1, 3], (3, 4): [1, 2, 3], (3, 8): [1, 3, 4], (3, 10): [1, 2, 3]}
_FLIP = {(1, 2): [1, 0], (1, 3): [1, 0, 2], (1, 4): [1, 0, 3, 2], (1, 5): [1, 0, 4, 3, 2],
         (2, 3): [0, 2, 1], (2, 4): [0, 3, 2, 1], (2, 6): [0, 2, 1, 5, 4, 3], (2, 9): [0, 3, 2, 1, 7, 6, 5, 4, 8],
         (3, 4): [0, 2, 1, 3], (3, 8): [0, 3, 2, 1, 4, 7, 6, 5], (3, 10): [0, 2, 1, 3, 6, 5, 4, 7, 9, 8]}


@lru_cache(maxsize=None)
def fe_tables(n_sg, nn, hi=False):
    """In:  n_sg, nn, hi
    Out: phi_qn (Q, N), dphi_dxi_qnp (Q, N, p), W_q (Q,), computed once per element type."""
    try:
        ctype, bdeg = _CELL_BASIS[n_sg][nn]
    except KeyError:
        raise ValueError("unsupported %dD element with %d nodes" % (n_sg, nn))
    fe = FiniteElementType(
        cell_type=ctype, family=ElementFamily.P, basis_degree=bdeg,
        lagrange_variant=LagrangeVariant.equispaced,
        quadrature_type=QuadratureType.Default,
        quadrature_degree=(2 * bdeg + 2) if hi else
                          (6 if bdeg > 1 else 2))
    xi_qp, W_q = get_quadrature(fe_type=fe)
    phi_qn, dphi_dxi_qnp = eval_basis_and_derivatives(fe_type=fe,
                                                      xi_qp=xi_qp)
    return phi_qn, dphi_dxi_qnp, W_q


def to_basix_order(cells, n_sg, nn):
    """In:  cells (E, nn), n_sg, nn
    Out: (E, nn) in basix node order."""
    perm = _BASIX_ORDER.get((n_sg, nn))
    return cells if perm is None else cells[:, jnp.array(perm)]


def orient_cells(cells, points, n_sg, nn):
    """In:  cells (E, nn) gmsh order, points (V, n_sg), n_sg, nn
    Out: (E, nn) with every element mirrored that has a negative Jacobian (the kernel uses the signed det J)."""
    cells = np.asarray(cells, np.int64)
    x = np.asarray(points, float)[cells]
    neg = np.linalg.det(x[:, _SPAN[(n_sg, nn)]] - x[:, :1]) < 0
    if neg.any():
        cells = cells.copy()
        cells[neg] = cells[neg][:, _FLIP[(n_sg, nn)]]
    return cells


def type_groups(cells):
    """In: cells list (gmsh order).  Out: list of (E_k, N_k) int64 connectivity, one per node count."""
    lens = np.array([len(c) for c in cells])
    return [np.array([c for c in cells if len(c) == k], np.int64) for k in sorted(set(lens.tolist()))]


def sg_measure(points, axes):
    """In: points (V, d), axes.  Out: SG length, area or volume over those axes (1.0 for none)."""
    pts = np.asarray(points, float)
    return float(np.prod([np.ptp(pts[:, a]) for a in axes])) if axes else 1.0


def build_batches(cells, points, n_sg):
    """In:  cells (list of node lists, gmsh order), points (V, n_sg), n_sg
    Out: one dict per element type {nn, idx, cells (basix order, positive Jacobian), phi_qn, dphi_dxi_qnp, W_q,
         x_end}."""
    lens = np.array([len(c) for c in cells])
    out = []
    for nn_b in sorted(set(lens.tolist())):
        nn_b = int(nn_b)
        idx = np.where(lens == nn_b)[0]
        cells_b = orient_cells(np.array([cells[k] for k in idx], np.int64), points, n_sg, nn_b)
        cells_b = to_basix_order(jnp.array(cells_b.astype(np.uint64)), n_sg, nn_b)
        phi_b, dphi_b, W_b = fe_tables(n_sg, nn_b)
        out.append({"nn": nn_b, "idx": idx, "cells": cells_b,
                    "phi_qn": phi_b, "dphi_dxi_qnp": dphi_b, "W_q": W_b,
                    "x_end": mesh_to_jax(vertices=points, cells=cells_b)})
    return out


# ---- solid: boundary SGs of an aperiodic direction

SOLID_KIND = {4: "tet4", 8: "hex8", 10: "tet10"}
FACE_KIND = {3: "tri3", 4: "quad4", 6: "tri6"}
# local faces in gmsh node order, a tri6 face lists its corners then the midsides of its edges 01, 12, 20
_FACES = {"hex8": [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
          "tet4": [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)],
          "tet10": [(0, 1, 2, 4, 5, 6), (0, 1, 3, 4, 9, 7), (0, 2, 3, 6, 8, 7), (1, 2, 3, 5, 8, 9)]}


def face_axes(axis):
    """In: axis.  Out: the two in-face columns in cyclic order (right-handed face SG)."""
    return [(axis + 1) % 3, (axis + 2) % 3]


def solid_end_faces(points, cells, axis, lo_nodes, hi_nodes):
    """In:  points (V, 3), cells list, axis, lo_nodes, hi_nodes
    Out: (left, right) boundary SGs {nodes (M,) parent ids, points (M, 2) face coordinates, cells list (gmsh order),
         parent (n,) parent element of each face, kinds {kind: n}}"""
    pts = np.asarray(points, float)
    lens = np.array([len(c) for c in cells])
    if set(lens.tolist()) - set(SOLID_KIND):
        raise ValueError("boundary faces need hex8, tet4 or tet10 elements, got %s-node elements"
                         % sorted(set(lens.tolist()) - set(SOLID_KIND)))
    out = []
    for face in (lo_nodes, hi_nodes):
        on = np.zeros(len(pts), bool)
        on[np.asarray(face, np.int64)] = True
        conn, par = [], []
        for nn in sorted(set(lens.tolist())):
            kind = SOLID_KIND[nn]
            idx = np.flatnonzero(lens == nn)
            c = np.array([cells[k] for k in idx], np.int64)
            for loc in _FACES[kind]:
                fn = c[:, list(loc)]
                hit = np.flatnonzero(on[fn].all(1))
                conn += [list(r) for r in fn[hit]]
                par.append(idx[hit])
        if not conn:
            raise ValueError("no element face lies in the end plane of direction %s" % "xyz"[axis])
        used = np.unique(np.concatenate([np.asarray(r) for r in conn]))
        g2l = np.full(len(pts), -1, np.int64)
        g2l[used] = np.arange(len(used))
        fcells = [list(g2l[np.asarray(r)]) for r in conn]
        out.append(dict(nodes=used, points=pts[used][:, face_axes(axis)], cells=fcells,
                        parent=np.concatenate(par),
                        kinds=dict(Counter(FACE_KIND[len(r)] for r in conn))))
    if np.intersect1d(out[0]["nodes"], out[1]["nodes"]).size:
        raise ValueError("the two end faces share nodes: the SG has no extent along %s" % "xyz"[axis])
    return out[0], out[1]


# ---- msg: shell

_GP = 1.0 / np.sqrt(3.0)
_G3 = np.sqrt(0.6)
_TA, _TB = 0.445948490915965, 0.091576213509771            # 6-point triangle rule, degree 4 (Dunavant 1985)
_TWA, _TWB = 0.5 * 0.223381589678011, 0.5 * 0.109951743655322
_T7A, _T7B = (6.0 - np.sqrt(15.0)) / 21.0, (6.0 + np.sqrt(15.0)) / 21.0   # 7-point triangle rule, degree 5
_T7WA, _T7WB = (155.0 - np.sqrt(15.0)) / 2400.0, (155.0 + np.sqrt(15.0)) / 2400.0
_Q3 = (tuple((a, b) for b in (-_G3, 0.0, _G3) for a in (-_G3, 0.0, _G3)),
       tuple(wa * wb for wb in (5 / 9, 8 / 9, 5 / 9) for wa in (5 / 9, 8 / 9, 5 / 9)))
# nodes counterclockwise: Gauss points and weights
_SHELL_RULES = {
    4: (((-_GP, -_GP), (_GP, -_GP), (_GP, _GP), (-_GP, _GP)), (1.0, 1.0, 1.0, 1.0)),
    # 3-node triangle: 7 points, the rule of the MITC3+ bubble (Lee, Lee and Bathe 2014, sec. 4)
    3: (((1 / 3, 1 / 3), (_T7A, _T7A), (1 - 2 * _T7A, _T7A), (_T7A, 1 - 2 * _T7A), (_T7B, _T7B),
         (1 - 2 * _T7B, _T7B), (_T7B, 1 - 2 * _T7B)), (9 / 80, _T7WA, _T7WA, _T7WA, _T7WB, _T7WB, _T7WB)),
    8: _Q3,
    9: _Q3,
    6: (((_TA, _TA), (1 - 2 * _TA, _TA), (_TA, 1 - 2 * _TA), (_TB, _TB), (1 - 2 * _TB, _TB), (_TB, 1 - 2 * _TB)),
        (_TWA,) * 3 + (_TWB,) * 3),
}
# 6-node triangle, gmsh order: corners counterclockwise, then the midpoints of edges 01, 12, 20
_MID_EDGES_T6 = ((0, 1), (1, 2), (2, 0))
_Q8_NODES = ((-1, -1), (1, -1), (1, 1), (-1, 1), (0, -1), (1, 0), (0, 1), (-1, 0))


def shell_basis(nn, xi):
    """In: nn 3 | 4 | 6 | 8 | 9, xi (P, 2).  Out: phi (P, N), dphi (P, N, 2)."""
    r, s = xi[:, 0:1], xi[:, 1:2]
    if nn == 9:                                             # Lagrange quad, gmsh order, centre node last
        l1 = [(0.5 * t * (t - 1), t - 0.5) for t in (r, s)]
        l0 = [(1.0 - t * t, -2.0 * t) for t in (r, s)]
        l2 = [(0.5 * t * (t + 1), t + 0.5) for t in (r, s)]
        pick = {-1: l1, 0: l0, 1: l2}
        ph = [pick[a][0][0] * pick[b][1][0] for a, b in _Q8_NODES + ((0, 0),)]
        dr = [pick[a][0][1] * pick[b][1][0] for a, b in _Q8_NODES + ((0, 0),)]
        ds = [pick[a][0][0] * pick[b][1][1] for a, b in _Q8_NODES + ((0, 0),)]
        return np.concatenate(ph, 1), np.stack([np.concatenate(dr, 1), np.concatenate(ds, 1)], axis=-1)
    if nn == 8:                                             # serendipity quad
        ph, dr, ds = [], [], []
        for c_r, c_s in _Q8_NODES:
            if c_r and c_s:
                ph.append(0.25 * (1 + c_r * r) * (1 + c_s * s) * (c_r * r + c_s * s - 1))
                dr.append(0.25 * c_r * (1 + c_s * s) * (2 * c_r * r + c_s * s))
                ds.append(0.25 * c_s * (1 + c_r * r) * (c_r * r + 2 * c_s * s))
            elif c_r == 0:
                ph.append(0.5 * (1 - r * r) * (1 + c_s * s))
                dr.append(-r * (1 + c_s * s))
                ds.append(0.5 * c_s * (1 - r * r))
            else:
                ph.append(0.5 * (1 + c_r * r) * (1 - s * s))
                dr.append(0.5 * c_r * (1 - s * s))
                ds.append(-s * (1 + c_r * r))
        return np.concatenate(ph, 1), np.stack([np.concatenate(dr, 1), np.concatenate(ds, 1)], axis=-1)
    if nn == 6:                                             # quadratic triangle, L1 = 1 - r - s, L2 = r, L3 = s
        L = (1.0 - r - s, r, s)
        dL = ((-1.0, -1.0), (1.0, 0.0), (0.0, 1.0))
        ph = [L[i] * (2 * L[i] - 1) for i in range(3)] + [4 * L[i] * L[j] for i, j in _MID_EDGES_T6]
        d = [[(4 * L[i] - 1) * dL[i][k] for i in range(3)] +
             [4 * (L[i] * dL[j][k] + L[j] * dL[i][k]) for i, j in _MID_EDGES_T6] for k in range(2)]
        return np.concatenate(ph, 1), np.stack([np.concatenate(d[0], 1), np.concatenate(d[1], 1)], axis=-1)
    if nn == 4:
        xc, ec = np.array([-1., 1., 1., -1.]), np.array([-1., -1., 1., 1.])
        phi = 0.25 * (1 + xc * r) * (1 + ec * s)
        return phi, np.stack([0.25 * xc * (1 + ec * s), 0.25 * ec * (1 + xc * r)], axis=-1)
    one = np.ones_like(r)
    return (np.concatenate([1.0 - r - s, r, s], axis=1),
            np.stack([one * [-1.0, 1.0, 0.0], one * [-1.0, 0.0, 1.0]], axis=-1))


def shell_tables(nn):
    """In:  nn nodes of a surface element, 4 | 8 | 9 quad, 3 | 6 triangle
    Out: {phi_qn (Q, N), dphi_dxi_qnp (Q, N, 2), W_q (Q,)} at the Gauss points."""
    gp, w = _SHELL_RULES[nn]
    phi, dphi = shell_basis(nn, np.array(gp, float))
    return dict(phi_qn=jnp.asarray(phi), dphi_dxi_qnp=jnp.asarray(dphi), W_q=jnp.asarray(np.array(w, float)))


def check_element_edges(points, cells, ids):
    """In:  points (V, d), cells (E, k), ids (E,)
    Out: None, ValueError naming the input element of an edge shorter than EDGE_RTOL x the longest edge of its element."""
    X = np.asarray(points, float)[np.asarray(cells, int)]
    L = np.linalg.norm(X - np.roll(X, -1, axis=1), axis=2)
    bad = L <= EDGE_RTOL * np.where(L.max(1) > 0.0, L.max(1), 1.0)[:, None]
    if not bad.any():
        return
    e, a = (int(v) for v in np.argwhere(bad)[0])
    if X.shape[1] == 2:
        raise ValueError("line element %d of the input (0-based) has length %.3e: give its two nodes distinct "
                         "coordinates or remove the element" % (int(ids[e]), L[e, a]))
    raise ValueError("degenerate %d-node element %d of the input (0-based): edge %d has length %.3e, store a "
                     "triangle as a 3-node element" % (X.shape[1], int(ids[e]), a, L[e, a]))


def shell_batches(cells, points):
    """In:  cells (list of node lists, 3, 4, 6, 8 or 9 nodes, gmsh order, 0-based), points (V, 3)
    Out: one dict per element type, quads first {nn, idx (E_b,), cells (E_b, nn), x_end (E_b, nn, 3),
         phi_qn, dphi_dxi_qnp, W_q}."""
    pts = np.asarray(points, float)
    lens = np.array([len(c) for c in cells])
    out = []
    for nn in (9, 8, 4, 6, 3):
        idx = np.nonzero(lens == nn)[0]
        if len(idx):
            cb = np.array([cells[k] for k in idx], np.int64).reshape(-1, nn)
            check_element_edges(pts, cb[:, :4 if nn in (4, 8, 9) else 3], idx)
            out.append(dict(nn=nn, idx=idx, cells=cb, x_end=jnp.asarray(pts[cb]), **shell_tables(nn)))
    if len(out) == 0 or sum(len(b["idx"]) for b in out) != len(cells):
        raise ValueError("msg: shell surface elements have 3, 4, 6, 8 or 9 nodes")
    return out


def surface_e1(points, cells, orientation):
    """In:  points (V, 3), cells (list of node lists, surface elements, corners first), orientation (E, 9) rows
         e1 e2 e3 of the yaml
    Out: e1 (E, 3) fiber direction of each element, ValueError naming the input element whose e1 has less than
         E1_MIN of its length in the element plane (the normal at the centre)."""
    X = np.asarray(points, float)
    e1 = np.asarray(orientation, float).reshape(-1, 9)[:, 0:3]
    for k, c in enumerate(cells):
        p = X[np.asarray(c[:4 if len(c) in (4, 8, 9) else 3])]
        n = np.cross(p[2] - p[0], p[3] - p[1]) if len(p) == 4 else np.cross(p[1] - p[0], p[2] - p[0])
        n = n / np.linalg.norm(n)
        if np.linalg.norm(e1[k] - (e1[k] @ n) * n) < E1_MIN * np.linalg.norm(e1[k]):
            raise ValueError("element %d of the input (0-based): its orientation e1 %s lies along the element "
                             "normal, give an e1 in the element plane" % (k, e1[k].tolist()))
    return e1


E1_MIN = 0.01                # smallest in-plane share of the yaml e1 of a surface element
END_PLANE_RTOL = 1e-6        # a node lies on an end plane of a segment within this share of the segment extent


def segment_axis(points, cells):
    """Beam axis of a 3-D shell segment (surface elements): the mesh axis whose two extreme planes each hold free
    element edges (edges of one element) and every element corner on them lies on such an edge in that plane: the two
    end cross-sections.
    In:  points (V, 3), cells (list of node lists, corners first).  Out: mesh axis 0 | 1 | 2, ValueError when no axis
    or more than one axis has that property."""
    X = np.asarray(points, float)
    edges = Counter()
    for c in cells:
        k = 4 if len(c) in (4, 8, 9) else 3
        for a in range(k):
            edges[tuple(sorted((int(c[a]), int(c[(a + 1) % k]))))] += 1
    free = np.array([e for e, m in edges.items() if m == 1], np.int64).reshape(-1, 2)
    used = np.zeros(len(X), bool)
    used[[int(c[a]) for c in cells for a in range(4 if len(c) in (4, 8, 9) else 3)]] = True
    found = []
    for a in range(3):
        x = X[:, a]
        tol = END_PLANE_RTOL * float(np.ptp(X[used, a]))
        ok = tol > 0.0
        for f in (np.min, np.max):
            on = used & (np.abs(x - f(x[used])) <= tol)
            in_plane = free[on[free].all(axis=1)]            # free edges lying in the plane
            covered = np.zeros(len(X), bool)
            covered[in_plane.ravel()] = True
            ok = ok and len(in_plane) > 0 and bool(covered[on].all())
        if ok:
            found.append(a)
    if not found:                   # end cross-sections not in one plane: two contours of free edges across axis a
        for a in range(3):
            try:
                lo, hi = (np.unique([v for e, _ in q for v in e]) for q in _end_contours(X, cells, a))
            except ValueError:
                continue
            x = X[:, a]
            if x[lo].max() < x[hi].min() and np.isclose(x[lo].min(), x[used].min()) and \
                    np.isclose(x[hi].max(), x[used].max()):
                found.append(a)
    if len(found) != 1:
        raise ValueError("a surface-element beam SG needs one mesh axis whose two end planes hold only free element "
                         "edges (the two end cross-sections), axes found: %s" % ([("x", "y", "z")[a] for a in found]
                                                                                 or "none"))
    return found[0]
ARC_TURN = np.radians(30.0)     # a 2-node end edge follows the arc through a neighbour turning less than this
_SURFACE_EDGES = {3: ((0, 1, None), (1, 2, None), (2, 0, None)),                  # (end, end, mid node), gmsh
                  4: ((0, 1, None), (1, 2, None), (2, 3, None), (3, 0, None)),
                  6: ((0, 1, 3), (1, 2, 4), (2, 0, 5)),
                  8: ((0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7)),
                  9: ((0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7))}


def _arc_mid(a, b, c):
    """In: a, b (3,) ends of an edge, c (3,) a neighbouring contour node.  Out: (3,) the middle of the arc a-b of the
    circle through a, b, c, None when the three lie on a line."""
    u, v = b - a, c - a
    w = np.cross(u, v)
    if w @ w <= 1e-24 * (u @ u) * (v @ v):
        return None
    o = a + np.cross(w, u) * (v @ v) / (2.0 * (w @ w)) + np.cross(v, w) * (u @ u) / (2.0 * (w @ w))
    m = 0.5 * (a + b) - o
    return o + m * (np.linalg.norm(a - o) / np.linalg.norm(m))


def _end_contours(points, cells, ax):
    """In:  points (V, 3), cells, ax beam axis.  Out: (lo, hi) the free element edges running more across ax than
    along it, as their full edges (mid node included): exactly two connected contours, lo the one at the smaller ax
    coordinate, each a list of edges [end, end] or [end, end, mid] with the segment element of each."""
    X = np.asarray(points, float)
    count, full = Counter(), {}
    for k, c in enumerate(cells):
        for a, b, m in _SURFACE_EDGES[len(c)]:
            key = (min(c[a], c[b]), max(c[a], c[b]))
            count[key] += 1
            full[key] = ([c[a], c[b]] + ([] if m is None else [c[m]]), k)
    keep = []
    for key, m in count.items():
        d = X[key[1]] - X[key[0]]
        if m == 1 and abs(d[ax]) < np.linalg.norm(np.delete(d, ax)):
            keep.append(full[key])
    root = {}                       # connected contours of the kept edges (union of their end nodes)

    def find(v):
        while root.setdefault(v, v) != v:
            v = root[v]
        return v
    for (e, _) in keep:
        root[find(e[0])] = find(e[1])
    groups = {}
    for e, k in keep:
        groups.setdefault(find(e[0]), []).append((e, k))
    if len(groups) != 2:
        raise ValueError("a surface segment needs two end contours of free element edges across its axis, found %d"
                         % len(groups))
    g = sorted(groups.values(), key=lambda q: np.mean([X[e[0], ax] for e, _ in q]))
    return g[0], g[1]


def segment_end_sections(points, cells, ax):
    """The two end cross-sections of a 3-D shell segment as line-element SGs: the element edges lying in each end
    plane. A 3-node edge keeps its mid node. A 2-node edge (3- and 4-node elements) gets a mid node on the arc
    through its neighbouring contour nodes (the mean of the two arcs where both neighbours continue the contour with a
    turn below ARC_TURN), so a smooth wall has no kink at its nodes, on its straight line otherwise.
    The end cross-sections are the two contours of free element edges across the beam axis ax (planar or not).
    In:  points (V, 3), cells (list of node lists, surface elements, gmsh order), ax
    Out: (lo, hi) {nodes (M,) segment node of each section node, points (M + k, 3) those nodes then the k inserted mid
         nodes, cells (e, 3) 3-node line elements (two ends, mid node), parent (e,) segment element of each}"""
    pts = np.asarray(points, float)
    out = []
    for contour in _end_contours(pts, cells, ax):
        lines, parent = [list(e) for e, _ in contour], [k for _, k in contour]
        used = np.unique([v for e in lines for v in e])
        g2l = np.full(len(pts), -1, np.int64)
        g2l[used] = np.arange(len(used))
        mid = [e for e in lines if len(e) == 2]
        nbr = {}                                        # node -> the other end node of each 2-node edge
        for a, b in mid:
            nbr.setdefault(a, []).append(b)
            nbr.setdefault(b, []).append(a)
        new = []
        for a, b in mid:
            arcs = []
            for x, y in ((a, b), (b, a)):               # the neighbour of x beyond the edge x-y
                if len(nbr[x]) == 2:
                    c = nbr[x][0] if nbr[x][1] == y else nbr[x][1]
                    t0, t1 = pts[x] - pts[c], pts[y] - pts[x]
                    if np.arccos(np.clip(t0 @ t1 / np.linalg.norm(t0) / np.linalg.norm(t1), -1.0, 1.0)) < ARC_TURN:
                        arcs.append(_arc_mid(pts[a], pts[b], pts[c]))
            arcs = [q for q in arcs if q is not None]
            new.append(np.mean(arcs, axis=0) if arcs else 0.5 * (pts[a] + pts[b]))
        new = np.array(new).reshape(-1, 3)
        cl, j = [], len(used)
        for e in lines:
            if len(e) == 2:
                cl.append([g2l[e[0]], g2l[e[1]], j])
                j += 1
            else:
                cl.append(list(g2l[e]))
        out.append(dict(nodes=used, points=np.vstack([pts[used], new]), cells=np.array(cl, np.int64),
                        parent=np.array(parent, np.int64)))
    if np.intersect1d(out[0]["nodes"], out[1]["nodes"]).size:
        raise ValueError("the two end cross-sections share nodes: the segment has no extent along its axis")
    return out[0], out[1]


LINE_NODES = (3, 4, 5)       # nodes of a shell line element: 3 (default), 4 or 5, never 2


def is_line_mesh(points, cells):
    """In:  points (V, 3), cells list of node lists.  Out: True when every element is a line element: 2 to 5 nodes,
    the third node (first inner node, gmsh order) within a quarter of the end-to-end length of the segment between
    the two ends (a triangle or quad has it far off that segment)."""
    lens = {len(c) for c in cells}
    if len(lens) != 1 or not lens <= {2, *LINE_NODES}:
        return False
    if lens == {2}:
        return True
    X = np.asarray(points, float)[np.asarray(cells, np.int64)]
    a, b, c = X[:, 0], X[:, 1], X[:, 2]
    t = np.clip(np.einsum("ei,ei->e", c - a, b - a) / np.einsum("ei,ei->e", b - a, b - a), 0.0, 1.0)
    off = np.linalg.norm(a + t[:, None] * (b - a) - c, axis=1)
    return bool(np.all(off < 0.25 * np.linalg.norm(b - a, axis=1)))


def line_order(cells):
    """In:  cells (E, nl) line elements in gmsh order (two ends, then the inner nodes from the first end)
    Out: (E, nl) nodes along the contour, first end to last end."""
    cells = np.asarray(cells, np.int64)
    nl = cells.shape[1]
    if nl not in LINE_NODES:
        raise ValueError("msg: shell line elements have 3 nodes (default), 4 or 5, got %d: a 2-node line element "
                         "does not converge in torsion, insert a mid node in every element" % nl)
    return cells[:, [0] + list(range(2, nl)) + [1]]


def strip_basis(nl, xi):
    """Lagrange strip of a line element: nl nodes along the contour (r, equally spaced) by 2 along the beam axis (s),
    nodes counterclockwise: contour row at s = -1 first to last, then the row at s = +1 last to first.
    In:  nl, xi (P, 2).  Out: phi (P, 2 nl), dphi (P, 2 nl, 2)."""
    rn = np.linspace(-1.0, 1.0, nl)
    r, s = xi[:, 0], xi[:, 1]
    L = np.ones((len(r), nl))
    dL = np.zeros((len(r), nl))
    for k in range(nl):
        for j in range(nl):
            if j == k:
                continue
            f = (r - rn[j]) / (rn[k] - rn[j])
            dL[:, k] = dL[:, k] * f + L[:, k] / (rn[k] - rn[j])
            L[:, k] = L[:, k] * f
    ls = np.stack([0.5 * (1 - s), 0.5 * (1 + s)], axis=1)
    dls = np.array([-0.5, 0.5])
    phi = np.concatenate([L * ls[:, :1], L[:, ::-1] * ls[:, 1:]], axis=1)
    dr = np.concatenate([dL * ls[:, :1], dL[:, ::-1] * ls[:, 1:]], axis=1)
    ds = np.concatenate([L * dls[0], L[:, ::-1] * dls[1]], axis=1)
    return phi, np.stack([dr, ds], axis=-1)


def strip_tables(nl):
    """In:  nl nodes of the line element
    Out: shell_tables keys for its strip, nl x 2 Gauss points."""
    g, w = np.polynomial.legendre.leggauss(nl)
    xi = np.array([(a, b) for b in (-_GP, _GP) for a in g])
    W = np.array([wa for _ in (0, 1) for wa in w])
    phi, dphi = strip_basis(nl, xi)
    return dict(phi_qn=jnp.asarray(phi), dphi_dxi_qnp=jnp.asarray(dphi), W_q=jnp.asarray(W))


def line_strip(points, cells, ax):
    """In:  points (m, 3) contour nodes, cells (E, nl) line elements along the contour (line_order), ax beam axis
    Out: x_end (E, 2 nl, 3) strips one element deep along ax, quad_nodes (E, 2 nl) contour node of each strip node,
         h depth (mean end-to-end element length)."""
    points, cells = np.asarray(points, float), np.asarray(cells, np.int64)
    for k in range(cells.shape[1] - 1):            # every node-to-node piece of the element
        check_element_edges(points, cells[:, k:k + 2], np.arange(len(cells)))
    h = float(np.mean(np.linalg.norm(points[cells[:, -1]] - points[cells[:, 0]], axis=1)))
    ez = np.zeros(3)
    ez[ax] = h
    quad_nodes = np.concatenate([cells, cells[:, ::-1]], axis=1)
    x_end = np.concatenate([points[cells], points[cells[:, ::-1]] + ez], axis=1)
    return jnp.asarray(x_end), quad_nodes, h


JUNCTION_ANGLE = np.radians(0.5)    # two line elements of one section meeting at a larger kink form a junction
SLIDE_SHARE = 0.25                  # a wall end slides at most this share of its wall length


def _end_tangents(X):
    """In:  X (E, nl, 3) nodes of line elements along the contour.  Out: (2, E, 3) unit tangents dX/dr at r = -1, +1."""
    nl = X.shape[1]
    r = np.linspace(-1.0, 1.0, nl)
    d = np.zeros((2, nl))
    for k, r0 in enumerate((-1.0, 1.0)):
        for a in range(nl):
            for m in range(nl):
                if m != a:
                    d[k, a] += np.prod([(r0 - r[j]) / (r[a] - r[j]) for j in range(nl) if j not in (a, m)]) \
                        / (r[a] - r[m])
    t = np.einsum("kn,end->ked", d, X)
    return t / np.linalg.norm(t, axis=2, keepdims=True)


def _on_wall(P, s, t0, t1, q):
    """Point at arc length q along the polyline P (n, 3) with arc lengths s (n,), continued straight along the end
    tangents t0 (into the wall at s = 0) and t1 (out of the wall at s = s[-1]) beyond its ends.  Out: (3,)"""
    if q < 0.0:
        return P[0] + q * t0
    if q > s[-1]:
        return P[-1] + (q - s[-1]) * t1
    return np.array([np.interp(q, s, P[:, k]) for k in range(3)])


def line_junctions(points, cells, e3, offset, sec):
    """Wall ends of a line-element SG joined through their mid-surface points.
    In:  points (V, 3), cells (E, nl) along the contour (line_order), e3 (E, 3) wall normals, offset (E,) distance of
         each wall's mid-surface from its reference line along e3, sec (E,) section of each element
    Out: points (V', 3), cells (E, nl), links (k, 2) [wall end node, shared node], r (k, 3) wall end node minus
         shared node, clamped (wall ends whose slide was limited to SLIDE_SHARE of their wall).
    A node is a junction when more than 2 element ends meet there, or 2 meet with a kink above JUNCTION_ANGLE, a
    section change, a change of the mid-surface offset or a flip of e3. A wall is the chain of elements between two
    junctions or free ends. Each wall end at a junction slides along its wall to the point under X, the point closest
    (least squares) to the mid-surface lines of the walls that meet there, so the mid-surfaces meet at X. The nodes of
    a wall are moved along it in proportion to their arc length, so they stay on the wall."""
    points, cells = np.array(points, float), np.array(cells, np.int64)
    E = len(cells)
    tan = _end_tangents(points[cells])
    nrm, off = np.asarray(e3, float), np.asarray(offset, float)
    mid = nrm * off[:, None]
    ends = {}                                           # node -> [(element, side, tangent into the wall)]
    for e in range(E):
        ends.setdefault(cells[e, 0], []).append((e, 0, tan[0, e]))
        ends.setdefault(cells[e, -1], []).append((e, 1, -tan[1, e]))
    scale = float(np.ptp(points, axis=0).max())

    def split(v):
        w = ends[v]
        if len(w) != 2:
            return len(w) > 2
        (e, _, ta), (f, _, tb) = w
        return bool(np.arccos(np.clip(-ta @ tb, -1.0, 1.0)) > JUNCTION_ANGLE or sec[e] != sec[f]
                    or abs(off[e] - off[f]) > 1e-12 * scale or nrm[e] @ nrm[f] < 0.0)
    junction = {v for v in ends if split(v)}

    slide = {}                                          # (element, side) at a junction -> slide along the wall
    for v in sorted(junction):
        w = ends[v]
        P = sum(np.eye(3) - np.outer(t, t) for _, _, t in w)
        b = sum((np.eye(3) - np.outer(t, t)) @ mid[e] for e, _, t in w)
        Y = np.linalg.lstsq(P, b, rcond=1e-8)[0]          # X - shared node, no move along parallel walls
        for e, side, t in w:
            slide[(e, side)] = float(Y @ t)

    new, end_pt, clamped, done = points.copy(), {}, 0, set()
    for e0, side0 in sorted(slide):
        if (e0, side0) in done:
            continue
        seq, e, side = [], e0, side0                    # walk the wall to its far end
        while True:
            seq += list(cells[e] if side == 0 else cells[e, ::-1])[(1 if seq else 0):]
            v = seq[-1]
            if v in junction or len(ends[v]) != 2 or v == seq[0]:
                break
            (e, side, _), = [x for x in ends[v] if x[0] != e]
        far = (e, 1 - side)
        done |= {(e0, side0), far}
        seq = np.array(seq)
        P = points[seq]
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        d = []
        for k in ((e0, side0), far):
            dk = slide.get(k, 0.0)
            if abs(dk) > SLIDE_SHARE * s[-1]:
                dk, clamped = np.sign(dk) * SLIDE_SHARE * s[-1], clamped + 1
            d.append(dk)
        t0, t1 = tan[0 if side0 == 0 else 1, e0] * (1 if side0 == 0 else -1), \
            tan[1 - side if side == 0 else 0, e] * (1 if side == 0 else -1)
        q = d[0] + s * (s[-1] - d[0] - d[1]) / s[-1]
        for a in range(1, len(seq) - 1):
            new[seq[a]] = _on_wall(P, s, t0, t1, q[a])
        end_pt[(e0, side0)], end_pt[far] = _on_wall(P, s, t0, t1, q[0]), _on_wall(P, s, t0, t1, q[-1])

    new_cells, new_pts, links, r = cells.copy(), [], [], []
    for v in sorted(junction):
        (e, side, _), *rest = ends[v]
        new[v] = end_pt[(e, side)]                      # the first wall end keeps the shared node
        for f, sf, _ in rest:                           # the other wall ends get their own node, linked to it
            links.append((len(points) + len(new_pts), v))
            new_pts.append(end_pt[(f, sf)])
            r.append(end_pt[(f, sf)] - new[v])
            new_cells[f, 0 if sf == 0 else -1] = links[-1][0]
    out = np.vstack([new] + ([np.array(new_pts)] if new_pts else []))
    return out, new_cells, np.array(links, np.int64).reshape(-1, 2), np.array(r, float).reshape(-1, 3), clamped
