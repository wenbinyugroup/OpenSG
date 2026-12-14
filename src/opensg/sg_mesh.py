"""sg_mesh.py -- basis and quadrature tables, basix node order, element batches of mixed meshes and the boundary SGs of an aperiodic direction.

points:        node coordinates (V, d), shell (V, 3), also the contour of a line-element SG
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
nn:            nodes per surface element 3 | 4 | 6 | 8 | 9 (int)
nl:            nodes per line element 3 | 4 | 5 (int)
xi:            parametric points (P, 2)
orientation:   yaml rows e1 e2 e3 of each surface element (E, 9)
ax:            beam axis index (int)
e3:            wall normal of each line element (E, 3)
offset:        distance of each element's wall mid-surface from its reference line along e3 (E,)
sec:           section of each element (E,)
"""
from collections import Counter
from functools import lru_cache

import numpy as np

import jax.numpy as jnp

from fe_jax.basis_quadrature import (ElementFamily,
                                     FiniteElementType, LagrangeVariant,
                                     QuadratureType,
                                     eval_basis_and_derivatives,
                                     get_quadrature)
from fe_jax.setup import mesh_to_jax
from opensg.sg_elements import GAUSS_2, LINE_NODES, SURFACE_ORDER, element, shell_basis
from opensg.sg_errors import MeshError

EDGE_RTOL = 1e-9    # shortest element edge allowed, relative to the longest edge of its element
QUADRATURE_DEFAULT = getattr(QuadratureType, "Default", None)       # basix 0.8 name
if QUADRATURE_DEFAULT is None:
    QUADRATURE_DEFAULT = QuadratureType.default                     # basix 0.9 and newer


@lru_cache(maxsize=None)
def fe_tables(n_sg, nn, hi=False):
    """Basis values, parametric gradients and quadrature weights of one element type, made once.

    Parameters
    ----------
    n_sg : int
        SG dimension 1 | 2 | 3.
    nn : int
        Nodes per element.
    hi : bool
        Quadrature of degree 2p+2 instead of 6 (p > 1) or 2.

    Returns
    -------
    phi_qn : jax.Array, shape (Q, N)
        Basis values at the quadrature points.
    dphi_dxi_qnp : jax.Array, shape (Q, N, p)
        Parametric basis gradients.
    W_q : jax.Array, shape (Q,)
        Quadrature weights.

    Raises
    ------
    MeshError
        Element type not supported.
    """
    entry = element(n_sg, nn, "basix")
    ctype, bdeg = entry["basix"]
    fe = FiniteElementType(
        cell_type=ctype, family=ElementFamily.P, basis_degree=bdeg,
        lagrange_variant=LagrangeVariant.equispaced,
        quadrature_type=QUADRATURE_DEFAULT,
        quadrature_degree=(2 * bdeg + 2) if hi else entry["q_deg"])
    xi_qp, W_q = get_quadrature(fe_type=fe)
    phi_qn, dphi_dxi_qnp = eval_basis_and_derivatives(fe_type=fe,
                                                      xi_qp=xi_qp)
    return phi_qn, dphi_dxi_qnp, W_q


def to_basix_order(cells, n_sg, nn):
    """Element connectivity from gmsh to basix node order.

    Parameters
    ----------
    cells : jax.Array, shape (E, nn)
        Connectivity in gmsh order.
    n_sg : int
        SG dimension.
    nn : int
        Nodes per element.

    Returns
    -------
    jax.Array, shape (E, nn)
        Connectivity in basix order.
    """
    order_n = element(n_sg, nn)["basix_order"]
    return cells if order_n is None else cells[:, jnp.array(order_n)]


def orient_cells(cells, points, n_sg, nn):
    """Mirror every element with a negative Jacobian, so the signed det J of the kernel is positive.

    Parameters
    ----------
    cells : array_like, shape (E, nn)
        Connectivity in gmsh order.
    points : array_like, shape (V, n_sg)
        Node coordinates.
    n_sg : int
        SG dimension.
    nn : int
        Nodes per element.

    Returns
    -------
    numpy.ndarray of int64, shape (E, nn)
        Connectivity in gmsh order with positive Jacobians.
    """
    cells = np.asarray(cells, np.int64)
    x_end = np.asarray(points, float)[cells]
    entry = element(n_sg, nn, "span")
    neg_e = np.linalg.det(x_end[:, entry["span"]] - x_end[:, :1]) < 0
    if neg_e.any():
        cells = cells.copy()
        cells[neg_e] = cells[neg_e][:, entry["flip"]]
    return cells


def type_groups(cells):
    """Split a mixed connectivity list into one array per node count.

    Parameters
    ----------
    cells : list of list of int
        Element node ids in gmsh order.

    Returns
    -------
    list of numpy.ndarray of int64, each shape (E_k, N_k)
        One connectivity per node count, in increasing node count.
    """
    nn_e = np.array([len(c) for c in cells])
    return [np.array([c for c in cells if len(c) == k], np.int64) for k in sorted(set(nn_e.tolist()))]


def sg_measure(points, axes):
    """SG length, area or volume over the macro directions.

    Parameters
    ----------
    points : array_like, shape (V, d)
        Node coordinates.
    axes : sequence of int
        Macro directions, columns of points.

    Returns
    -------
    float
        Product of the coordinate spans over axes, 1.0 for no axes.
    """
    points = np.asarray(points, float)
    return float(np.prod([np.ptp(points[:, a]) for a in axes])) if axes else 1.0


def build_batches(cells, points, n_sg):
    """Element batches of a mixed solid mesh, one per element type, with their basis tables.

    Parameters
    ----------
    cells : list of list of int
        Element node ids in gmsh order.
    points : array_like, shape (V, n_sg)
        Node coordinates.
    n_sg : int
        SG dimension.

    Returns
    -------
    list of dict
        One dict per element type, keys:
        ``nn`` (int), ``idx`` (E_b,) input rows, ``cells`` (E_b, nn) basix order with positive Jacobian,
        ``phi_qn`` (Q, N), ``dphi_dxi_qnp`` (Q, N, p), ``W_q`` (Q,), ``x_end`` (E_b, nn, n_sg).
    """
    nn_e = np.array([len(c) for c in cells])
    out = []
    for nn_b in sorted(set(nn_e.tolist())):
        nn_b = int(nn_b)
        idx_e = np.where(nn_e == nn_b)[0]
        cells_b = orient_cells(np.array([cells[k] for k in idx_e], np.int64), points, n_sg, nn_b)
        cells_b = to_basix_order(jnp.array(cells_b.astype(np.uint64)), n_sg, nn_b)
        phi_qn, dphi_dxi_qnp, W_q = fe_tables(n_sg, nn_b)
        out.append({"nn": nn_b, "idx": idx_e, "cells": cells_b,
                    "phi_qn": phi_qn, "dphi_dxi_qnp": dphi_dxi_qnp, "W_q": W_q,
                    "x_end": mesh_to_jax(vertices=points, cells=cells_b)})
    return out


# ---- solid: boundary SGs of an aperiodic direction


def face_axes(axis):
    """The two in-face columns of an end face, in cyclic order (right-handed face SG).

    Parameters
    ----------
    axis : int
        Aperiodic direction.

    Returns
    -------
    list of int, length 2
        Columns of points spanning the face.
    """
    return [(axis + 1) % 3, (axis + 2) % 3]


def solid_end_faces(points, cells, axis, lo_nodes, hi_nodes):
    """The two boundary SGs of an aperiodic direction: the element faces lying in each end plane.

    Parameters
    ----------
    points : array_like, shape (V, 3)
        Node coordinates.
    cells : list of list of int
        Element node ids in gmsh order (hex8, tet4, tet10).
    axis : int
        Aperiodic direction.
    lo_nodes, hi_nodes : array_like of int, shape (n,)
        Nodes of the low and high end planes.

    Returns
    -------
    (left, right) : tuple of dict
        Keys of each: ``nodes`` (M,) parent node ids, ``points`` (M, 2) face coordinates,
        ``cells`` list of face node lists (gmsh order), ``parent`` (n_f,) parent element of each face,
        ``kinds`` {face kind: count}.

    Raises
    ------
    MeshError
        Element type without faces here, no face in an end plane, or the two faces share nodes.
    """
    points = np.asarray(points, float)
    nn_e = np.array([len(c) for c in cells])
    faces_of = {nn: element(3, nn, "faces")["faces"] for nn in sorted(set(nn_e.tolist()))}
    out = []
    for face_nodes in (lo_nodes, hi_nodes):
        on_v = np.zeros(len(points), bool)
        on_v[np.asarray(face_nodes, np.int64)] = True
        face_cells, parent = [], []
        for nn, faces in faces_of.items():
            idx_e = np.flatnonzero(nn_e == nn)
            cells_en = np.array([cells[k] for k in idx_e], np.int64)
            for loc in faces:
                face_ef = cells_en[:, list(loc)]
                hit_e = np.flatnonzero(on_v[face_ef].all(1))
                face_cells += [list(r) for r in face_ef[hit_e]]
                parent.append(idx_e[hit_e])
        if not face_cells:
            raise MeshError("no element face lies in the end plane of direction %s: mesh the SG up to both end "
                            "planes" % "xyz"[axis])
        nodes_m = np.unique(np.concatenate([np.asarray(r) for r in face_cells]))
        g2l_v = np.full(len(points), -1, np.int64)
        g2l_v[nodes_m] = np.arange(len(nodes_m))
        local_cells = [list(g2l_v[np.asarray(r)]) for r in face_cells]
        out.append(dict(nodes=nodes_m, points=points[nodes_m][:, face_axes(axis)], cells=local_cells,
                        parent=np.concatenate(parent),
                        kinds=dict(Counter(element(2, len(r))["name"] for r in face_cells))))
    if np.intersect1d(out[0]["nodes"], out[1]["nodes"]).size:
        raise MeshError("the two end faces share nodes: the SG has no extent along %s" % "xyz"[axis])
    return out[0], out[1]


# ---- msg: shell

E1_MIN = 0.01                # smallest in-plane share of the yaml e1 of a surface element
END_PLANE_RTOL = 1e-6        # a node lies on an end plane of a segment within this share of the segment extent
ARC_TURN = np.radians(30.0)     # a 2-node end edge follows the arc through a neighbour turning less than this
JUNCTION_ANGLE = np.radians(0.5)    # two line elements of one section meeting at a larger kink form a junction
SLIDE_SHARE = 0.45                  # a wall end slides at most this share of its wall length


def shell_tables(nn):
    """Basis tables of a surface element at its Gauss points.

    Parameters
    ----------
    nn : int
        Nodes of the element, 4 | 8 | 9 quad, 3 | 6 triangle.

    Returns
    -------
    dict
        ``phi_qn`` (Q, N), ``dphi_dxi_qnp`` (Q, N, 2), ``W_q`` (Q,).
    """
    xi_q2, W = element(2, nn, "shell_rule")["shell_rule"]
    phi_qn, dphi_dxi_qnp = shell_basis(nn, np.array(xi_q2, float))
    return dict(phi_qn=jnp.asarray(phi_qn), dphi_dxi_qnp=jnp.asarray(dphi_dxi_qnp),
                W_q=jnp.asarray(np.array(W, float)))


def check_element_edges(points, cells, ids):
    """Refuse an element with an edge shorter than EDGE_RTOL times the longest edge of that element.

    Parameters
    ----------
    points : array_like, shape (V, d)
        Node coordinates.
    cells : array_like of int, shape (E, k)
        Corner nodes in order around the element (k = 2 for a line piece).
    ids : array_like of int, shape (E,)
        Input element id of each row.

    Raises
    ------
    MeshError
        Names the input element with the short edge.
    """
    x_end = np.asarray(points, float)[np.asarray(cells, int)]
    L_ek = np.linalg.norm(x_end - np.roll(x_end, -1, axis=1), axis=2)
    bad_ek = L_ek <= EDGE_RTOL * np.where(L_ek.max(1) > 0.0, L_ek.max(1), 1.0)[:, None]
    if not bad_ek.any():
        return
    e, a = (int(v) for v in np.argwhere(bad_ek)[0])
    if x_end.shape[1] == 2:
        raise MeshError("line element %d of the input (0-based) has length %.3e: give its two nodes distinct "
                        "coordinates or remove the element" % (int(ids[e]), L_ek[e, a]))
    raise MeshError("degenerate %d-node element %d of the input (0-based): edge %d has length %.3e, store a "
                    "triangle as a 3-node element" % (x_end.shape[1], int(ids[e]), a, L_ek[e, a]))


def shell_batches(cells, points):
    """Element batches of a surface-element SG, one per element type, quads first.

    Parameters
    ----------
    cells : list of list of int
        Element node ids (3, 4, 6, 8 or 9 nodes, gmsh order, 0-based).
    points : array_like, shape (V, 3)
        Node coordinates.

    Returns
    -------
    list of dict
        One dict per element type, keys ``nn`` (int), ``idx`` (E_b,), ``cells`` (E_b, nn),
        ``x_end`` (E_b, nn, 3), ``phi_qn`` (Q, N), ``dphi_dxi_qnp`` (Q, N, 2), ``W_q`` (Q,).

    Raises
    ------
    MeshError
        An element with another node count, or a degenerate element.
    """
    points = np.asarray(points, float)
    nn_e = np.array([len(c) for c in cells])
    for nn in set(nn_e.tolist()):
        element(2, nn, "shell_rule")
    if not len(nn_e):
        raise MeshError("msg: the shell SG has no surface element")
    out = []
    for nn in SURFACE_ORDER:
        idx_e = np.nonzero(nn_e == nn)[0]
        if len(idx_e):
            cells_b = np.array([cells[k] for k in idx_e], np.int64).reshape(-1, nn)
            check_element_edges(points, cells_b[:, :element(2, nn)["corners"]], idx_e)
            out.append(dict(nn=nn, idx=idx_e, cells=cells_b, x_end=jnp.asarray(points[cells_b]), **shell_tables(nn)))
    return out


def surface_e1(points, cells, orientation):
    """Fiber direction e1 of each surface element from the yaml orientation.

    Parameters
    ----------
    points : array_like, shape (V, 3)
        Node coordinates.
    cells : list of list of int
        Surface elements, corners first.
    orientation : array_like, shape (E, 9)
        Rows e1 e2 e3 of the yaml.

    Returns
    -------
    numpy.ndarray, shape (E, 3)
        e1 of each element.

    Raises
    ------
    MeshError
        Names the input element whose e1 has less than E1_MIN of its length in the element plane.
    """
    points = np.asarray(points, float)
    e1_e3 = np.asarray(orientation, float).reshape(-1, 9)[:, 0:3]
    for k, c in enumerate(cells):
        x_n3 = points[np.asarray(c[:4 if len(c) in (4, 8, 9) else 3])]
        n_3 = (np.cross(x_n3[2] - x_n3[0], x_n3[3] - x_n3[1]) if len(x_n3) == 4
               else np.cross(x_n3[1] - x_n3[0], x_n3[2] - x_n3[0]))
        n_3 = n_3 / np.linalg.norm(n_3)
        if np.linalg.norm(e1_e3[k] - (e1_e3[k] @ n_3) * n_3) < E1_MIN * np.linalg.norm(e1_e3[k]):
            raise MeshError("element %d of the input (0-based): its orientation e1 %s lies along the element "
                            "normal, give an e1 in the element plane" % (k, e1_e3[k].tolist()))
    return e1_e3


def segment_axis(points, cells):
    """Beam axis of a 3-D shell segment: the one mesh axis whose two ends are cross-sections of free element edges.

    Parameters
    ----------
    points : array_like, shape (V, 3)
        Node coordinates.
    cells : list of list of int
        Surface elements, corners first.

    Returns
    -------
    int
        Mesh axis 0 | 1 | 2.

    Raises
    ------
    MeshError
        No axis or more than one axis qualifies.
    """
    points = np.asarray(points, float)
    edges = Counter()
    for c in cells:
        k = 4 if len(c) in (4, 8, 9) else 3
        for a in range(k):
            edges[tuple(sorted((int(c[a]), int(c[(a + 1) % k]))))] += 1
    free_f2 = np.array([e for e, m in edges.items() if m == 1], np.int64).reshape(-1, 2)
    used_v = np.zeros(len(points), bool)
    used_v[[int(c[a]) for c in cells for a in range(4 if len(c) in (4, 8, 9) else 3)]] = True
    found = []
    for a in range(3):
        x_v = points[:, a]
        tol = END_PLANE_RTOL * float(np.ptp(points[used_v, a]))
        ok = tol > 0.0
        for f in (np.min, np.max):
            on_v = used_v & (np.abs(x_v - f(x_v[used_v])) <= tol)
            in_plane_f2 = free_f2[on_v[free_f2].all(axis=1)]            # free edges lying in the plane
            covered_v = np.zeros(len(points), bool)
            covered_v[in_plane_f2.ravel()] = True
            ok = ok and len(in_plane_f2) > 0 and bool(covered_v[on_v].all())
        if ok:
            found.append(a)
    if not found:                   # end cross-sections not in one plane: two contours of free edges across axis a
        for a in range(3):
            try:
                lo_v, hi_v = (np.unique([v for e, _ in q for v in e]) for q in _end_contours(points, cells, a))
            except ValueError:
                continue
            x_v = points[:, a]
            if x_v[lo_v].max() < x_v[hi_v].min() and np.isclose(x_v[lo_v].min(), x_v[used_v].min()) and \
                    np.isclose(x_v[hi_v].max(), x_v[used_v].max()):
                found.append(a)
    if len(found) != 1:
        raise MeshError("a surface-element beam SG needs one mesh axis whose two end planes hold only free element "
                        "edges (the two end cross-sections), axes found: %s" % ([("x", "y", "z")[a] for a in found]
                                                                                 or "none"))
    return found[0]


def _arc_mid(a_3, b_3, c_3):
    """Middle of the arc a-b of the circle through a, b and c.

    Parameters
    ----------
    a_3, b_3 : numpy.ndarray, shape (3,)
        Ends of an edge.
    c_3 : numpy.ndarray, shape (3,)
        A neighbouring contour node.

    Returns
    -------
    numpy.ndarray, shape (3,) or None
        The arc middle, None when the three points lie on a line.
    """
    u_3, v_3 = b_3 - a_3, c_3 - a_3
    w_3 = np.cross(u_3, v_3)
    if w_3 @ w_3 <= 1e-24 * (u_3 @ u_3) * (v_3 @ v_3):
        return None
    o_3 = a_3 + np.cross(w_3, u_3) * (v_3 @ v_3) / (2.0 * (w_3 @ w_3)) + \
        np.cross(v_3, w_3) * (u_3 @ u_3) / (2.0 * (w_3 @ w_3))
    m_3 = 0.5 * (a_3 + b_3) - o_3
    return o_3 + m_3 * (np.linalg.norm(a_3 - o_3) / np.linalg.norm(m_3))


def _end_contours(points, cells, ax):
    """The two contours of free element edges running more across the axis ax than along it.

    Parameters
    ----------
    points : array_like, shape (V, 3)
        Node coordinates.
    cells : list of list of int
        Surface elements, gmsh order.
    ax : int
        Beam axis.

    Returns
    -------
    (lo, hi) : tuple of list
        Each a list of (edge, element) with edge [end, end] or [end, end, mid], lo at the smaller ax coordinate.

    Raises
    ------
    MeshError
        The free edges do not form exactly two contours.
    """
    points = np.asarray(points, float)
    count, full = Counter(), {}
    for k, c in enumerate(cells):
        for a, b, m in element(2, len(c), "edges")["edges"]:
            key = (min(c[a], c[b]), max(c[a], c[b]))
            count[key] += 1
            full[key] = ([c[a], c[b]] + ([] if m is None else [c[m]]), k)
    keep = []
    for key, m in count.items():
        d_3 = points[key[1]] - points[key[0]]
        if m == 1 and abs(d_3[ax]) < np.linalg.norm(np.delete(d_3, ax)):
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
        raise MeshError("a surface segment needs two end contours of free element edges across its axis, found %d"
                        % len(groups))
    g = sorted(groups.values(), key=lambda q: np.mean([points[e[0], ax] for e, _ in q]))
    return g[0], g[1]


def segment_end_strips(points, cells, ax):
    """The two end cross-sections of a 3-D shell segment as prismatic surface strips periodic along the axis.

    Each end contour is moved into its mean plane and extruded along the axis, toward the inside of the segment, by
    its largest extent across the axis: one element per contour edge, of the same order as the edge (4-node from a
    2-node edge, 8- or 9-node from a 3-node edge, as the segment element). The periodic beam law of a strip gives the
    end cross-section V0 and V1 in the trace space of the segment elements, so a prismatic segment run through its
    two ends gives the law of its periodic route.

    Parameters
    ----------
    points : array_like, shape (V, 3)
        Node coordinates.
    cells : list of list of int
        Surface elements, gmsh order.
    ax : int
        Beam axis.

    Returns
    -------
    (lo, hi) : tuple of dict
        Keys of each: ``nodes`` (M,) segment node of each section node, ``points`` (2M + k, 3) the section nodes
        (in its mean plane), the same nodes moved along the axis, then the k middle-layer nodes of 3-node edges,
        ``cells`` (list of list of int) strip elements, gmsh order, ``parent`` (e,) segment element of each.

    Raises
    ------
    MeshError
        The two end cross-sections share nodes.
    """
    points = np.asarray(points, float)
    cross = [k for k in range(3) if k != ax]
    out = []
    for side, contour in enumerate(_end_contours(points, cells, ax)):
        used_m = np.unique([v for e, _ in contour for v in e]).astype(np.int64)
        g2l_v = np.full(len(points), -1, np.int64)
        g2l_v[used_m] = np.arange(len(used_m))
        ring_m3 = points[used_m].copy()
        ring_m3[:, ax] = ring_m3[:, ax].mean()
        shift_3 = np.zeros(3)
        shift_3[ax] = (1.0 if side == 0 else -1.0) * float(np.ptp(ring_m3[:, cross], axis=0).max())
        m = len(used_m)
        mid_l = np.unique([g2l_v[v] for e, _ in contour if len(e) == 3 for v in e]).astype(np.int64)
        mid_of = np.full(m, -1, np.int64)
        mid_of[mid_l] = 2 * m + np.arange(len(mid_l))
        strip, parent = [], []
        for e, k in contour:
            a, b = g2l_v[e[0]], g2l_v[e[1]]
            if len(e) == 2:
                strip.append([a, b, b + m, a + m])
            else:
                c = g2l_v[e[2]]
                quad = [a, b, b + m, a + m, c, mid_of[b], c + m, mid_of[a]]
                strip.append(quad + [mid_of[c]] if len(cells[k]) == 9 else quad)
            parent.append(k)
        out.append(dict(nodes=used_m, points=np.vstack([ring_m3, ring_m3 + shift_3, ring_m3[mid_l] + 0.5 * shift_3]),
                        cells=[[int(v) for v in q] for q in strip], parent=np.array(parent, np.int64)))
    if np.intersect1d(out[0]["nodes"], out[1]["nodes"]).size:
        raise MeshError("the two end cross-sections share nodes: the segment has no extent along its axis")
    return out[0], out[1]


def segment_end_sections(points, cells, ax):
    """The two end cross-sections of a 3-D shell segment as line-element SGs of 3-node elements.

    Parameters
    ----------
    points : array_like, shape (V, 3)
        Node coordinates.
    cells : list of list of int
        Surface elements, gmsh order.
    ax : int
        Beam axis.

    Returns
    -------
    (lo, hi) : tuple of dict
        Keys of each: ``nodes`` (M,) segment node of each section node, ``points`` (M + k, 3) those nodes then the
        k inserted mid nodes, ``cells`` (e, 3) line elements (two ends, mid node), ``parent`` (e,) segment element.

    Raises
    ------
    MeshError
        The two end cross-sections share nodes.
    """
    points = np.asarray(points, float)
    out = []
    for contour in _end_contours(points, cells, ax):
        lines, parent = [list(e) for e, _ in contour], [k for _, k in contour]
        used_m = np.unique([v for e in lines for v in e])
        g2l_v = np.full(len(points), -1, np.int64)
        g2l_v[used_m] = np.arange(len(used_m))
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
                    t0_3, t1_3 = points[x] - points[c], points[y] - points[x]
                    if np.arccos(np.clip(t0_3 @ t1_3 / np.linalg.norm(t0_3) / np.linalg.norm(t1_3), -1.0, 1.0)) \
                            < ARC_TURN:
                        arcs.append(_arc_mid(points[a], points[b], points[c]))
            arcs = [q for q in arcs if q is not None]
            new.append(np.mean(arcs, axis=0) if arcs else 0.5 * (points[a] + points[b]))
        new_k3 = np.array(new).reshape(-1, 3)
        cl, j = [], len(used_m)
        for e in lines:
            if len(e) == 2:
                cl.append([g2l_v[e[0]], g2l_v[e[1]], j])
                j += 1
            else:
                cl.append(list(g2l_v[e]))
        out.append(dict(nodes=used_m, points=np.vstack([points[used_m], new_k3]), cells=np.array(cl, np.int64),
                        parent=np.array(parent, np.int64)))
    if np.intersect1d(out[0]["nodes"], out[1]["nodes"]).size:
        raise MeshError("the two end cross-sections share nodes: the segment has no extent along its axis")
    return out[0], out[1]


def is_line_mesh(points, cells):
    """True when every element is a line element of 2 to 5 nodes.

    Parameters
    ----------
    points : array_like, shape (V, 3)
        Node coordinates.
    cells : list of list of int
        Element node ids, gmsh order.

    Returns
    -------
    bool
        One node count in 2 to 5, and each third node within a quarter of the end-to-end length of the line
        between the two ends.
    """
    lens = {len(c) for c in cells}
    if len(lens) != 1 or not lens <= {2, *LINE_NODES}:
        return False
    if lens == {2}:
        return True
    x_end = np.asarray(points, float)[np.asarray(cells, np.int64)]
    a_e3, b_e3, c_e3 = x_end[:, 0], x_end[:, 1], x_end[:, 2]
    t_e = np.clip(np.einsum("ei,ei->e", c_e3 - a_e3, b_e3 - a_e3) / np.einsum("ei,ei->e", b_e3 - a_e3, b_e3 - a_e3),
                  0.0, 1.0)
    off_e = np.linalg.norm(a_e3 + t_e[:, None] * (b_e3 - a_e3) - c_e3, axis=1)
    return bool(np.all(off_e < 0.25 * np.linalg.norm(b_e3 - a_e3, axis=1)))


def line_order(cells):
    """Nodes of each line element along the contour, first end to last end.

    Parameters
    ----------
    cells : array_like of int, shape (E, nl)
        Line elements in gmsh order (two ends, then the inner nodes from the first end).

    Returns
    -------
    numpy.ndarray of int64, shape (E, nl)
        Nodes in contour order.

    Raises
    ------
    MeshError
        Line elements that are not shell line elements of sg_elements.
    """
    cells = np.asarray(cells, np.int64)
    nl = cells.shape[1]
    element(1, nl, "tying")
    return cells[:, [0] + list(range(2, nl)) + [1]]


def strip_basis(nl, xi):
    """Lagrange basis of the strip of a line element: nl nodes along the contour by 2 along the beam axis.

    Parameters
    ----------
    nl : int
        Nodes of the line element.
    xi : numpy.ndarray, shape (P, 2)
        Parametric points (r along the contour, s along the beam axis).

    Returns
    -------
    phi_pn : numpy.ndarray, shape (P, 2 nl)
        Basis values, nodes counterclockwise (row s = -1 first to last, then row s = +1 last to first).
    dphi_dxi_pnp : numpy.ndarray, shape (P, 2 nl, 2)
        Parametric basis gradients.
    """
    rn_n = np.linspace(-1.0, 1.0, nl)
    r_p, s_p = xi[:, 0], xi[:, 1]
    L_pn = np.ones((len(r_p), nl))
    dL_pn = np.zeros((len(r_p), nl))
    for k in range(nl):
        for j in range(nl):
            if j == k:
                continue
            f_p = (r_p - rn_n[j]) / (rn_n[k] - rn_n[j])
            dL_pn[:, k] = dL_pn[:, k] * f_p + L_pn[:, k] / (rn_n[k] - rn_n[j])
            L_pn[:, k] = L_pn[:, k] * f_p
    ls_p2 = np.stack([0.5 * (1 - s_p), 0.5 * (1 + s_p)], axis=1)
    dls_2 = np.array([-0.5, 0.5])
    phi_pn = np.concatenate([L_pn * ls_p2[:, :1], L_pn[:, ::-1] * ls_p2[:, 1:]], axis=1)
    dr_pn = np.concatenate([dL_pn * ls_p2[:, :1], dL_pn[:, ::-1] * ls_p2[:, 1:]], axis=1)
    ds_pn = np.concatenate([L_pn * dls_2[0], L_pn[:, ::-1] * dls_2[1]], axis=1)
    return phi_pn, np.stack([dr_pn, ds_pn], axis=-1)


def strip_tables(nl):
    """Basis tables of the strip of a line element at its nl x 2 Gauss points.

    Parameters
    ----------
    nl : int
        Nodes of the line element.

    Returns
    -------
    dict
        ``phi_qn`` (Q, 2 nl), ``dphi_dxi_qnp`` (Q, 2 nl, 2), ``W_q`` (Q,), Q = 2 nl.
    """
    g_l, w_l = np.polynomial.legendre.leggauss(nl)
    xi_q2 = np.array([(a, b) for b in (-GAUSS_2, GAUSS_2) for a in g_l])
    W_q = np.array([wa for _ in (0, 1) for wa in w_l])
    phi_qn, dphi_dxi_qnp = strip_basis(nl, xi_q2)
    return dict(phi_qn=jnp.asarray(phi_qn), dphi_dxi_qnp=jnp.asarray(dphi_dxi_qnp), W_q=jnp.asarray(W_q))


def line_strip(points, cells, ax):
    """Line elements as strips one element deep along the beam axis.

    Parameters
    ----------
    points : array_like, shape (m, 3)
        Contour nodes.
    cells : array_like of int, shape (E, nl)
        Line elements along the contour (line_order).
    ax : int
        Beam axis.

    Returns
    -------
    x_end : jax.Array, shape (E, 2 nl, 3)
        Strip node coordinates.
    quad_nodes : numpy.ndarray of int64, shape (E, 2 nl)
        Contour node of each strip node.
    h : float
        Strip depth, the mean end-to-end element length.

    Raises
    ------
    MeshError
        A node-to-node piece of zero length.
    """
    points, cells = np.asarray(points, float), np.asarray(cells, np.int64)
    for k in range(cells.shape[1] - 1):            # every node-to-node piece of the element
        check_element_edges(points, cells[:, k:k + 2], np.arange(len(cells)))
    h = float(np.mean(np.linalg.norm(points[cells[:, -1]] - points[cells[:, 0]], axis=1)))
    ez_3 = np.zeros(3)
    ez_3[ax] = h
    quad_nodes = np.concatenate([cells, cells[:, ::-1]], axis=1)
    x_end = np.concatenate([points[cells], points[cells[:, ::-1]] + ez_3], axis=1)
    return jnp.asarray(x_end), quad_nodes, h


def _end_tangents(x_end):
    """Unit tangents dX/dr of line elements at both ends.

    Parameters
    ----------
    x_end : numpy.ndarray, shape (E, nl, 3)
        Nodes of line elements along the contour.

    Returns
    -------
    numpy.ndarray, shape (2, E, 3)
        Tangents at r = -1 and r = +1.
    """
    nl = x_end.shape[1]
    r_n = np.linspace(-1.0, 1.0, nl)
    d_2n = np.zeros((2, nl))
    for k, r0 in enumerate((-1.0, 1.0)):
        for a in range(nl):
            for m in range(nl):
                if m != a:
                    d_2n[k, a] += np.prod([(r0 - r_n[j]) / (r_n[a] - r_n[j]) for j in range(nl) if j not in (a, m)]) \
                        / (r_n[a] - r_n[m])
    t_2e3 = np.einsum("kn,end->ked", d_2n, x_end)
    return t_2e3 / np.linalg.norm(t_2e3, axis=2, keepdims=True)


def _on_wall(x_n3, s_n, t0_3, t1_3, q):
    """Point at arc length q along a polyline, continued straight along its end tangents beyond its ends.

    Parameters
    ----------
    x_n3 : numpy.ndarray, shape (n, 3)
        Polyline points.
    s_n : numpy.ndarray, shape (n,)
        Arc length of each point.
    t0_3, t1_3 : numpy.ndarray, shape (3,)
        Tangent into the wall at s = 0 and out of the wall at s = s[-1].
    q : float
        Arc length of the point.

    Returns
    -------
    numpy.ndarray, shape (3,)
        The point.
    """
    if q < 0.0:
        return x_n3[0] + q * t0_3
    if q > s_n[-1]:
        return x_n3[-1] + (q - s_n[-1]) * t1_3
    return np.array([np.interp(q, s_n, x_n3[:, k]) for k in range(3)])


def line_junctions(points, cells, e3, offset, sec):
    """Wall ends of a line-element SG joined through their mid-surface points.

    Parameters
    ----------
    points : array_like, shape (V, 3)
        Node coordinates.
    cells : array_like of int, shape (E, nl)
        Line elements along the contour (line_order).
    e3 : array_like, shape (E, 3)
        Wall normals.
    offset : array_like, shape (E,)
        Distance of each wall's mid-surface from its reference line along e3.
    sec : array_like of int, shape (E,)
        Section of each element.

    Returns
    -------
    points : numpy.ndarray, shape (V', 3)
        Moved nodes, then one new node per extra wall end at a junction.
    cells : numpy.ndarray of int64, shape (E, nl)
        Line elements on those nodes.
    links : numpy.ndarray of int64, shape (k, 2)
        [wall end node, shared node] of each link.
    r : numpy.ndarray, shape (k, 3)
        Wall end node minus shared node.
    clamped : int
        Wall ends whose slide was limited to SLIDE_SHARE of their wall.
    """
    points, cells = np.array(points, float), np.array(cells, np.int64)
    E = len(cells)
    tan_2e3 = _end_tangents(points[cells])
    nrm_e3, off_e = np.asarray(e3, float), np.asarray(offset, float)
    mid_e3 = nrm_e3 * off_e[:, None]
    ends = {}                                           # node -> [(element, side, tangent into the wall)]
    for e in range(E):
        ends.setdefault(cells[e, 0], []).append((e, 0, tan_2e3[0, e]))
        ends.setdefault(cells[e, -1], []).append((e, 1, -tan_2e3[1, e]))
    scale = float(np.ptp(points, axis=0).max())

    def split(v):
        w = ends[v]
        if len(w) != 2:
            return len(w) > 2
        (e, _, ta_3), (f, _, tb_3) = w
        return bool(np.arccos(np.clip(-ta_3 @ tb_3, -1.0, 1.0)) > JUNCTION_ANGLE or sec[e] != sec[f]
                    or abs(off_e[e] - off_e[f]) > 1e-12 * scale or nrm_e3[e] @ nrm_e3[f] < 0.0)
    junction = {v for v in ends if split(v)}

    walls = []                                          # [(start end, far end, nodes along the wall)]
    length, done = {}, set()                            # (element, side) at a junction -> length of its wall
    for v in sorted(junction):
        for e0, side0, _ in ends[v]:
            if (e0, side0) in done:
                continue
            seq, e, side = [], e0, side0                # walk the wall to its far end
            while True:
                seq += list(cells[e] if side == 0 else cells[e, ::-1])[(1 if seq else 0):]
                u = seq[-1]
                if u in junction or len(ends[u]) != 2 or u == seq[0]:
                    break
                (e, side, _), = [x for x in ends[u] if x[0] != e]
            far = (e, 1 - side)
            done |= {(e0, side0), far}
            seq_n = np.array(seq)
            walls.append(((e0, side0), far, seq_n))
            length[(e0, side0)] = length[far] = float(np.sum(np.linalg.norm(np.diff(points[seq_n], axis=0), axis=1)))

    slide = {}                                          # (element, side) at a junction -> slide along the wall
    for v in sorted(junction):
        w = ends[v]
        P_33 = sum(np.eye(3) - np.outer(t, t) for _, _, t in w)
        b_3 = sum((np.eye(3) - np.outer(t, t)) @ mid_e3[e] for e, _, t in w)
        lam_3, U_33 = np.linalg.eigh(P_33)
        Y_3 = np.zeros(3)                               # X - shared node, built from the stiffest directions of P
        for k in np.argsort(-lam_3):                    # added while every wall end stays within its reach
            if lam_3[k] <= 1e-8 * lam_3.max():
                break
            Yk_3 = Y_3 + U_33[:, k] * (U_33[:, k] @ b_3) / lam_3[k]
            if any(abs(Yk_3 @ t) > SLIDE_SHARE * length[(e, side)] for e, side, t in w):
                break
            Y_3 = Yk_3
        for e, side, t in w:
            slide[(e, side)] = float(Y_3 @ t)

    new_v3, end_pt, clamped = points.copy(), {}, 0
    for (e0, side0), far, seq in walls:
        e, side = far[0], 1 - far[1]
        x_n3 = points[seq]
        s_n = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(x_n3, axis=0), axis=1))])
        d = []
        for k in ((e0, side0), far):
            dk = slide.get(k, 0.0)
            if abs(dk) > SLIDE_SHARE * s_n[-1]:
                dk, clamped = np.sign(dk) * SLIDE_SHARE * s_n[-1], clamped + 1
            d.append(dk)
        t0_3, t1_3 = tan_2e3[0 if side0 == 0 else 1, e0] * (1 if side0 == 0 else -1), \
            tan_2e3[1 - side if side == 0 else 0, e] * (1 if side == 0 else -1)
        q_n = d[0] + s_n * (s_n[-1] - d[0] - d[1]) / s_n[-1]
        for a in range(1, len(seq) - 1):
            new_v3[seq[a]] = _on_wall(x_n3, s_n, t0_3, t1_3, q_n[a])
        end_pt[(e0, side0)], end_pt[far] = _on_wall(x_n3, s_n, t0_3, t1_3, q_n[0]), \
            _on_wall(x_n3, s_n, t0_3, t1_3, q_n[-1])

    new_cells, new_pts, links, r = cells.copy(), [], [], []
    for v in sorted(junction):
        (e, side, _), *rest = ends[v]
        new_v3[v] = end_pt[(e, side)]                   # the first wall end keeps the shared node
        for f, sf, _ in rest:                           # the other wall ends get their own node, linked to it
            links.append((len(points) + len(new_pts), v))
            new_pts.append(end_pt[(f, sf)])
            r.append(end_pt[(f, sf)] - new_v3[v])
            new_cells[f, 0 if sf == 0 else -1] = links[-1][0]
    out_v3 = np.vstack([new_v3] + ([np.array(new_pts)] if new_pts else []))
    return out_v3, new_cells, np.array(links, np.int64).reshape(-1, 2), np.array(r, float).reshape(-1, 3), clamped
