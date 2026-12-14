"""sg_constraints.py -- periodicity of the SG faces, periodic renumbering, Dirichlet values and Lagrange rows.

points:         SG node coordinates (V, d)
cells:          element connectivity, a list of them for mixed element batches (E, N)
n_model:        macro model, 1 beam, 2 plate, 3 solid (int)
ndof:           dofs per node, 3 solid, 6 shell (int)
axes:           macro directions to check, columns of points (k,)
mesh_axes:      axis of the yaml mesh (0 = x1) of each column of points, None = the same order (d,)
aperiodic:      header override, 1 forces the aperiodic route along the first macro direction (int)
ech:            name of the .ech file the screen lines point to (str)
report:         periodicity of each checked direction, from detect_periodicity (dict)
periodic_cells: element connectivity on the periodic nodes, reduced numbering (E, N)
dof_map:        full dof -> master full dof (V*ndof,)
n_unique:       dofs of the solve (int)
x_end:          element node coordinates (E, N, d)
phi_qn:         basis values (Q, N)
dphi_dxi_qnp:   parametric basis gradients (Q, N, p)
W_q:            quadrature weights (Q,)
K_csr:          assembled fluctuation stiffness (n, n)
B:              right-hand side columns (n, m)
G:              constraint rows (k, n)
ref:            2-norm of every live constraint row after scaling (float)
face_fields:    fluctuation columns of each boundary SG, node-major (M*ndof, m)
face_nodes:     parent node of each boundary SG node (M,)
node_map:       parent node -> reduced node of the solve, None = identity (V,)
dep_dofs:       constrained dofs of the parent (n_dep,)
values:         prescribed values of the constrained dofs, one column per macro strain (n_dep, m)
n_sg:           SG dimension (int)
node_w:         int N_a dV of each reduced node (V,)
twist:          Lagrange row of the rigid rotation about the beam axis (n,)

shell:
e3:             wall normal of each element (E, 3)
perm:           axes (beam axis, cross-section axis 1, cross-section axis 2) (3,)
h:              strip depth of line elements, 1 for surface elements (float)
line:           True: line element strips, nl - 1 drilling rows per element, False: surface elements, one drilling
                row per node (bool)
links:          wall end node and shared node of each rigid link of the wall junctions (j, 2)
r:              wall end node minus shared node (j, 3)
"""
from functools import partial

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

import jax
import jax.numpy as jnp

from opensg.sg_assembly import _shell_op_rows, _shell_points

jax.config.update("jax_enable_x64", True)

PERIODIC_RTOL = 1e-6     # tied as they are: gap <= PERIODIC_RTOL x SG extent along the direction
ADJUST_H = 0.1           # face node within ADJUST_H x h of its face plane, partner within ADJUST_H x h: moved and tied
ADJUST_SHARE = 0.02      # at most this share of the nodes of one face may be moved
COLLAPSE = 0.1           # a move may not shrink an element corner Jacobian below COLLAPSE x its value before
PLANE_REACH_H = 2.0      # face plane searched within PLANE_REACH_H x h of the extreme node
MATCH_K = 8              # partner candidates of each leftover node in the one-to-one matching
TIED_VALUES_RTOL = 1e-9  # two tied boundary nodes: values agree to this share of the largest value
EMPTY_ROW_RTOL = 1e-12   # a constraint row is empty when its 2-norm is below this share of the largest row

# h of a node: the shortest element edge at the node (the local node spacing)
# corner neighbours of each corner by element dimension and corner count, gmsh order
_CORNER_NBR = {(1, 2): [[1], [0]],
               (2, 3): [[1, 2], [2, 0], [0, 1]],
               (2, 4): [[1, 3], [2, 0], [3, 1], [0, 2]],
               (3, 4): [[1, 2, 3], [2, 0, 3], [0, 1, 3], [1, 0, 2]],
               (3, 8): [[1, 3, 4], [2, 0, 5], [3, 1, 6], [0, 2, 7], [7, 5, 0], [4, 6, 1], [5, 7, 2], [6, 4, 3]]}
_N_CORNERS = {(1, 2): 2, (2, 3): 3, (2, 6): 3, (2, 4): 4, (2, 8): 4, (2, 9): 4,
              (3, 4): 4, (3, 10): 4, (3, 8): 8}


def macro_axes(n_model, n_sg):
    """In:  n_model, n_sg (a 3-D beam SG has its beam axis in column 0)
    Out: tuple of the columns of points whose two faces are tied"""
    if n_sg == 3:
        return {1: (0,), 2: (0, 1), 3: (0, 1, 2)}[n_model]
    if n_sg == 2:
        return {1: (), 2: (0,), 3: (0, 1)}[n_model]
    return (0,) if n_model == 3 else ()


def _batches(cells):
    """In: cells (E, N) or a list of them.  Out: list of int64 (E_k, N_k) batches."""
    is_list = isinstance(cells, (list, tuple)) and len(cells) and np.ndim(cells[0]) == 2
    return [np.asarray(c, np.int64) for c in (cells if is_list else [cells])]


def node_edge_length(points, cells, near):
    """In:  points (V, d), cells, near (V,) bool nodes that need it
    Out: h (V,) shortest node-to-node distance in the elements touching a near node, inf elsewhere"""
    pts = np.asarray(points, float)
    h = np.full(len(pts), np.inf)
    for c in _batches(cells):
        c = c[near[c].any(1)]
        if not len(c) or c.shape[1] < 2:
            continue
        nn = c.shape[1]
        i, j = np.triu_indices(nn, 1)
        d = np.linalg.norm(pts[c[:, i]] - pts[c[:, j]], axis=2).min(1)
        np.minimum.at(h, c.ravel(), np.repeat(d, nn))
    return h


def _box_gap(pts, lo, hi, inplane):
    """In:  pts (V, d), lo / hi face nodes, inplane columns
    Out: largest difference of the two in-face bounding boxes (float)"""
    if not inplane:
        return 0.0
    a, b = pts[lo][:, inplane], pts[hi][:, inplane]
    return float(max(np.abs(a.min(0) - b.min(0)).max(), np.abs(a.max(0) - b.max(0)).max()))


def _face_plane(x, side, reach, tol):
    """In:  x (V,) coordinates along the direction, side -1 low face / +1 high face, reach search depth, tol
    Out: plane coordinate, the outermost coordinate shared within tol by at least half as many nodes as the largest
         such group within reach of the extreme (a few nodes off the plane do not move it)"""
    s = side * x
    v = np.sort(s[s >= s.max() - reach])[::-1]
    gid = np.concatenate([[0], np.cumsum(-np.diff(v) > tol)])
    cnt = np.bincount(gid)
    return side * float(np.median(v[gid == np.flatnonzero(2 * cnt >= cnt.max())[0]]))


def _rows(pts, node, partner, gap, h, new=None):
    """In:  pts (V, d), node (k,), partner (k,) or -1, gap (k,), h (V,) local spacing, new (k, d) moved coordinates
    Out: list of report rows {node, xyz, partner, gap, move_h} (+ new)"""
    out = []
    for k, (n, p, g) in enumerate(zip(node, partner, gap)):
        r = dict(node=int(n), xyz=[float(v) for v in pts[n]], partner=int(p), gap=float(g),
                 move_h=float(g / h[n]) if h[n] > 0 else float("inf"))
        if new is not None:
            r["new"] = [float(v) for v in new[k]]
        out.append(r)
    return out


def _off_plane_rows(pts, big, small, shift, cand, h, tol):
    """In:  pts (V, d), big / small face nodes (the face with more / fewer nodes), shift (d,) maps big onto small,
         cand (k,) nodes near the small face plane but off it, h (V,), tol
    Out: rows, one per big-face node without a partner on the small face: the off-plane node nearest its image
         (within that node's h, partner = the big-face node), else the big-face node (partner -1)"""
    gap, j = cKDTree(pts[small]).query(pts[big] + shift)
    miss = gap > np.maximum(tol, ADJUST_H * np.minimum(h[big], h[small[j]]))
    lack, gap = big[miss], gap[miss]
    if not len(lack):
        return []
    rows = []
    ok = np.zeros(len(lack), bool)
    if len(cand):
        d, i = cKDTree(pts[cand]).query(pts[lack] + shift)
        ok = d <= h[cand[i]]
        rows = _rows(pts, cand[i[ok]], lack[ok], d[ok], h)
    return rows + _rows(pts, lack[~ok], np.full(int((~ok).sum()), -1), gap[~ok], h)


def _corner_ratio(before, after, c, p):
    """In:  before / after (V, d) coordinates, c (E, N) elements in gmsh order, p element dimension
    Out: (E,) smallest ratio over the corners of <corner Jacobian after, before> / |before|^2 (< 0: inverted)"""
    nbr = np.asarray(_CORNER_NBR[(p, _N_CORNERS[(p, c.shape[1])])])
    corner = np.arange(len(nbr))
    out = []
    for X in (before[c], after[c]):
        T = X[:, nbr] - X[:, corner][:, :, None]            # (E, corners, p, d)
        if p == X.shape[-1]:
            out.append(np.linalg.det(T)[..., None])
        elif p == 1:
            out.append(T[:, :, 0])
        else:
            out.append(np.cross(T[:, :, 0], T[:, :, 1]))
    return ((out[0] * out[1]).sum(-1) / (out[0] * out[0]).sum(-1)).min(1)


def _guard(pts, new_pts, cells, moved, ndof):
    """In:  pts / new_pts (V, d) before and after the moves, cells, moved (V,) bool, ndof
    Out: (V,) bool nodes of the elements a move inverts or collapses (corner Jacobian ratio below COLLAPSE)"""
    bad = np.zeros(len(pts), bool)
    for c in _batches(cells):
        c = c[moved[c].any(1)]
        if not len(c):
            continue
        p = (1 if c.shape[1] == 2 else 2) if ndof == 6 else pts.shape[1]
        hit = _corner_ratio(pts, new_pts, c, p) < COLLAPSE
        bad[c[hit]] = True
    return bad & moved


def _match(pts, left_hi, left_lo, shift):
    """In:  pts (V, d), left_hi / left_lo leftover nodes of the two faces (k,), shift (d,) maps hi onto lo
    Out: partner (k,) lo node of each left_hi node (minimum total distance, one to one), gap (k,), or None"""
    k = min(MATCH_K, len(left_lo))
    d, j = cKDTree(pts[left_lo]).query(pts[left_hi] - shift, k=k)
    d, j = d.reshape(len(left_hi), k), j.reshape(len(left_hi), k)
    rows = np.repeat(np.arange(len(left_hi)), k)
    # every weight is shifted by the same positive amount: a stored zero would read as no edge
    G = sp.csr_matrix((d.ravel() + 1.0 + d.max(), (rows, j.ravel())), shape=(len(left_hi), len(left_lo)))
    try:
        r, col = min_weight_full_bipartite_matching(G)
    except ValueError:
        return None
    col = col[np.argsort(r)]
    return left_lo[col], np.linalg.norm(pts[left_hi] - shift - pts[left_lo[col]], axis=1)


def _movers(pts, pair_hi, pair_lo, p0, p1, axis, shift):
    """In:  pts (V, d), pair_hi / pair_lo paired face nodes (k,), face planes p0 / p1, axis, shift (d,)
    Out: mover (k,) the node of each pair farther from its face plane (the hi node when equal), partner (k,),
         new (k, d) the partner's image, where the mover goes"""
    lo_moves = np.abs(pts[pair_lo, axis] - p0) > np.abs(pts[pair_hi, axis] - p1)
    mover = np.where(lo_moves, pair_lo, pair_hi)
    partner = np.where(lo_moves, pair_hi, pair_lo)
    return mover, partner, pts[partner] + np.where(lo_moves, -1.0, 1.0)[:, None] * shift


def _off_plane(pts, cells, x, x0, x1, tol, L):
    """In:  pts (V, d), cells, x (V,) coordinate along the direction, x0, x1 face planes, tol, L extent
    Out: True when a node off the face planes by more than tol lies within ADJUST_H x h of one of them"""
    d = np.minimum(np.abs(x - x0), np.abs(x - x1))
    near = (d > tol) & (d <= ADJUST_H * L)
    if not near.any():
        return False
    return bool((d[near] <= ADJUST_H * node_edge_length(pts, cells, near)[near]).any())


def check_direction(points, cells, axis, ndof, name):
    """In:  points (V, d), cells, axis, ndof, name of the direction for the messages
    Out: report of one direction {axis, name, decision, reason, nearly, tol, extent, n_lo, n_hi, lo, hi (n,),
         max_gap, max_move_h, adjusted rows (with new coordinates), unmatched rows, pairs (hi, lo) of the tie}"""
    pts = np.asarray(points, float)
    x = pts[:, axis]
    x0, x1 = float(x.min()), float(x.max())
    L = x1 - x0
    tol = PERIODIC_RTOL * L
    inplane = [k for k in range(pts.shape[1]) if k != axis]
    shift = np.zeros(pts.shape[1])
    shift[axis] = L
    rep = dict(axis=int(axis), name=name, tol=tol, extent=L, max_gap=0.0, max_move_h=0.0, adjusted=[], unmatched=[],
               pairs=None, decision="aperiodic", reason="", nearly=False, forced=False)
    # exact faces: the usual periodic mesh is done here without element edge lengths
    lo = np.flatnonzero(np.abs(x - x0) <= tol)
    hi = np.flatnonzero(np.abs(x - x1) <= tol)
    rep.update(n_lo=int(len(lo)), n_hi=int(len(hi)), lo=lo, hi=hi)
    if len(lo) == len(hi) and len(lo) and _box_gap(pts, lo, hi, inplane) <= tol:
        gap, j = cKDTree(pts[lo]).query(pts[hi] - shift)
        if gap.max() <= tol and np.bincount(j, minlength=len(lo)).max() == 1 and not _off_plane(pts, cells, x, x0,
                                                                                                    x1, tol, L):
            rep.update(decision="periodic", pairs=(hi, lo[j]), max_gap=float(gap.max()))
            return rep
    # face planes robust to a few off-plane nodes, face nodes within ADJUST_H x h of them
    e = [int(np.argmin(x)), int(np.argmax(x))]
    ends = np.zeros(len(x), bool)
    ends[e] = True
    h = node_edge_length(pts, cells, near=ends)
    reach = [PLANE_REACH_H * h[k] if np.isfinite(h[k]) else tol for k in e]
    p0, p1 = _face_plane(x, -1.0, reach[0], tol), _face_plane(x, 1.0, reach[1], tol)
    L = p1 - p0
    tol = PERIODIC_RTOL * L
    shift[axis] = L
    band = (np.abs(x - p0) <= ADJUST_H * L) | (np.abs(x - p1) <= ADJUST_H * L)
    h = node_edge_length(pts, cells, near=band)
    h = np.where(np.isfinite(h), h, 0.0)
    allow = np.maximum(tol, ADJUST_H * np.where(band, h, 0.0))
    lo = np.flatnonzero(np.abs(x - p0) <= allow)
    hi = np.flatnonzero(np.abs(x - p1) <= allow)
    n_face = max(len(lo), len(hi))
    rep.update(tol=tol, extent=L, n_lo=int(len(lo)), n_hi=int(len(hi)), lo=lo, hi=hi)
    if len(lo) != len(hi) or not len(lo):
        rep["reason"] = "face node counts %d and %d differ" % (len(lo), len(hi))
        if len(lo) and len(hi) and abs(len(lo) - len(hi)) <= ADJUST_SHARE * n_face:
            big, small, sgn, p, r = (lo, hi, 1.0, p1, reach[1]) if len(lo) > len(hi) else (hi, lo, -1.0, p0, reach[0])
            off = np.abs(x - p) <= r
            off[small] = False
            h_off = node_edge_length(pts, cells, near=off)
            h = np.where(off & np.isfinite(h_off), h_off, h)
            rep["unmatched"] = _off_plane_rows(pts, big, small, sgn * shift, np.flatnonzero(off), h, tol)
            rep["max_gap"] = float(max([u["gap"] for u in rep["unmatched"]], default=0.0))
            rep["nearly"] = True
        return rep
    # one-to-one pairs within ADJUST_H x h, the rest are leftovers
    gap, j = cKDTree(pts[lo]).query(pts[hi] - shift)
    claims = np.bincount(j, minlength=len(lo))
    h_pair = np.minimum(h[hi], h[lo[j]])
    ok = (gap <= np.maximum(tol, ADJUST_H * h_pair)) & (claims[j] == 1)
    taken = np.zeros(len(lo), bool)
    taken[j[ok]] = True
    pair_hi, pair_lo, pair_gap = hi[ok], lo[j[ok]], gap[ok]
    left_hi, left_lo = hi[~ok], lo[~taken]
    n_off = int((pair_gap > tol).sum()) + len(left_hi)
    rep["max_gap"] = float(gap.max())
    limit = ADJUST_SHARE * n_face
    # more than ADJUST_SHARE of the face off: aperiodic, no nearly-periodic warning and no node rows
    if n_off > limit:
        rep["reason"] = "%d of %d face nodes are off their partner by more than the tolerance (at most %d may move)" \
                        ", in-face bounding boxes differ by %.3g" % (n_off, n_face, int(limit),
                                                                       _box_gap(pts, lo, hi, inplane))
        return rep
    if len(left_hi):
        m = _match(pts, left_hi, left_lo, shift)
        if m is None:
            rep.update(reason="no one-to-one pairing of the %d leftover face nodes" % len(left_hi), nearly=True,
                       unmatched=_rows(pts, left_hi, np.full(len(left_hi), -1), gap[~ok], h))
            return rep
        pair_hi, pair_lo = np.concatenate([pair_hi, left_hi]), np.concatenate([pair_lo, m[0]])
        pair_gap = np.concatenate([pair_gap, m[1]])
    far = pair_gap > tol
    a_gap = pair_gap[far]
    mover, partner, new = _movers(pts, pair_hi[far], pair_lo[far], p0, p1, axis, shift)
    rep["max_gap"] = float(pair_gap.max())
    new_pts = pts.copy()
    new_pts[mover] = new
    moved = np.zeros(len(pts), bool)
    moved[mover] = True
    bad = moved & ~(np.linalg.norm(new_pts - pts, axis=1) <= h)
    bad |= _guard(pts, new_pts, cells, moved, ndof)
    if bad.any():
        k = bad[mover]
        rep.update(reason="%d moves are larger than the local spacing or invert or collapse an element"
                          % int(k.sum()), nearly=True, unmatched=_rows(pts, mover[k], partner[k], a_gap[k], h))
        return rep
    rep["adjusted"] = _rows(pts, mover, partner, a_gap, h, new=new)
    rep.update(decision="periodic", pairs=(pair_hi, pair_lo),
               max_move_h=max([r["move_h"] for r in rep["adjusted"]], default=0.0))
    return rep


def direction_line(rep, ech=""):
    """In: rep one direction, ech.  Out: str, the screen line of the decision."""
    see = ", see %s" % (ech or "the .ech report")
    if rep["decision"] == "periodic":
        if not rep["adjusted"]:
            return " periodic along %s: %s face nodes tied" % (rep["name"], format(rep["n_hi"], ","))
        big = max(rep["adjusted"], key=lambda r: r["gap"])
        return " periodic along %s: %d of %s face nodes adjusted (largest move %.2g = %.2g of the local spacing)%s" \
               % (rep["name"], len(rep["adjusted"]), format(rep["n_hi"], ","), big["gap"], big["move_h"], see)
    s = " aperiodic along %s: %s" % (rep["name"], rep["reason"])
    if rep["nearly"]:
        s += ". WARNING: the faces look nearly periodic, fix the mesh to run the periodic route%s" % see
    return s


def detect_periodicity(points, cells, axes, ndof=3, aperiodic=0, mesh_axes=None, ech="", verbose=True):
    """In:  points (V, d) float array, cells, axes, ndof, aperiodic, mesh_axes, ech, verbose
    Out: report {axis: check_direction dict}, each direction checked on the points the previous ones moved,
         one screen line per direction. The adjusted nodes are moved in points itself."""
    pts = points
    names = ["x%d" % (k + 1) for k in (range(pts.shape[1]) if mesh_axes is None else mesh_axes)]
    report = {}
    for k, a in enumerate(axes):
        rep = check_direction(pts, cells, a, ndof, names[a])
        if aperiodic and k == 0 and rep["decision"] == "periodic":
            rep.update(decision="aperiodic", forced=True, pairs=None, adjusted=[], reason="aperiodic: 1 in the header")
        rep["mesh_axes"] = list(range(pts.shape[1])) if mesh_axes is None else list(mesh_axes)
        report[a] = rep
        for r in rep["adjusted"]:
            pts[r["node"]] = r["new"]
        if verbose:
            print(direction_line(rep, ech))
    return report


def tie_nodes(n_nodes, report):
    """In:  n_nodes, report.  Out: node map (V,) slave -> master over the periodic directions, chains resolved"""
    m = np.arange(n_nodes)
    for rep in report.values():
        if rep["pairs"] is not None:
            m[rep["pairs"][0]] = rep["pairs"][1]
    for _ in report:            # a chain has at most one link per direction
        m = m[m]
    return m


def _numbering(n_nodes, report):
    """In:  n_nodes, report.  Out: master (V,), reduced node of each node (V,) int32, number of reduced nodes.
    Masters are numbered in node order, slaves through their master."""
    master = tie_nodes(n_nodes, report)
    is_master = master == np.arange(n_nodes)
    return master, (np.cumsum(is_master, dtype=np.int32) - 1)[master], int(is_master.sum())


def periodic_remap(points, cells, n_model, report=None, ndof=3):
    """In:  points (V, d), cells (E, N) or list of batches, n_model, report (None = detect on the macro axes), ndof
    Out: periodic_cells (E, N) int32 (list for batches), dof_map (V*ndof,) int64, n_unique, report,
         points (V, d), the adjusted nodes moved by detect_periodicity when report is None"""
    pts = np.array(points, float) if report is None else np.asarray(points, float)
    if report is None:
        report = detect_periodicity(pts, cells, macro_axes(n_model, pts.shape[1]), ndof, verbose=False)
    master, node_to_red, n_master = _numbering(len(pts), report)
    red = [node_to_red[c] for c in _batches(cells)]
    is_list = isinstance(cells, (list, tuple)) and len(cells) and np.ndim(cells[0]) == 2
    dof_map = (master[:, None] * ndof + np.arange(ndof)).ravel()
    return (red if is_list else red[0]), dof_map, ndof * n_master, report, pts


def expand_columns(X, n_nodes, report, ndof=3):
    """In:  X (n, m) on the reduced dofs, n_nodes, report, ndof.  Out: (n_nodes*ndof, m) on every node."""
    red = _numbering(n_nodes, report)[1].astype(np.int64)
    return np.asarray(X)[(red[:, None] * ndof + np.arange(ndof)).ravel()]


def reduced_node_map(dof_map, ndof=3):
    """In: dof_map (V*ndof,), ndof.  Out: (V,) full node -> reduced node."""
    master = np.asarray(dof_map)[::ndof] // ndof
    return (np.cumsum(master == np.arange(len(master))) - 1)[master]


def boundary_values(face_fields, face_nodes, ndof, node_map=None):
    """In:  face_fields list of (M_k*ndof, m), face_nodes list of (M_k,), ndof, node_map (V,) or None
    Out: dep_dofs (n_dep,) int64 sorted, values (n_dep, m), all dofs of every boundary node"""
    dofs, vals = [], []
    for F, nodes in zip(face_fields, face_nodes):
        nodes = np.asarray(nodes, np.int64)
        red = nodes if node_map is None else np.asarray(node_map)[nodes]
        dofs.append((red[:, None] * ndof + np.arange(ndof)).ravel())
        vals.append(np.asarray(F, float).reshape(len(nodes) * ndof, -1))
    dofs, vals = np.concatenate(dofs), np.concatenate(vals)
    dep, first, inv = np.unique(dofs, return_index=True, return_inverse=True)
    values = vals[first]
    jump = np.abs(vals - values[inv]).max(initial=0.0)
    if jump > TIED_VALUES_RTOL * np.abs(vals).max(initial=0.0):
        raise ValueError("boundary values disagree by %.3g on a node tied to another boundary node" % jump)
    return dep, values


def dirichlet_lift(K_csr, B, dep_dofs, values):
    """In:  K_csr (n, n), B (n, m), dep_dofs (n_dep,), values (n_dep, m)
    Out: (n, m) B - K U_b on the free rows and values on the constrained rows, U_b = values on dep_dofs"""
    B = np.array(B, float)
    Ub = np.zeros_like(B)
    Ub[dep_dofs] = values
    B -= np.asarray(K_csr @ Ub)
    B[dep_dofs] = values
    return B


def restore_dirichlet(X, dep_dofs, values):
    """In: X (n, m), dep_dofs, values.  Out: (n, m) X with X[dep_dofs] = values."""
    X = np.array(X, float)
    X[dep_dofs] = values
    return X


@partial(jax.jit, static_argnames=["N_primal"])
def _rigid_body_ops(x_unique, x_end, dphi_dxi_qnp, phi_qn, W_q, periodic_cells, N_primal):
    dim = x_unique.shape[1]
    y_coords = x_unique[:, dim - 2]
    z_coords = x_unique[:, dim - 1]
    num_nodes = N_primal // 3
    psi_0 = jnp.tile(jnp.array([1., 0., 0.]), num_nodes)
    psi_1 = jnp.tile(jnp.array([0., 1., 0.]), num_nodes)
    psi_2 = jnp.tile(jnp.array([0., 0., 1.]), num_nodes)
    psi_3 = jnp.zeros(N_primal).at[1::3].set(-z_coords).at[2::3].set(y_coords)
    Psi = jnp.column_stack([psi_0, psi_1, psi_2, psi_3])
    E_elem, N_nodes = x_end.shape[0], x_end.shape[1]

    def element_Dc(x_nd):
        J = jnp.einsum("nd,qnp->qdp", x_nd, dphi_dxi_qnp)
        dV = jnp.abs(jnp.linalg.det(J)) * W_q
        dphi_dx = jnp.einsum("qpd,qnp->qnd", jnp.linalg.inv(J), dphi_dxi_qnp)
        idx_y = dphi_dx.shape[-1] - 2       # 1-D SG (plate layup): -1, its twist column is not used
        idx_z = dphi_dx.shape[-1] - 1
        int_dphi_dy = jnp.einsum("qn,q->n", dphi_dx[..., idx_y], dV)
        int_dphi_dz = jnp.einsum("qn,q->n", dphi_dx[..., idx_z], dV)
        tw = jnp.zeros(N_nodes * 3).at[1::3].set(int_dphi_dz).at[2::3].set(-int_dphi_dy)
        return jnp.einsum("qn,q->n", phi_qn, dV), tw

    int_phi, tw = jax.vmap(element_Dc)(x_end)
    dof_map = ((periodic_cells * 3).reshape(E_elem, N_nodes, 1)
               + jnp.array([0, 1, 2])).reshape(E_elem, N_nodes * 3)
    node_w = jnp.zeros(num_nodes).at[periodic_cells.ravel()].add(int_phi.ravel())
    return Psi, node_w, jnp.zeros(N_primal).at[dof_map.ravel()].add(tw.ravel())


def rigid_rows(node_w, ndof, twist=None):
    """Rigid-body Lagrange rows of every route (solid and shell, beam, plate and solid models).
    In:  node_w (V,) int N_a dV of each reduced node, ndof 3 solid | 6 shell,
         twist (V*ndof,) row of the rigid rotation about the beam axis, None = no twist row
    Out: C (V*ndof, 3 | 4) columns <w1> <w2> <w3> (and the twist row)"""
    node_w = np.asarray(node_w, float)
    C = np.zeros((len(node_w) * ndof, 3 if twist is None else 4))
    for k in range(3):
        C[k::ndof, k] = node_w
    if twist is not None:
        C[:, 3] = twist
    return C


def rigid_body_rows(points, dof_map, x_end, dphi_dxi_qnp, phi_qn, W_q, periodic_cells):
    """In:  points (V, d) of a 1-D, 2-D or 3-D SG, dof_map (V*3,), element tables, periodic_cells (E, N)
    Out: Psi (n, 4) translations + twist [0, -z, y], Dc (n, 4) Lagrange columns <w1> <w2> <w3> and the twist
         (beam: all 4, plate and solid: the first 3)"""
    uniq = np.unique(np.asarray(dof_map)[::3] // 3)
    x_unique = jnp.asarray(np.asarray(points, float)[uniq])
    Psi, node_w, twist = _rigid_body_ops(x_unique, jnp.asarray(x_end), dphi_dxi_qnp, phi_qn, W_q,
                                         jnp.asarray(periodic_cells), 3 * len(uniq))
    return np.asarray(Psi), rigid_rows(node_w, 3, np.asarray(twist))


def live_constraint_rows(G, ref):
    """In:  G (k, n) sparse rows, ref row 2-norm
    Out: G_scaled (k', n) csr without empty rows, kept (k',) row ids"""
    G = sp.csr_matrix(G)
    nrm = np.sqrt(np.asarray(G.multiply(G).sum(axis=1)).ravel())
    keep = np.nonzero(nrm > EMPTY_ROW_RTOL * max(float(nrm.max(initial=0.0)), 1e-300))[0]
    return sp.diags(float(ref) / nrm[keep]) @ G[keep], keep


# ---- msg: shell

def _drill_surface(x_nd, e3_e, phi_qn, dphi_dxi_qnp, W_q, perm):
    """Drilling rows of one surface element, one Lagrange multiplier per node: int_e N_a DR dA = 0,
    DR = om.n - 1/2 [(w.a2),1 - (w.a1),2] over the Gauss points.  Out: Ch (N, 6N) on the element dofs."""
    D1, D2, dJ, xi1, xi2, yv, _, _ = _shell_points(x_nd, e3_e, phi_qn, dphi_dxi_qnp, perm)
    Dr = jax.vmap(partial(_shell_op_rows, "h"))(phi_qn, D1, D2, xi1, xi2, yv)[1]
    return (phi_qn * (dJ * W_q)[:, None]).T @ Dr


def _drill_weights(phi_qn):
    """Multiplier shape of the drilling rows of one line element strip of nl = N / 2 nodes: the Legendre polynomials
    P_0 .. P_{nl-2} of the contour coordinate r (nl - 1 rows, one per drilling rotation the element adds to the
    contour).  Out: (Q, nl - 1)."""
    nl = phi_qn.shape[1] // 2
    rn = np.linspace(-1.0, 1.0, nl)
    r = phi_qn @ jnp.asarray(np.concatenate([rn, rn[::-1]]))
    P = [jnp.ones_like(r), r]
    for j in range(1, nl - 2):
        P.append(((2 * j + 1) * r * P[j] - j * P[j - 1]) / (j + 1))
    return jnp.stack(P[:nl - 1], axis=1)


def _drill_strip(x_nd, e3_e, phi_qn, dphi_dxi_qnp, W_q, perm):
    """Drilling rows of one line element of the solid model (n_model 3) on its strip: int_e P_k DR dA = 0,
    k = 0 .. nl - 2, DR = om.n - 1/2 [(w.a2),1 - (w.a1),2].  Out: Ch (nl - 1, 6N) on the element dofs."""
    D1, D2, dJ, xi1, xi2, yv, _, _ = _shell_points(x_nd, e3_e, phi_qn, dphi_dxi_qnp, perm)
    Wt = _drill_weights(phi_qn) * (dJ * W_q)[:, None]
    return Wt.T @ jax.vmap(partial(_shell_op_rows, "h"))(phi_qn, D1, D2, xi1, xi2, yv)[1]


def _drill_beam(x_nd, e3_e, phi_qn, dphi_dxi_qnp, W_q, perm, line):
    """Drilling rows of one element of the beam model (n_model 1): int_e P DR dA = 0,
    DR = C33 om3 + C3b om_b - S/2,
    S = k1 (x11 Rn2 - x12 Rn1) + w'_i (x11 x_i;2 - x12 x_i;1) + (w_i|1 x_i;2 - w_i|2 x_i;1).
    P: line element strip, the Legendre polynomials P_k of the contour coordinate, k = 0 .. nl - 2 (nl x 2 Gauss),
    surface element of a 3-D segment, the node basis N_a (one multiplier per node).
    Out: Ch (k, 6N) on w, Cl (k, 6N) on w', Ce (k, 4) on the macro strain [g11 k1 k2 k3]."""
    D1, D2, dJ, xi1, xi2, yv, x, _ = _shell_points(x_nd, e3_e, phi_qn, dphi_dxi_qnp, perm)
    dA = (_drill_weights(phi_qn) if line else phi_qn).T * (dJ * W_q)[None, :]

    def dr(op):
        return dA @ jax.vmap(partial(_shell_op_rows, op))(phi_qn, D1, D2, xi1, xi2, yv)[1]
    Rn1 = x[:, 1] * xi1[:, 2] - x[:, 2] * xi1[:, 1]
    Rn2 = x[:, 1] * xi2[:, 2] - x[:, 2] * xi2[:, 1]
    z = jnp.zeros_like(dJ)
    return dr("h"), dr("1"), dA @ jnp.stack([z, -0.5 * (xi1[:, 0] * Rn2 - xi2[:, 0] * Rn1), z, z], axis=1)


@partial(jax.jit, static_argnames=("n_model", "perm", "line"))
def _shell_constraint_elem(x_end, dphi_dxi_qnp, phi_qn, W_q, e3, n_model, perm, line):
    """Out: Ch (E, k, 6N) drilling rows (k = N surface element, nl - 1 line element), wn (E, N) node weights
    int N_a dA (Gauss rule), n_model 1 also: Cl (E, k, 6N) its w' part, Ce (E, k, 4) its macro part."""
    def one(x_nd, e3_e):
        dJ = _shell_points(x_nd, e3_e, phi_qn, dphi_dxi_qnp, perm)[2]
        wn = (dJ * W_q) @ phi_qn
        if n_model != 1 and line:
            return _drill_strip(x_nd, e3_e, phi_qn, dphi_dxi_qnp, W_q, perm), wn
        if n_model != 1:
            return _drill_surface(x_nd, e3_e, phi_qn, dphi_dxi_qnp, W_q, perm), wn
        Ch, Cl, Ce = _drill_beam(x_nd, e3_e, phi_qn, dphi_dxi_qnp, W_q, perm, line)
        return Ch, wn, Cl, Ce
    return jax.vmap(one)(x_end, e3)


def shell_constraint_rows(x_end, dphi_dxi_qnp, phi_qn, W_q, e3, periodic_cells, n_unique, n_model, perm=(0, 1, 2),
                          h=1.0, points=None, line=False, links=None):
    """In:  x_end (E, N, 3), basis tables at the Gauss points, e3 (E, 3), periodic_cells (E, N), or lists of them per
         element batch, n_unique, n_model 1 | 3, perm, h strip depth (line elements), points (n/6, 3) reduced nodes
         (n_model 1, any node of each reduced node), line True for line element strips (nl - 1 drilling rows per element), False for surface
         elements (one drilling row per node), links (n, 6 j) csc rigid link rows of the wall junctions
         (rigid_link_rows) or None, placed after the drilling rows and counted in n_drill, their w' and macro parts zero
    Out: {C (n, k + a) csc: the drilling rows (one column per reduced node, or per element row in batch order), then
          the rigid rows of rigid_rows, <w1> <w2> <w3> (and <om1> for n_model 1), n_drill k,
          n_model 1 also: Cl (n, k) csc drilling part paired with w', Ce (k, 4) paired with the macro strain,
          Psi (n, 4) rigid modes [translations, twist]}."""
    lst = isinstance(x_end, (list, tuple))
    parts = list(zip(*(a if lst else [a] for a in (x_end, dphi_dxi_qnp, phi_qn, W_q, e3, periodic_cells))))
    perm = tuple(int(a) for a in perm)
    w_node = np.zeros(n_unique // 6)
    ce_node = np.zeros((n_unique // 6, 4))                # surface elements: macro part of each node row
    rows, cols, ch, cl, ce = [], [], [], [], []
    off = 0
    for x_b, dph_b, ph_b, W_b, e3_b, pc_b in parts:
        out = [np.asarray(o) for o in _shell_constraint_elem(jnp.asarray(x_b), dph_b, ph_b, W_b, jnp.asarray(e3_b),
                                                             int(n_model), perm, bool(line))]
        pc_b = np.asarray(pc_b, np.int64)
        E_b, kk, nd = out[0].shape                         # kk drilling rows per element
        dofs = (6 * pc_b[:, :, None] + np.arange(6)).reshape(E_b, 1, nd)
        rows.append(np.broadcast_to(dofs, (E_b, kk, nd)).ravel())
        cid = (off + np.arange(E_b * kk)).reshape(E_b, kk, 1) if line else pc_b[:, :, None]
        cols.append(np.broadcast_to(cid, (E_b, kk, nd)).ravel())
        ch.append(out[0].ravel() / h)
        np.add.at(w_node, pc_b.ravel(), out[1].ravel() / h)
        if n_model == 1:
            cl.append(out[2].ravel() / h)
            if line:
                ce.append(out[3].reshape(-1, 4) / h)
            else:
                np.add.at(ce_node, pc_b.ravel(), out[3].reshape(-1, 4))
        off += E_b * kk
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    n_drill = off if line else n_unique // 6
    twist = None
    if n_model == 1:
        twist = np.zeros(n_unique)
        twist[3::6] = w_node
    Cd = sp.csc_matrix((np.concatenate(ch), (rows, cols)), shape=(n_unique, n_drill))
    Cd.sum_duplicates()
    n_link = 0 if links is None else links.shape[1]
    C = sp.hstack([Cd] + ([sp.csc_matrix(links)] if n_link else []) + [sp.csc_matrix(rigid_rows(w_node, 6, twist))],
                  format="csc")
    res = {"C": C, "n_drill": n_drill + n_link}
    if n_model == 1:
        xy = np.asarray(points, float)[:, list(perm[1:])]
        Psi = np.zeros((n_unique, 4))
        for k in range(3):
            Psi[k::6, k] = 1.0
        Psi[1::6, 3], Psi[2::6, 3], Psi[3::6, 3] = -xy[:, 1], xy[:, 0], 1.0
        res.update(Cl=sp.csc_matrix((np.concatenate(cl), (rows, cols)), shape=(n_unique, n_drill + n_link)),
                   Ce=np.vstack([np.concatenate(ce) if line else ce_node, np.zeros((n_link, 4))]), Psi=Psi)
    return res


def rigid_link_rows(links, r, n_unique, perm=(0, 1, 2)):
    """Rigid links of wall end nodes to a shared node: w_end = w_shared + om_shared x r, om_end = om_shared.
    In:  links (j, 2) [wall end node, shared node] (reduced numbering), r (j, 3) wall end minus shared node in mesh
         coordinates, n_unique, perm.  Out: (n_unique, 6 j) csc, 6 columns per link."""
    links, r = np.asarray(links, np.int64).reshape(-1, 2), np.asarray(r, float).reshape(-1, 3)[:, list(perm)]
    eps = np.zeros((3, 3, 3))
    eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
    eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0
    rows, cols, vals = [], [], []
    for k, ((a, b), rk) in enumerate(zip(links, r)):
        for j in range(6):
            rows += [6 * a + j, 6 * b + j]
            cols += [6 * k + j] * 2
            vals += [1.0, -1.0]
        for j in range(3):                       # - (om x r)_j = - eps_jml om_m r_l
            for m in range(3):
                c = float(eps[j, m] @ rk)
                if c != 0.0:
                    rows.append(6 * b + 3 + m)
                    cols.append(6 * k + j)
                    vals.append(-c)
    return sp.csc_matrix((vals, (rows, cols)), shape=(n_unique, 6 * len(links)))


def lagrange_parts(C):
    """In:  C (n, k) Lagrange columns of full column rank
    Out: mult(R) -> (k, m) the multipliers lam of K X + C lam = B from R = B - K X, (C^T C)^-1 C^T R,
         lift(g) -> (n, m) a field X with C^T X = g, C (C^T C)^-1 g"""
    from scipy.sparse.linalg import splu
    C = sp.csc_matrix(C)
    s = 1.0 / np.sqrt(np.asarray(C.multiply(C).sum(axis=0)).ravel())
    Cs = C @ sp.diags(s)
    lu = splu(sp.csc_matrix(Cs.T @ Cs))

    def mult(R):
        return s[:, None] * lu.solve(np.asarray(Cs.T @ np.asarray(R)))

    def lift(g):
        return np.asarray(Cs @ lu.solve(s[:, None] * np.asarray(g, float)))
    return mult, lift
