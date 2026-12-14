"""sg_constraints.py -- periodicity of the SG faces, periodic renumbering, Dirichlet values and Lagrange rows.

points:         SG node coordinates (V, d)
cells:          element connectivity, or a list of them for mixed element batches (E, N)
n_model:        macro model, 1 beam, 2 plate, 3 solid (int)
n_sg:           SG dimension (int)
ndof:           dofs per node, 3 solid, 6 shell (int)
axes:           macro directions to check, columns of points (k,)
mesh_axes:      yaml mesh axis (0 = x1) of each column of points, None = the same order (d,)
aperiodic:      header override, 1 forces the aperiodic route along the first macro direction (int)
ech:            name of the .ech file the screen lines point to (str)
verbose:        print one screen line per checked direction (bool)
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
C:              Lagrange columns of full column rank (n, k)
face_fields:    fluctuation columns of each boundary SG, node-major (M*ndof, m)
face_nodes:     parent node of each boundary SG node (M,)
node_map:       parent node -> reduced node of the solve, None = identity (V,)
dep_dofs:       constrained dofs of the parent (n_dep,)
values:         prescribed values of the constrained dofs, one column per macro strain (n_dep, m)

shell:
e3:             wall normal of each element (E, 3)
perm:           axes (beam axis, cross-section axis 1, cross-section axis 2) (3,)
h:              strip depth of line elements, 1 for surface elements (float)
line:           True for line element strips, False for surface elements (bool)
links:          wall end node and shared node of each rigid link (j, 2), or their rows from rigid_link_rows (n, 6 j)
r:              wall end node minus shared node of each rigid link (j, 3)
"""
from functools import partial

import warnings

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

import jax
import jax.numpy as jnp

from opensg.sg_assembly import _shell_op_rows, _shell_points
from opensg.sg_elements import element
from opensg.sg_errors import MeshError

jax.config.update("jax_enable_x64", True)

PERIODIC_RTOL = 1e-6     # tied as they are: gap <= PERIODIC_RTOL x SG extent along the direction
ADJUST_H = 0.1           # face node within ADJUST_H x h of its face plane, partner within ADJUST_H x h: moved and tied
ADJUST_SHARE = 0.02      # at most this share of the nodes of one face may be moved
COLLAPSE = 0.1           # a move may not shrink an element corner Jacobian below COLLAPSE x its value before
PLANE_REACH_H = 2.0      # face plane searched within PLANE_REACH_H x h of the extreme node
MATCH_K = 8              # partner candidates of each leftover node in the one-to-one matching
TIED_VALUES_RTOL = 1e-9  # two tied boundary nodes: values agree to this share of the largest value
EMPTY_ROW_RTOL = 1e-12   # a constraint row is empty when its 2-norm is below this share of the largest row


def macro_axes(n_model, n_sg):
    """Columns of points whose two faces are tied (a 3-D beam SG has its beam axis in column 0).

    Parameters
    ----------
    n_model : int
        Macro model, 1 beam, 2 plate, 3 solid.
    n_sg : int
        SG dimension, 1, 2 or 3.

    Returns
    -------
    axes : tuple of int
        Columns of points checked for periodicity.
    """
    if n_sg == 3:
        return {1: (0,), 2: (0, 1), 3: (0, 1, 2)}[n_model]
    if n_sg == 2:
        return {1: (), 2: (0,), 3: (0, 1)}[n_model]
    return (0,) if n_model == 3 else ()


def _batches(cells):
    """Element connectivity as a list of int64 batches.

    Parameters
    ----------
    cells : ndarray, shape (E, N), or list of them
        Element connectivity.

    Returns
    -------
    batches : list of ndarray, shape (E_k, N_k)
        One int64 connectivity array per batch.
    """
    is_list = isinstance(cells, (list, tuple)) and len(cells) and np.ndim(cells[0]) == 2
    return [np.asarray(c, np.int64) for c in (cells if is_list else [cells])]


def node_edge_length(points, cells, near):
    """Local node spacing h: the shortest element edge at each node that needs it.

    Parameters
    ----------
    points : ndarray, shape (V, d)
        SG node coordinates.
    cells : ndarray, shape (E, N), or list of them
        Element connectivity.
    near : ndarray of bool, shape (V,)
        Nodes that need h.

    Returns
    -------
    h_v : ndarray, shape (V,)
        Shortest node-to-node distance in the elements touching a near node, inf elsewhere.
    """
    pts_vd = np.asarray(points, float)
    h_v = np.full(len(pts_vd), np.inf)
    for cells_en in _batches(cells):
        cells_en = cells_en[near[cells_en].any(1)]
        if not len(cells_en) or cells_en.shape[1] < 2:
            continue
        nn = cells_en.shape[1]
        i_a, j_a = np.triu_indices(nn, 1)
        d_e = np.linalg.norm(pts_vd[cells_en[:, i_a]] - pts_vd[cells_en[:, j_a]], axis=2).min(1)
        np.minimum.at(h_v, cells_en.ravel(), np.repeat(d_e, nn))
    return h_v


def _box_gap(pts_vd, lo_f, hi_f, inplane):
    """Largest difference of the in-face bounding boxes of two faces.

    Parameters
    ----------
    pts_vd : ndarray, shape (V, d)
        Node coordinates.
    lo_f, hi_f : ndarray of int, shape (F,)
        Nodes of the low and the high face.
    inplane : list of int
        Columns of points in the face plane.

    Returns
    -------
    gap : float
        Largest difference of the two bounding boxes, 0 without in-face columns.
    """
    if not inplane:
        return 0.0
    a_fd, b_fd = pts_vd[lo_f][:, inplane], pts_vd[hi_f][:, inplane]
    return float(max(np.abs(a_fd.min(0) - b_fd.min(0)).max(), np.abs(a_fd.max(0) - b_fd.max(0)).max()))


def _face_plane(x_v, side, reach, tol):
    """Face plane coordinate that a few off-plane nodes do not move.

    Parameters
    ----------
    x_v : ndarray, shape (V,)
        Node coordinates along the direction.
    side : float
        -1 low face, +1 high face.
    reach : float
        Search depth from the extreme node.
    tol : float
        Nodes within tol share one coordinate.

    Returns
    -------
    plane : float
        Outermost coordinate shared by at least half as many nodes as the largest such group within reach.
    """
    s_v = side * x_v
    s_k = np.sort(s_v[s_v >= s_v.max() - reach])[::-1]
    group_k = np.concatenate([[0], np.cumsum(-np.diff(s_k) > tol)])
    count_g = np.bincount(group_k)
    return side * float(np.median(s_k[group_k == np.flatnonzero(2 * count_g >= count_g.max())[0]]))


def _rows(pts_vd, node_k, partner_k, gap_k, h_v, new_kd=None):
    """Report rows of moved or unmatched face nodes.

    Parameters
    ----------
    pts_vd : ndarray, shape (V, d)
        Node coordinates.
    node_k, partner_k : ndarray of int, shape (k,)
        Reported nodes and their partners (-1 = none).
    gap_k : ndarray, shape (k,)
        Distance of each node to its partner image.
    h_v : ndarray, shape (V,)
        Local node spacing.
    new_kd : ndarray, shape (k, d), optional
        Coordinates a node is moved to.

    Returns
    -------
    rows : list of dict
        Keys node, xyz, partner, gap, move_h, and new when new_kd is given.
    """
    rows = []
    for k, (n, p, g) in enumerate(zip(node_k, partner_k, gap_k)):
        row = dict(node=int(n), xyz=[float(v) for v in pts_vd[n]], partner=int(p), gap=float(g),
                   move_h=float(g / h_v[n]) if h_v[n] > 0 else float("inf"))
        if new_kd is not None:
            row["new"] = [float(v) for v in new_kd[k]]
        rows.append(row)
    return rows


def _off_plane_rows(pts_vd, big_f, small_f, shift_d, cand_k, h_v, tol):
    """Report rows of the face nodes without a partner when the two faces have different node counts.

    Parameters
    ----------
    pts_vd : ndarray, shape (V, d)
        Node coordinates.
    big_f, small_f : ndarray of int
        Nodes of the face with more and with fewer nodes.
    shift_d : ndarray, shape (d,)
        Shift that maps the big face onto the small face.
    cand_k : ndarray of int, shape (k,)
        Nodes near the small face plane but off it.
    h_v : ndarray, shape (V,)
        Local node spacing.
    tol : float
        Gap below which two nodes are partners.

    Returns
    -------
    rows : list of dict
        One _rows entry per big-face node without a partner: the nearest off-plane node within its spacing
        (partner = the big-face node), else the big-face node itself (partner -1).
    """
    gap_f, j_f = cKDTree(pts_vd[small_f]).query(pts_vd[big_f] + shift_d)
    miss_f = gap_f > np.maximum(tol, ADJUST_H * np.minimum(h_v[big_f], h_v[small_f[j_f]]))
    lack_k, gap_k = big_f[miss_f], gap_f[miss_f]
    if not len(lack_k):
        return []
    rows = []
    ok_k = np.zeros(len(lack_k), bool)
    if len(cand_k):
        d_k, i_k = cKDTree(pts_vd[cand_k]).query(pts_vd[lack_k] + shift_d)
        ok_k = d_k <= h_v[cand_k[i_k]]
        rows = _rows(pts_vd, cand_k[i_k[ok_k]], lack_k[ok_k], d_k[ok_k], h_v)
    return rows + _rows(pts_vd, lack_k[~ok_k], np.full(int((~ok_k).sum()), -1), gap_k[~ok_k], h_v)


def _corner_ratio(before_vd, after_vd, cells_en, p):
    """Smallest corner Jacobian ratio of each element after a node move.

    Parameters
    ----------
    before_vd, after_vd : ndarray, shape (V, d)
        Node coordinates before and after the move.
    cells_en : ndarray of int, shape (E, N)
        Elements in gmsh order.
    p : int
        Element dimension.

    Returns
    -------
    ratio_e : ndarray, shape (E,)
        Smallest <corner Jacobian after, before> / |before|^2 over the corners, below 0 when inverted.
    """
    nbr_cc = np.asarray(element(p, cells_en.shape[1])["corner_nbr"])
    corner_c = np.arange(len(nbr_cc))
    jac = []
    for X_end in (before_vd[cells_en], after_vd[cells_en]):
        T_ecpd = X_end[:, nbr_cc] - X_end[:, corner_c][:, :, None]
        if p == X_end.shape[-1]:
            jac.append(np.linalg.det(T_ecpd)[..., None])
        elif p == 1:
            jac.append(T_ecpd[:, :, 0])
        else:
            jac.append(np.cross(T_ecpd[:, :, 0], T_ecpd[:, :, 1]))
    return ((jac[0] * jac[1]).sum(-1) / (jac[0] * jac[0]).sum(-1)).min(1)


def _guard(pts_vd, new_vd, cells, moved_v, ndof):
    """Moved nodes of the elements a move inverts or collapses.

    Parameters
    ----------
    pts_vd, new_vd : ndarray, shape (V, d)
        Node coordinates before and after the moves.
    cells : ndarray, shape (E, N), or list of them
        Element connectivity.
    moved_v : ndarray of bool, shape (V,)
        Moved nodes.
    ndof : int
        3 solid, 6 shell.

    Returns
    -------
    bad_v : ndarray of bool, shape (V,)
        Moved nodes of an element whose corner Jacobian ratio falls below COLLAPSE.
    """
    bad_v = np.zeros(len(pts_vd), bool)
    for cells_en in _batches(cells):
        cells_en = cells_en[moved_v[cells_en].any(1)]
        if not len(cells_en):
            continue
        p = (1 if cells_en.shape[1] == 2 else 2) if ndof == 6 else pts_vd.shape[1]
        hit_e = _corner_ratio(pts_vd, new_vd, cells_en, p) < COLLAPSE
        bad_v[cells_en[hit_e]] = True
    return bad_v & moved_v


def _match(pts_vd, left_hi_k, left_lo_k, shift_d):
    """One-to-one pairing of the leftover face nodes at the smallest total distance.

    Parameters
    ----------
    pts_vd : ndarray, shape (V, d)
        Node coordinates.
    left_hi_k, left_lo_k : ndarray of int, shape (k,)
        Leftover nodes of the high and the low face.
    shift_d : ndarray, shape (d,)
        Shift that maps the high face onto the low face.

    Returns
    -------
    match : tuple or None
        (partner_k, gap_k): the low node of each high node and their distance, None when no pairing exists.
    """
    n_cand = min(MATCH_K, len(left_lo_k))
    d_kc, j_kc = cKDTree(pts_vd[left_lo_k]).query(pts_vd[left_hi_k] - shift_d, k=n_cand)
    d_kc, j_kc = d_kc.reshape(len(left_hi_k), n_cand), j_kc.reshape(len(left_hi_k), n_cand)
    row_z = np.repeat(np.arange(len(left_hi_k)), n_cand)
    # every weight is shifted by the same positive amount: a stored zero would read as no edge
    G_kk = sp.csr_matrix((d_kc.ravel() + 1.0 + d_kc.max(), (row_z, j_kc.ravel())),
                         shape=(len(left_hi_k), len(left_lo_k)))
    try:
        row_k, col_k = min_weight_full_bipartite_matching(G_kk)
    except ValueError:
        return None
    col_k = col_k[np.argsort(row_k)]
    return left_lo_k[col_k], np.linalg.norm(pts_vd[left_hi_k] - shift_d - pts_vd[left_lo_k[col_k]], axis=1)


def _movers(pts_vd, pair_hi_a, pair_lo_a, p0, p1, axis, shift_d):
    """Node of each pair that moves (the one farther from its face plane, the high node when equal).

    Parameters
    ----------
    pts_vd : ndarray, shape (V, d)
        Node coordinates.
    pair_hi_a, pair_lo_a : ndarray of int, shape (a,)
        Paired nodes of the high and the low face.
    p0, p1 : float
        Low and high face planes.
    axis : int
        Column of the direction.
    shift_d : ndarray, shape (d,)
        Shift that maps the high face onto the low face.

    Returns
    -------
    mover_a : ndarray of int, shape (a,)
        Node that moves.
    partner_a : ndarray of int, shape (a,)
        Node that stays.
    new_ad : ndarray, shape (a, d)
        Image of the partner, where the mover goes.
    """
    lo_moves_a = np.abs(pts_vd[pair_lo_a, axis] - p0) > np.abs(pts_vd[pair_hi_a, axis] - p1)
    mover_a = np.where(lo_moves_a, pair_lo_a, pair_hi_a)
    partner_a = np.where(lo_moves_a, pair_hi_a, pair_lo_a)
    return mover_a, partner_a, pts_vd[partner_a] + np.where(lo_moves_a, -1.0, 1.0)[:, None] * shift_d


def _off_plane(pts_vd, cells, x_v, x0, x1, tol, L):
    """True when a node off the face planes by more than tol lies within ADJUST_H x h of one of them.

    Parameters
    ----------
    pts_vd : ndarray, shape (V, d)
        Node coordinates.
    cells : ndarray, shape (E, N), or list of them
        Element connectivity.
    x_v : ndarray, shape (V,)
        Node coordinates along the direction.
    x0, x1 : float
        Low and high face planes.
    tol : float
        Gap below which a node lies on a plane.
    L : float
        Extent along the direction.

    Returns
    -------
    off : bool
        A node lies near a face plane but off it.
    """
    d_v = np.minimum(np.abs(x_v - x0), np.abs(x_v - x1))
    near_v = (d_v > tol) & (d_v <= ADJUST_H * L)
    if not near_v.any():
        return False
    return bool((d_v[near_v] <= ADJUST_H * node_edge_length(pts_vd, cells, near_v)[near_v]).any())


def check_direction(points, cells, axis, ndof, name):
    """Periodicity of one direction: tied as they are, tied after small node moves, or aperiodic.

    Parameters
    ----------
    points : ndarray, shape (V, d)
        SG node coordinates.
    cells : ndarray, shape (E, N), or list of them
        Element connectivity.
    axis : int
        Column of points along the direction.
    ndof : int
        3 solid, 6 shell.
    name : str
        Name of the direction in the messages.

    Returns
    -------
    rep : dict
        axis, name, decision ("periodic" or "aperiodic"), reason, nearly, forced, tol, extent (float), n_lo, n_hi
        (int), lo, hi (face nodes), max_gap, max_move_h (float), adjusted and unmatched (lists of _rows dicts),
        pairs (tuple (hi, lo) of node arrays, or None).
    """
    pts_vd = np.asarray(points, float)
    x_v = pts_vd[:, axis]
    x0, x1 = float(x_v.min()), float(x_v.max())
    L = x1 - x0
    tol = PERIODIC_RTOL * L
    inplane = [k for k in range(pts_vd.shape[1]) if k != axis]
    shift_d = np.zeros(pts_vd.shape[1])
    shift_d[axis] = L
    rep = dict(axis=int(axis), name=name, tol=tol, extent=L, max_gap=0.0, max_move_h=0.0, adjusted=[], unmatched=[],
               pairs=None, decision="aperiodic", reason="", nearly=False, forced=False)
    # exact faces: the usual periodic mesh is done here without element edge lengths
    lo_f = np.flatnonzero(np.abs(x_v - x0) <= tol)
    hi_f = np.flatnonzero(np.abs(x_v - x1) <= tol)
    rep.update(n_lo=int(len(lo_f)), n_hi=int(len(hi_f)), lo=lo_f, hi=hi_f)
    if len(lo_f) == len(hi_f) and len(lo_f) and _box_gap(pts_vd, lo_f, hi_f, inplane) <= tol:
        gap_f, j_f = cKDTree(pts_vd[lo_f]).query(pts_vd[hi_f] - shift_d)
        if gap_f.max() <= tol and np.bincount(j_f, minlength=len(lo_f)).max() == 1 and \
                not _off_plane(pts_vd, cells, x_v, x0, x1, tol, L):
            rep.update(decision="periodic", pairs=(hi_f, lo_f[j_f]), max_gap=float(gap_f.max()))
            return rep
    # face planes robust to a few off-plane nodes, face nodes within ADJUST_H x h of them
    ext_2 = [int(np.argmin(x_v)), int(np.argmax(x_v))]
    ends_v = np.zeros(len(x_v), bool)
    ends_v[ext_2] = True
    h_v = node_edge_length(pts_vd, cells, near=ends_v)
    reach_2 = [PLANE_REACH_H * h_v[k] if np.isfinite(h_v[k]) else tol for k in ext_2]
    p0, p1 = _face_plane(x_v, -1.0, reach_2[0], tol), _face_plane(x_v, 1.0, reach_2[1], tol)
    L = p1 - p0
    tol = PERIODIC_RTOL * L
    shift_d[axis] = L
    band_v = (np.abs(x_v - p0) <= ADJUST_H * L) | (np.abs(x_v - p1) <= ADJUST_H * L)
    h_v = node_edge_length(pts_vd, cells, near=band_v)
    h_v = np.where(np.isfinite(h_v), h_v, 0.0)
    allow_v = np.maximum(tol, ADJUST_H * np.where(band_v, h_v, 0.0))
    lo_f = np.flatnonzero(np.abs(x_v - p0) <= allow_v)
    hi_f = np.flatnonzero(np.abs(x_v - p1) <= allow_v)
    n_face = max(len(lo_f), len(hi_f))
    rep.update(tol=tol, extent=L, n_lo=int(len(lo_f)), n_hi=int(len(hi_f)), lo=lo_f, hi=hi_f)
    if len(lo_f) != len(hi_f) or not len(lo_f):
        rep["reason"] = "face node counts %d and %d differ" % (len(lo_f), len(hi_f))
        if len(lo_f) and len(hi_f) and abs(len(lo_f) - len(hi_f)) <= ADJUST_SHARE * n_face:
            big_f, small_f, sgn, p, r = (lo_f, hi_f, 1.0, p1, reach_2[1]) if len(lo_f) > len(hi_f) else \
                (hi_f, lo_f, -1.0, p0, reach_2[0])
            off_v = np.abs(x_v - p) <= r
            off_v[small_f] = False
            h_off_v = node_edge_length(pts_vd, cells, near=off_v)
            h_v = np.where(off_v & np.isfinite(h_off_v), h_off_v, h_v)
            rep["unmatched"] = _off_plane_rows(pts_vd, big_f, small_f, sgn * shift_d, np.flatnonzero(off_v), h_v, tol)
            rep["max_gap"] = float(max([u["gap"] for u in rep["unmatched"]], default=0.0))
            rep["nearly"] = True
        return rep
    # one-to-one pairs within ADJUST_H x h, the rest are leftovers
    gap_f, j_f = cKDTree(pts_vd[lo_f]).query(pts_vd[hi_f] - shift_d)
    claims_f = np.bincount(j_f, minlength=len(lo_f))
    h_pair_f = np.minimum(h_v[hi_f], h_v[lo_f[j_f]])
    ok_f = (gap_f <= np.maximum(tol, ADJUST_H * h_pair_f)) & (claims_f[j_f] == 1)
    taken_f = np.zeros(len(lo_f), bool)
    taken_f[j_f[ok_f]] = True
    pair_hi_a, pair_lo_a, pair_gap_a = hi_f[ok_f], lo_f[j_f[ok_f]], gap_f[ok_f]
    left_hi_k, left_lo_k = hi_f[~ok_f], lo_f[~taken_f]
    n_off = int((pair_gap_a > tol).sum()) + len(left_hi_k)
    rep["max_gap"] = float(gap_f.max())
    limit = ADJUST_SHARE * n_face
    # more than ADJUST_SHARE of the face off: aperiodic, no nearly-periodic warning and no node rows
    if n_off > limit:
        rep["reason"] = "%d of %d face nodes are off their partner by more than the tolerance (at most %d may move)" \
                        ", in-face bounding boxes differ by %.3g" % (n_off, n_face, int(limit),
                                                                       _box_gap(pts_vd, lo_f, hi_f, inplane))
        return rep
    if len(left_hi_k):
        match = _match(pts_vd, left_hi_k, left_lo_k, shift_d)
        if match is None:
            rep.update(reason="no one-to-one pairing of the %d leftover face nodes" % len(left_hi_k), nearly=True,
                       unmatched=_rows(pts_vd, left_hi_k, np.full(len(left_hi_k), -1), gap_f[~ok_f], h_v))
            return rep
        pair_hi_a, pair_lo_a = np.concatenate([pair_hi_a, left_hi_k]), np.concatenate([pair_lo_a, match[0]])
        pair_gap_a = np.concatenate([pair_gap_a, match[1]])
    far_a = pair_gap_a > tol
    gap_k = pair_gap_a[far_a]
    mover_k, partner_k, new_kd = _movers(pts_vd, pair_hi_a[far_a], pair_lo_a[far_a], p0, p1, axis, shift_d)
    rep["max_gap"] = float(pair_gap_a.max())
    new_vd = pts_vd.copy()
    new_vd[mover_k] = new_kd
    moved_v = np.zeros(len(pts_vd), bool)
    moved_v[mover_k] = True
    bad_v = moved_v & ~(np.linalg.norm(new_vd - pts_vd, axis=1) <= h_v)
    bad_v |= _guard(pts_vd, new_vd, cells, moved_v, ndof)
    if bad_v.any():
        bad_k = bad_v[mover_k]
        rep.update(reason="%d moves are larger than the local spacing or invert or collapse an element"
                          % int(bad_k.sum()), nearly=True,
                   unmatched=_rows(pts_vd, mover_k[bad_k], partner_k[bad_k], gap_k[bad_k], h_v))
        return rep
    rep["adjusted"] = _rows(pts_vd, mover_k, partner_k, gap_k, h_v, new_kd=new_kd)
    rep.update(decision="periodic", pairs=(pair_hi_a, pair_lo_a),
               max_move_h=max([row["move_h"] for row in rep["adjusted"]], default=0.0))
    return rep


def direction_line(rep, ech=""):
    """Screen line of the periodicity decision of one direction.

    Parameters
    ----------
    rep : dict
        One direction of the report, from check_direction.
    ech : str, optional
        Name of the .ech file the line points to.

    Returns
    -------
    line : str
        The screen line.
    """
    see = ", see %s" % (ech or "the .ech report")
    if rep["decision"] == "periodic":
        if not rep["adjusted"]:
            return " periodic along %s: %s face nodes tied" % (rep["name"], format(rep["n_hi"], ","))
        big_row = max(rep["adjusted"], key=lambda row: row["gap"])
        return " periodic along %s: %d of %s face nodes adjusted (largest move %.2g = %.2g of the local spacing)%s" \
               % (rep["name"], len(rep["adjusted"]), format(rep["n_hi"], ","), big_row["gap"], big_row["move_h"], see)
    line = " aperiodic along %s: %s" % (rep["name"], rep["reason"])
    if rep["nearly"]:
        line += ". WARNING: the faces look nearly periodic, fix the mesh to run the periodic route%s" % see
    return line


def detect_periodicity(points, cells, axes, ndof=3, aperiodic=0, mesh_axes=None, ech="", verbose=True):
    """Periodicity of each macro direction, each checked on the points the previous ones moved.

    The adjusted nodes are moved in points itself.

    Parameters
    ----------
    points : ndarray of float, shape (V, d)
        SG node coordinates, changed in place.
    cells : ndarray, shape (E, N), or list of them
        Element connectivity.
    axes : sequence of int
        Columns of points to check.
    ndof : int, optional
        3 solid, 6 shell.
    aperiodic : int, optional
        1 forces the aperiodic route along the first direction.
    mesh_axes : sequence of int, optional
        yaml mesh axis of each column of points, None = the same order.
    ech : str, optional
        Name of the .ech file the screen lines point to.
    verbose : bool, optional
        Print one screen line per direction.

    Returns
    -------
    report : dict
        {axis: check_direction dict with the extra key mesh_axes (list of int)}.
    """
    pts_vd = points
    names = ["x%d" % (k + 1) for k in (range(pts_vd.shape[1]) if mesh_axes is None else mesh_axes)]
    report = {}
    for k, a in enumerate(axes):
        rep = check_direction(pts_vd, cells, a, ndof, names[a])
        if aperiodic and k == 0 and rep["decision"] == "periodic":
            rep.update(decision="aperiodic", forced=True, pairs=None, adjusted=[], reason="aperiodic: 1 in the header")
        rep["mesh_axes"] = list(range(pts_vd.shape[1])) if mesh_axes is None else list(mesh_axes)
        report[a] = rep
        for row in rep["adjusted"]:
            pts_vd[row["node"]] = row["new"]
        if verbose and (rep["adjusted"] or rep.get("nearly")):
            warnings.warn(direction_line(rep, ech).strip(), stacklevel=2)
    return report


def tie_nodes(n_nodes, report):
    """Master node of each node over the periodic directions, chains resolved.

    Parameters
    ----------
    n_nodes : int
        Number of SG nodes V.
    report : dict
        From detect_periodicity.

    Returns
    -------
    master_v : ndarray of int, shape (V,)
        Master of each node (itself when not tied).
    """
    master_v = np.arange(n_nodes)
    for rep in report.values():
        if rep["pairs"] is not None:
            master_v[rep["pairs"][0]] = rep["pairs"][1]
    for _ in report:            # a chain has at most one link per direction
        master_v = master_v[master_v]
    return master_v


def _numbering(n_nodes, report):
    """Reduced numbering: masters in node order, slaves through their master.

    Parameters
    ----------
    n_nodes : int
        Number of SG nodes V.
    report : dict
        From detect_periodicity.

    Returns
    -------
    master_v : ndarray of int, shape (V,)
        Master of each node.
    red_v : ndarray of int32, shape (V,)
        Reduced node of each node.
    n_master : int
        Number of reduced nodes.
    """
    master_v = tie_nodes(n_nodes, report)
    is_master_v = master_v == np.arange(n_nodes)
    return master_v, (np.cumsum(is_master_v, dtype=np.int32) - 1)[master_v], int(is_master_v.sum())


def periodic_remap(points, cells, n_model, report=None, ndof=3):
    """Element connectivity and dof map on the periodic (reduced) nodes.

    Parameters
    ----------
    points : ndarray, shape (V, d)
        SG node coordinates.
    cells : ndarray, shape (E, N), or list of batches
        Element connectivity.
    n_model : int
        Macro model, 1 beam, 2 plate, 3 solid.
    report : dict, optional
        From detect_periodicity, None = detect on the macro axes.
    ndof : int, optional
        3 solid, 6 shell.

    Returns
    -------
    periodic_cells : ndarray of int32, shape (E, N), or list of them for batches
        Connectivity in the reduced numbering.
    dof_map : ndarray of int64, shape (V*ndof,)
        Full dof -> master full dof.
    n_unique : int
        Dofs of the solve.
    report : dict
        The periodicity report.
    points : ndarray, shape (V, d)
        Node coordinates, the adjusted nodes moved when report is None.
    """
    pts_vd = np.array(points, float) if report is None else np.asarray(points, float)
    if report is None:
        report = detect_periodicity(pts_vd, cells, macro_axes(n_model, pts_vd.shape[1]), ndof, verbose=False)
    master_v, red_v, n_master = _numbering(len(pts_vd), report)
    red_cells = [red_v[c] for c in _batches(cells)]
    is_list = isinstance(cells, (list, tuple)) and len(cells) and np.ndim(cells[0]) == 2
    dof_map = (master_v[:, None] * ndof + np.arange(ndof)).ravel()
    return (red_cells if is_list else red_cells[0]), dof_map, ndof * n_master, report, pts_vd


def expand_columns(X_uh, n_nodes, report, ndof=3):
    """Columns on the reduced dofs copied to every node.

    Parameters
    ----------
    X_uh : ndarray, shape (n, m)
        Columns on the reduced dofs.
    n_nodes : int
        Number of SG nodes V.
    report : dict
        From detect_periodicity.
    ndof : int, optional
        3 solid, 6 shell.

    Returns
    -------
    X_full : ndarray, shape (V*ndof, m)
        Columns on every node.
    """
    red_v = _numbering(n_nodes, report)[1].astype(np.int64)
    return np.asarray(X_uh)[(red_v[:, None] * ndof + np.arange(ndof)).ravel()]


def reduced_node_map(dof_map, ndof=3):
    """Reduced node of each full node.

    Parameters
    ----------
    dof_map : ndarray of int, shape (V*ndof,)
        Full dof -> master full dof.
    ndof : int, optional
        3 solid, 6 shell.

    Returns
    -------
    red_v : ndarray of int, shape (V,)
        Reduced node of each node.
    """
    master_v = np.asarray(dof_map)[::ndof] // ndof
    return (np.cumsum(master_v == np.arange(len(master_v))) - 1)[master_v]


def boundary_values(face_fields, face_nodes, ndof, node_map=None):
    """Dirichlet values of every dof of the boundary nodes from the boundary SG fields.

    Parameters
    ----------
    face_fields : list of ndarray, shape (M_k*ndof, m)
        Fluctuation columns of each boundary SG, node-major.
    face_nodes : list of ndarray of int, shape (M_k,)
        Parent node of each boundary SG node.
    ndof : int
        3 solid, 6 shell.
    node_map : ndarray of int, shape (V,), optional
        Parent node -> reduced node, None = identity.

    Returns
    -------
    dep_dofs : ndarray of int64, shape (n_dep,)
        Constrained dofs, sorted.
    values : ndarray, shape (n_dep, m)
        Their prescribed values.

    Raises
    ------
    MeshError
        Two boundary nodes tied to one node carry different values.
    """
    dof_parts, val_parts = [], []
    for F_uh, nodes in zip(face_fields, face_nodes):
        nodes_f = np.asarray(nodes, np.int64)
        red_f = nodes_f if node_map is None else np.asarray(node_map)[nodes_f]
        dof_parts.append((red_f[:, None] * ndof + np.arange(ndof)).ravel())
        val_parts.append(np.asarray(F_uh, float).reshape(len(nodes_f) * ndof, -1))
    dofs_u, vals_uh = np.concatenate(dof_parts), np.concatenate(val_parts)
    dep_u, first_u, inv_u = np.unique(dofs_u, return_index=True, return_inverse=True)
    values_uh = vals_uh[first_u]
    jump = np.abs(vals_uh - values_uh[inv_u]).max(initial=0.0)
    if jump > TIED_VALUES_RTOL * np.abs(vals_uh).max(initial=0.0):
        raise MeshError("boundary values disagree by %.3g on a node tied to another boundary node" % jump)
    return dep_u, values_uh


def dirichlet_lift(K_csr, B, dep_dofs, values):
    """Right-hand side of the free rows with the Dirichlet values moved over, the values on the constrained rows.

    Parameters
    ----------
    K_csr : sparse matrix, shape (n, n)
        Assembled fluctuation stiffness.
    B : ndarray, shape (n, m)
        Right-hand side columns.
    dep_dofs : ndarray of int, shape (n_dep,)
        Constrained dofs.
    values : ndarray, shape (n_dep, m)
        Prescribed values.

    Returns
    -------
    B_uh : ndarray, shape (n, m)
        B - K U_b on the free rows and values on the constrained rows, U_b = values on dep_dofs.
    """
    B_uh = np.array(B, float)
    Ub_uh = np.zeros_like(B_uh)
    Ub_uh[dep_dofs] = values
    B_uh -= np.asarray(K_csr @ Ub_uh)
    B_uh[dep_dofs] = values
    return B_uh


def restore_dirichlet(X, dep_dofs, values):
    """Copy of X with the prescribed values on the constrained dofs.

    Parameters
    ----------
    X : ndarray, shape (n, m)
        Solution columns.
    dep_dofs : ndarray of int, shape (n_dep,)
        Constrained dofs.
    values : ndarray, shape (n_dep, m)
        Prescribed values.

    Returns
    -------
    X_uh : ndarray, shape (n, m)
        X with X[dep_dofs] = values.
    """
    X_uh = np.array(X, float)
    X_uh[dep_dofs] = values
    return X_uh


@partial(jax.jit, static_argnames=["n_unique"])
def _rigid_body_ops(x_vd, x_end, dphi_dxi_qnp, phi_qn, W_q, periodic_cells, n_unique):
    """Rigid modes, node weights and twist row of a solid SG on its reduced nodes.

    Parameters
    ----------
    x_vd : jax.Array, shape (V, d)
        Coordinates of the reduced nodes.
    x_end : jax.Array, shape (E, N, d)
        Element node coordinates.
    dphi_dxi_qnp : jax.Array, shape (Q, N, p)
        Parametric basis gradients.
    phi_qn : jax.Array, shape (Q, N)
        Basis values.
    W_q : jax.Array, shape (Q,)
        Quadrature weights.
    periodic_cells : jax.Array of int, shape (E, N)
        Connectivity in the reduced numbering.
    n_unique : int
        Dofs of the solve, 3 V.

    Returns
    -------
    Psi_ur : jax.Array, shape (n, 4)
        Translations and the twist [0, -z, y].
    w_v : jax.Array, shape (V,)
        int N_a dV of each reduced node.
    twist_u : jax.Array, shape (n,)
        Lagrange row of the rigid rotation about the beam axis.
    """
    dim = x_vd.shape[1]
    y_v = x_vd[:, dim - 2]
    z_v = x_vd[:, dim - 1]
    num_nodes = n_unique // 3
    psi0_u = jnp.tile(jnp.array([1., 0., 0.]), num_nodes)
    psi1_u = jnp.tile(jnp.array([0., 1., 0.]), num_nodes)
    psi2_u = jnp.tile(jnp.array([0., 0., 1.]), num_nodes)
    psi3_u = jnp.zeros(n_unique).at[1::3].set(-z_v).at[2::3].set(y_v)
    Psi_ur = jnp.column_stack([psi0_u, psi1_u, psi2_u, psi3_u])
    n_elem, n_node = x_end.shape[0], x_end.shape[1]

    def element_rows(x_nd):
        J_qdp = jnp.einsum("nd,qnp->qdp", x_nd, dphi_dxi_qnp)
        dV_q = jnp.abs(jnp.linalg.det(J_qdp)) * W_q
        dphi_dx_qnd = jnp.einsum("qpd,qnp->qnd", jnp.linalg.inv(J_qdp), dphi_dxi_qnp)
        idx_y = dphi_dx_qnd.shape[-1] - 2       # 1-D SG (plate layup): -1, its twist column is not used
        idx_z = dphi_dx_qnd.shape[-1] - 1
        int_dphi_dy_n = jnp.einsum("qn,q->n", dphi_dx_qnd[..., idx_y], dV_q)
        int_dphi_dz_n = jnp.einsum("qn,q->n", dphi_dx_qnd[..., idx_z], dV_q)
        twist_u = jnp.zeros(n_node * 3).at[1::3].set(int_dphi_dz_n).at[2::3].set(-int_dphi_dy_n)
        return jnp.einsum("qn,q->n", phi_qn, dV_q), twist_u

    int_phi_en, twist_eu = jax.vmap(element_rows)(x_end)
    dofs_eu = ((periodic_cells * 3).reshape(n_elem, n_node, 1)
               + jnp.array([0, 1, 2])).reshape(n_elem, n_node * 3)
    w_v = jnp.zeros(num_nodes).at[periodic_cells.ravel()].add(int_phi_en.ravel())
    return Psi_ur, w_v, jnp.zeros(n_unique).at[dofs_eu.ravel()].add(twist_eu.ravel())


def rigid_rows(w_v, ndof, twist_u=None):
    """Rigid-body Lagrange rows of every route: <w1> <w2> <w3>, and the twist for the beam model.

    Parameters
    ----------
    w_v : ndarray, shape (V,)
        int N_a dV of each reduced node.
    ndof : int
        3 solid, 6 shell.
    twist_u : ndarray, shape (V*ndof,), optional
        Row of the rigid rotation about the beam axis, None = no twist row.

    Returns
    -------
    C_ur : ndarray, shape (V*ndof, 3) or (V*ndof, 4)
        Lagrange columns <w1> <w2> <w3> (and the twist).
    """
    w_v = np.asarray(w_v, float)
    C_ur = np.zeros((len(w_v) * ndof, 3 if twist_u is None else 4))
    for k in range(3):
        C_ur[k::ndof, k] = w_v
    if twist_u is not None:
        C_ur[:, 3] = twist_u
    return C_ur


def rigid_body_rows(points, dof_map, x_end, dphi_dxi_qnp, phi_qn, W_q, periodic_cells):
    """Rigid modes and their Lagrange columns of a 1-D, 2-D or 3-D solid SG (beam: all 4, plate and solid: first 3).

    Parameters
    ----------
    points : ndarray, shape (V, d)
        SG node coordinates.
    dof_map : ndarray of int, shape (V*3,)
        Full dof -> master full dof.
    x_end : ndarray, shape (E, N, d)
        Element node coordinates of one batch.
    dphi_dxi_qnp : ndarray, shape (Q, N, p)
        Parametric basis gradients.
    phi_qn : ndarray, shape (Q, N)
        Basis values.
    W_q : ndarray, shape (Q,)
        Quadrature weights.
    periodic_cells : ndarray of int, shape (E, N)
        Connectivity in the reduced numbering.

    Returns
    -------
    Psi : ndarray, shape (n, 4)
        Translations and the twist [0, -z, y].
    Dc : ndarray, shape (n, 4)
        Lagrange columns <w1> <w2> <w3> and the twist.
    """
    uniq_v = np.unique(np.asarray(dof_map)[::3] // 3)
    x_vd = jnp.asarray(np.asarray(points, float)[uniq_v])
    Psi_ur, w_v, twist_u = _rigid_body_ops(x_vd, jnp.asarray(x_end), dphi_dxi_qnp, phi_qn, W_q,
                                           jnp.asarray(periodic_cells), 3 * len(uniq_v))
    return np.asarray(Psi_ur), rigid_rows(w_v, 3, np.asarray(twist_u))


def live_constraint_rows(G, ref):
    """Constraint rows without the empty ones, each scaled to the 2-norm ref.

    Parameters
    ----------
    G : sparse matrix, shape (k, n)
        Constraint rows.
    ref : float
        2-norm of every kept row after scaling.

    Returns
    -------
    G_scaled : scipy.sparse.csr_matrix, shape (k', n)
        Kept rows, scaled.
    kept : ndarray of int, shape (k',)
        Ids of the kept rows.
    """
    G_csr = sp.csr_matrix(G)
    nrm_k = np.sqrt(np.asarray(G_csr.multiply(G_csr).sum(axis=1)).ravel())
    keep_k = np.nonzero(nrm_k > EMPTY_ROW_RTOL * max(float(nrm_k.max(initial=0.0)), 1e-300))[0]
    return sp.diags(float(ref) / nrm_k[keep_k]) @ G_csr[keep_k], keep_k


# ---- msg: shell

def _drill_surface(x_nd, e3_d, phi_qn, dphi_dxi_qnp, W_q, perm):
    """Drilling rows of one surface element, one Lagrange multiplier per node.

    Parameters
    ----------
    x_nd : jax.Array, shape (N, 3)
        Element node coordinates.
    e3_d : jax.Array, shape (3,)
        Wall normal of the element.
    phi_qn : jax.Array, shape (Q, N)
        Basis values.
    dphi_dxi_qnp : jax.Array, shape (Q, N, 2)
        Parametric basis gradients.
    W_q : jax.Array, shape (Q,)
        Quadrature weights.
    perm : tuple of int
        (beam axis, cross-section axis 1, cross-section axis 2).

    Returns
    -------
    Ch : jax.Array, shape (N, 6N)
        Drilling rows on the element dofs.
    """
    D1_qn, D2_qn, dJ_q, xi1_qd, xi2_qd, yv_qd, _, _ = _shell_points(x_nd, e3_d, phi_qn, dphi_dxi_qnp, perm)
    Dr_qu = jax.vmap(partial(_shell_op_rows, "h"))(phi_qn, D1_qn, D2_qn, xi1_qd, xi2_qd, yv_qd)[1]
    return (phi_qn * (dJ_q * W_q)[:, None]).T @ Dr_qu


def _drill_weights(phi_qn):
    """Legendre polynomials P_0 .. P_(nl-2) of the contour coordinate at the Gauss points of a line element strip.

    Parameters
    ----------
    phi_qn : jax.Array, shape (Q, N)
        Basis values of the strip, N = 2 nl.

    Returns
    -------
    P_qk : jax.Array, shape (Q, nl - 1)
        Multiplier shape of each drilling row.
    """
    nl = phi_qn.shape[1] // 2
    r_n = np.linspace(-1.0, 1.0, nl)
    r_q = phi_qn @ jnp.asarray(np.concatenate([r_n, r_n[::-1]]))
    P_list = [jnp.ones_like(r_q), r_q]
    for j in range(1, nl - 2):
        P_list.append(((2 * j + 1) * r_q * P_list[j] - j * P_list[j - 1]) / (j + 1))
    return jnp.stack(P_list[:nl - 1], axis=1)


def _drill_strip(x_nd, e3_d, phi_qn, dphi_dxi_qnp, W_q, perm):
    """Drilling rows of one line element of the solid model (n_model 3) on its strip.

    Parameters
    ----------
    x_nd : jax.Array, shape (N, 3)
        Strip node coordinates.
    e3_d : jax.Array, shape (3,)
        Wall normal of the element.
    phi_qn : jax.Array, shape (Q, N)
        Basis values.
    dphi_dxi_qnp : jax.Array, shape (Q, N, 2)
        Parametric basis gradients.
    W_q : jax.Array, shape (Q,)
        Quadrature weights.
    perm : tuple of int
        (beam axis, cross-section axis 1, cross-section axis 2).

    Returns
    -------
    Ch : jax.Array, shape (nl - 1, 6N)
        Drilling rows on the element dofs.
    """
    D1_qn, D2_qn, dJ_q, xi1_qd, xi2_qd, yv_qd, _, _ = _shell_points(x_nd, e3_d, phi_qn, dphi_dxi_qnp, perm)
    Wt_qk = _drill_weights(phi_qn) * (dJ_q * W_q)[:, None]
    return Wt_qk.T @ jax.vmap(partial(_shell_op_rows, "h"))(phi_qn, D1_qn, D2_qn, xi1_qd, xi2_qd, yv_qd)[1]


def _drill_beam(x_nd, e3_d, phi_qn, dphi_dxi_qnp, W_q, perm, line):
    """Drilling rows of one element of the beam model (n_model 1), split on w, w' and the macro strain.

    Parameters
    ----------
    x_nd : jax.Array, shape (N, 3)
        Element (or strip) node coordinates.
    e3_d : jax.Array, shape (3,)
        Wall normal of the element.
    phi_qn : jax.Array, shape (Q, N)
        Basis values.
    dphi_dxi_qnp : jax.Array, shape (Q, N, 2)
        Parametric basis gradients.
    W_q : jax.Array, shape (Q,)
        Quadrature weights.
    perm : tuple of int
        (beam axis, cross-section axis 1, cross-section axis 2).
    line : bool
        True: line element strip (Legendre multipliers), False: surface element (one multiplier per node).

    Returns
    -------
    Ch : jax.Array, shape (k, 6N)
        Part on w.
    Cl : jax.Array, shape (k, 6N)
        Part on w'.
    Ce : jax.Array, shape (k, 4)
        Part on the macro strain [g11 k1 k2 k3].
    """
    D1_qn, D2_qn, dJ_q, xi1_qd, xi2_qd, yv_qd, x_qd, _ = _shell_points(x_nd, e3_d, phi_qn, dphi_dxi_qnp, perm)
    dA_kq = (_drill_weights(phi_qn) if line else phi_qn).T * (dJ_q * W_q)[None, :]

    def dr(op):
        return dA_kq @ jax.vmap(partial(_shell_op_rows, op))(phi_qn, D1_qn, D2_qn, xi1_qd, xi2_qd, yv_qd)[1]
    Rn1_q = x_qd[:, 1] * xi1_qd[:, 2] - x_qd[:, 2] * xi1_qd[:, 1]
    Rn2_q = x_qd[:, 1] * xi2_qd[:, 2] - x_qd[:, 2] * xi2_qd[:, 1]
    z_q = jnp.zeros_like(dJ_q)
    return dr("h"), dr("1"), dA_kq @ jnp.stack([z_q, -0.5 * (xi1_qd[:, 0] * Rn2_q - xi2_qd[:, 0] * Rn1_q), z_q, z_q],
                                               axis=1)


@partial(jax.jit, static_argnames=("n_model", "perm", "line"))
def _shell_constraint_elem(x_end, dphi_dxi_qnp, phi_qn, W_q, e3, n_model, perm, line):
    """Drilling rows and node weights of every element of one batch.

    Parameters
    ----------
    x_end : jax.Array, shape (E, N, 3)
        Element node coordinates.
    dphi_dxi_qnp : jax.Array, shape (Q, N, 2)
        Parametric basis gradients.
    phi_qn : jax.Array, shape (Q, N)
        Basis values.
    W_q : jax.Array, shape (Q,)
        Quadrature weights.
    e3 : jax.Array, shape (E, 3)
        Wall normal of each element.
    n_model : int
        1 beam, 3 solid.
    perm : tuple of int
        (beam axis, cross-section axis 1, cross-section axis 2).
    line : bool
        True for line element strips, False for surface elements.

    Returns
    -------
    rows : tuple of jax.Array
        Ch (E, k, 6N) drilling rows (k = N surface element, nl - 1 line element), w_en (E, N) node weights
        int N_a dA, and for n_model 1 also Cl (E, k, 6N) the w' part and Ce (E, k, 4) the macro part.
    """
    def one(x_nd, e3_d):
        dJ_q = _shell_points(x_nd, e3_d, phi_qn, dphi_dxi_qnp, perm)[2]
        w_n = (dJ_q * W_q) @ phi_qn
        if n_model != 1 and line:
            return _drill_strip(x_nd, e3_d, phi_qn, dphi_dxi_qnp, W_q, perm), w_n
        if n_model != 1:
            return _drill_surface(x_nd, e3_d, phi_qn, dphi_dxi_qnp, W_q, perm), w_n
        Ch_ku, Cl_ku, Ce_kh = _drill_beam(x_nd, e3_d, phi_qn, dphi_dxi_qnp, W_q, perm, line)
        return Ch_ku, w_n, Cl_ku, Ce_kh
    return jax.vmap(one)(x_end, e3)


def shell_constraint_rows(x_end, dphi_dxi_qnp, phi_qn, W_q, e3, periodic_cells, n_unique, n_model, perm=(0, 1, 2),
                          h=1.0, points=None, line=False, links=None):
    """Lagrange columns of a shell SG: drilling rows, rigid link rows, then the rigid-body rows.

    Parameters
    ----------
    x_end : jax.Array, shape (E, N, 3), or list of them per batch
        Element node coordinates.
    dphi_dxi_qnp : jax.Array, shape (Q, N, 2), or list
        Parametric basis gradients.
    phi_qn : jax.Array, shape (Q, N), or list
        Basis values.
    W_q : jax.Array, shape (Q,), or list
        Quadrature weights.
    e3 : jax.Array, shape (E, 3), or list
        Wall normal of each element.
    periodic_cells : ndarray of int, shape (E, N), or list
        Connectivity in the reduced numbering.
    n_unique : int
        Dofs of the solve, 6 per reduced node.
    n_model : int
        1 beam, 3 solid.
    perm : tuple of int, optional
        (beam axis, cross-section axis 1, cross-section axis 2).
    h : float, optional
        Strip depth of line elements, 1 for surface elements.
    points : ndarray, shape (n/6, 3), optional
        One point of each reduced node (n_model 1).
    line : bool, optional
        True for line element strips (nl - 1 rows per element), False for surface elements (one row per node).
    links : scipy.sparse matrix, shape (n, 6 j), optional
        Rigid link rows of the wall junctions, from rigid_link_rows.

    Returns
    -------
    rows : dict
        C (scipy.sparse.csc_matrix, (n, k + a)) the drilling and link columns, then <w1> <w2> <w3> (and the twist
        for n_model 1), n_drill (int) k the drilling and link columns, and for n_model 1 also Cl (csc, (n, k)) the
        part on w', Ce (ndarray, (k, 4)) the part on the macro strain, Psi (ndarray, (n, 4)) translations and twist.
    """
    is_list = isinstance(x_end, (list, tuple))
    parts = list(zip(*(a if is_list else [a] for a in (x_end, dphi_dxi_qnp, phi_qn, W_q, e3, periodic_cells))))
    perm = tuple(int(a) for a in perm)
    w_v = np.zeros(n_unique // 6)
    ce_vh = np.zeros((n_unique // 6, 4))                # surface elements: macro part of each node row
    row_parts, col_parts, ch_parts, cl_parts, ce_parts = [], [], [], [], []
    off = 0
    for x_end_b, dphi_b, phi_b, W_b, e3_b, cells_b in parts:
        out = [np.asarray(o) for o in _shell_constraint_elem(jnp.asarray(x_end_b), dphi_b, phi_b, W_b,
                                                             jnp.asarray(e3_b), int(n_model), perm, bool(line))]
        cells_en = np.asarray(cells_b, np.int64)
        n_elem, n_row, n_edof = out[0].shape                # n_row drilling rows per element
        dofs_e1u = (6 * cells_en[:, :, None] + np.arange(6)).reshape(n_elem, 1, n_edof)
        row_parts.append(np.broadcast_to(dofs_e1u, (n_elem, n_row, n_edof)).ravel())
        col_ek1 = (off + np.arange(n_elem * n_row)).reshape(n_elem, n_row, 1) if line else cells_en[:, :, None]
        col_parts.append(np.broadcast_to(col_ek1, (n_elem, n_row, n_edof)).ravel())
        ch_parts.append(out[0].ravel() / h)
        np.add.at(w_v, cells_en.ravel(), out[1].ravel() / h)
        if n_model == 1:
            cl_parts.append(out[2].ravel() / h)
            if line:
                ce_parts.append(out[3].reshape(-1, 4) / h)
            else:
                np.add.at(ce_vh, cells_en.ravel(), out[3].reshape(-1, 4))
        off += n_elem * n_row
    row_z, col_z = np.concatenate(row_parts), np.concatenate(col_parts)
    n_drill = off if line else n_unique // 6
    twist_u = None
    if n_model == 1:
        twist_u = np.zeros(n_unique)
        twist_u[3::6] = w_v
    Cd_uk = sp.csc_matrix((np.concatenate(ch_parts), (row_z, col_z)), shape=(n_unique, n_drill))
    Cd_uk.sum_duplicates()
    n_link = 0 if links is None else links.shape[1]
    C_rigid = sp.csc_matrix(rigid_rows(w_v, 6, twist_u))
    C_uk = sp.hstack([Cd_uk] + ([sp.csc_matrix(links)] if n_link else []) + [C_rigid], format="csc")
    res = {"C": C_uk, "n_drill": n_drill + n_link}
    if n_model == 1:
        xy_vd = np.asarray(points, float)[:, list(perm[1:])]
        Psi_ur = np.zeros((n_unique, 4))
        for k in range(3):
            Psi_ur[k::6, k] = 1.0
        Psi_ur[1::6, 3], Psi_ur[2::6, 3], Psi_ur[3::6, 3] = -xy_vd[:, 1], xy_vd[:, 0], 1.0
        res.update(Cl=sp.csc_matrix((np.concatenate(cl_parts), (row_z, col_z)), shape=(n_unique, n_drill + n_link)),
                   Ce=np.vstack([np.concatenate(ce_parts) if line else ce_vh, np.zeros((n_link, 4))]), Psi=Psi_ur)
    return res


def rigid_link_rows(links, r, n_unique, perm=(0, 1, 2)):
    """Rigid link rows of wall end nodes to a shared node: w_end = w_shared + om_shared x r, om_end = om_shared.

    Parameters
    ----------
    links : ndarray of int, shape (j, 2)
        [wall end node, shared node] of each link, reduced numbering.
    r : ndarray, shape (j, 3)
        Wall end node minus shared node, mesh coordinates.
    n_unique : int
        Dofs of the solve.
    perm : tuple of int, optional
        (beam axis, cross-section axis 1, cross-section axis 2).

    Returns
    -------
    C_link : scipy.sparse.csc_matrix, shape (n_unique, 6 j)
        Six Lagrange columns per link.
    """
    links_j2, r_jd = np.asarray(links, np.int64).reshape(-1, 2), np.asarray(r, float).reshape(-1, 3)[:, list(perm)]
    eps_ddd = np.zeros((3, 3, 3))
    eps_ddd[0, 1, 2] = eps_ddd[1, 2, 0] = eps_ddd[2, 0, 1] = 1.0
    eps_ddd[0, 2, 1] = eps_ddd[2, 1, 0] = eps_ddd[1, 0, 2] = -1.0
    row_z, col_z, val_z = [], [], []
    for k, ((a, b), r_d) in enumerate(zip(links_j2, r_jd)):
        for j in range(6):
            row_z += [6 * a + j, 6 * b + j]
            col_z += [6 * k + j] * 2
            val_z += [1.0, -1.0]
        for j in range(3):                       # - (om x r)_j = - eps_jml om_m r_l
            for m in range(3):
                c = float(eps_ddd[j, m] @ r_d)
                if c != 0.0:
                    row_z.append(6 * b + 3 + m)
                    col_z.append(6 * k + j)
                    val_z.append(-c)
    return sp.csc_matrix((val_z, (row_z, col_z)), shape=(n_unique, 6 * len(links_j2)))


def lagrange_parts(C):
    """Multiplier and lift maps of a set of Lagrange columns.

    Parameters
    ----------
    C : sparse matrix, shape (n, k)
        Lagrange columns of full column rank.

    Returns
    -------
    mult : callable
        mult(R) -> ndarray (k, m), the multipliers lam of K X + C lam = B from R = B - K X.
    lift : callable
        lift(g) -> ndarray (n, m), a field X with C^T X = g.
    """
    C_csc = sp.csc_matrix(C)
    s_k = 1.0 / np.sqrt(np.asarray(C_csc.multiply(C_csc).sum(axis=0)).ravel())
    Cs_uk = C_csc @ sp.diags(s_k)
    lu = splu(sp.csc_matrix(Cs_uk.T @ Cs_uk))

    def mult(R):
        return s_k[:, None] * lu.solve(np.asarray(Cs_uk.T @ np.asarray(R)))

    def lift(g):
        return np.asarray(Cs_uk @ lu.solve(s_k[:, None] * np.asarray(g, float)))
    return mult, lift
