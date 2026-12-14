"""sg_utilities.py -- SG input, materials, element properties, the opensg command and profile.

OPENSG_SLAB_BYTES:  memory budget of one element slab in bytes (environment, default 4e9)
path:               SG yaml file, msg: solid or msg: shell (str)
sg:                 SG dict of read_sg or layup_sg (dict)
params:             engineering constants E1 E2 E3 G12 G13 G23 nu12 nu13 nu23 (9,)
C_m:                stiffness of one material, Voigt xx yy zz yz xz xy, engineering shears (6, 6)
t:                  ply angle about y3 in degrees, fiber at +t (float)
material_param:     engineering constants per material, overrides the blocks, or None (n_mat, 9)
angles:             ply angle per material in degrees, overrides the blocks, or None (n_mat,)

1-D layup SG:
layup:              plies bottom (OML) first, each (material name, thickness, angle in degrees) (n_ply, 3)
materials:          material table of the yaml, each {name, E G nu (3,) flat or under elastic, optional cte} (list)
reference:          reference plane of the node coordinates, 0 bottom (OML) .. 1 top (IML) (float)

opensg command and profiling:
argv:               command line, [case.yaml] or [--profile, case.yaml] (list)
f:                  function profile times, called as f(*args, **kwargs) (callable)
n_calls:            steady calls of profile after the first (int)
name:               pipeline stage of a stage marker, one of STAGES (str)
on:                 stage timing on or off (bool)
first, steady:      stage times of the first call and the mean steady call {stage: s} (dict)

solid:
orientations:      element frames as the yaml writes them, components (y2, y3, axial) (E, 9)
elem_rotation:      element frames in solver order (axial, y2, y3), or None (E, 9)
R_flat:             one element frame, flattened direction cosines (9,)
n_model:            macro model, 1 beam, 2 plate, 3 solid (int)

batch run:
folder:             folder of SG yamls, or one SG yaml (str)
pattern:            file pattern of the SG yamls in folder (str)
workers:            processes of the batch, None or 1 runs every SG in this process (int)
"""
import os
import re

import numpy as np
import yaml

import jax
import jax.numpy as jnp

from opensg.sg_constitutive import (conductivity_tensor, cte_column, rotate_conductivity, rotate_cte,
                                    rotate_cte_with_matrix)


def slab_budget():
    """Out: element-slab memory budget in bytes."""
    return float(os.environ.get("OPENSG_SLAB_BYTES", 4e9))


# ================================================================ materials
def C_from_eng(params):
    """In:  params (9,).  Out: C (6, 6), the inverse of the compliance."""
    E1, E2, E3, G12, G13, G23, v12, v13, v23 = (float(x) for x in params)
    S = np.zeros((6, 6))
    S[0, 0] = 1.0 / E1
    S[1, 1] = 1.0 / E2
    S[2, 2] = 1.0 / E3
    S[3, 3] = 1.0 / G23
    S[4, 4] = 1.0 / G13
    S[5, 5] = 1.0 / G12
    S[0, 1] = S[1, 0] = -v12 / E1
    S[0, 2] = S[2, 0] = -v13 / E1
    S[1, 2] = S[2, 1] = -v23 / E2
    return np.linalg.inv(S)


def rotate_C(C_m, t):
    """In:  C_m, t.  Out: (6, 6) R C_m R^T, R the Voigt stress rotation about y3 (C_m itself at t = 0)."""
    if float(t) == 0.0:
        return np.asarray(C_m, float)
    th = np.deg2rad(float(t))
    c, s = np.cos(th), np.sin(th)
    cs = c * s
    R = np.array([
        [c ** 2, s ** 2, 0, 0, 0, -2 * cs],
        [s ** 2, c ** 2, 0, 0, 0, 2 * cs],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, c, s, 0],
        [0, 0, 0, -s, c, 0],
        [cs, -cs, 0, 0, 0, c ** 2 - s ** 2]])
    return R @ np.asarray(C_m, float) @ R.T


def build_material_C(sg, material_param=None, angles=None):
    """In:  sg (materials {id: type 0 E/nu | 1 engineering | 2 C, optional angle}), material_param, angles.
    Out: (n_mat, 6, 6) per material, sorted id order, ply angle applied."""
    if material_param is not None:
        rows = [C_from_eng(p) for p in np.asarray(material_param, float)]
        blk_ang = None
    else:
        rows, blk_ang = [], []
        for mid in sorted(sg["materials"]):
            m = sg["materials"][mid]
            if m["type"] == 0:
                E, nu = float(m["E"]), float(m["nu"])
                G = E / (2.0 * (1.0 + nu))
                rows.append(C_from_eng([E, E, E, G, G, G, nu, nu, nu]))
            elif m["type"] == 1:
                rows.append(C_from_eng(m["engineering"]))
            else:
                rows.append(np.asarray(m["C"], float))
            blk_ang.append(float(m.get("angle", 0.0)))
    C_by = np.stack(rows)
    if angles is not None:
        C_by = np.stack([rotate_C(C_m, t)
                         for C_m, t in zip(C_by, np.asarray(angles, float))])
    elif blk_ang is not None and any(a != 0.0 for a in blk_ang):
        C_by = np.stack([rotate_C(C_m, t) for C_m, t in zip(C_by, blk_ang)])
    return C_by


def ply_angles_used(sg, material_param=None, angles=None):
    """In:  sg, material_param, angles.
    Out: ({material id: deg} the angle build_material_C applied, [ids of type-2 blocks used as written])."""
    mids = sorted(sg["materials"])
    if angles is not None:
        return dict(zip(mids, (float(t) for t in
                               np.asarray(angles, float)))), []
    if material_param is not None:
        return {m: 0.0 for m in mids}, []
    mats = sg["materials"]
    ang = {m: float(mats[m].get("angle", 0.0) or 0.0) for m in mids}
    as_given = [m for m in mids
                if int(mats[m].get("type", -1)) == 2
                and mats[m].get("angle") is None]
    return ang, as_given


def rotate_C_with_matrix(C_m, R_flat):
    """In:  C_m, R_flat read column-major.  Out: (6, 6) K C_m K^T, K the Voigt stress transform."""
    R = R_flat.reshape(3, 3)
    r11, r12, r13 = R[0, 0], R[1, 0], R[2, 0]
    r21, r22, r23 = R[0, 1], R[1, 1], R[2, 1]
    r31, r32, r33 = R[0, 2], R[1, 2], R[2, 2]
    K = jnp.array([
        [r11**2, r12**2, r13**2, 2*r12*r13, 2*r11*r13, 2*r11*r12],
        [r21**2, r22**2, r23**2, 2*r22*r23, 2*r21*r23, 2*r21*r22],
        [r31**2, r32**2, r33**2, 2*r32*r33, 2*r31*r33, 2*r31*r32],
        [r21*r31, r22*r32, r23*r33, r22*r33 + r23*r32, r21*r33 + r23*r31,
         r21*r32 + r22*r31],
        [r11*r31, r12*r32, r13*r33, r12*r33 + r13*r32, r11*r33 + r13*r31,
         r11*r32 + r12*r31],
        [r11*r21, r12*r22, r13*r23, r12*r23 + r13*r22, r11*r23 + r13*r21,
         r11*r22 + r12*r21]])
    return K @ C_m @ K.T


_rotate_C_each = jax.jit(jax.vmap(rotate_C_with_matrix))
_rotate_cte_each = jax.jit(jax.vmap(rotate_cte_with_matrix))


def elem_rotation_from_yaml(orientations):
    """In:  orientations.  Out: elem_rotation (E, 9), each vector cycled [a, b, c] -> [c, a, b]."""
    o = np.asarray(orientations, float).reshape(-1, 3, 3)
    return o[:, :, [2, 0, 1]].reshape(-1, 9)


def get_heterogeneous_C_matrix(sg, material_param=None, angles=None,
                               elem_rotation=None):
    """In:  sg (mat_id 1-based), material_param, angles, elem_rotation.
    Out: (C_ess (E, 6, 6) in the SG frame, C_mat (E, 6, 6) in the element frame), jnp."""
    C_by = build_material_C(sg, material_param, angles)
    ids = np.asarray(sg["mat_id"], int) - 1
    C_mat = jnp.asarray(C_by[ids])
    if elem_rotation is None:
        return C_mat, C_mat
    R = jnp.asarray(elem_rotation, float).reshape(C_mat.shape[0], 9)
    return _rotate_C_each(C_mat, R), C_mat


def get_heterogeneous_cte(sg, material_param=None, angles=None,
                          elem_rotation=None):
    """In:  as get_heterogeneous_C_matrix.
    Out: temp_ess (E, 6) free thermal strain per unit temperature in the SG frame (jnp), None without any cte."""
    mids = sorted(sg["materials"])
    if not any(sg["materials"][m].get("cte") is not None for m in mids):
        return None
    ang, _ = ply_angles_used(sg, material_param, angles)
    a_by = np.stack([np.zeros(6) if sg["materials"][m].get("cte") is None
                     else rotate_cte(cte_column(sg["materials"][m]), ang[m])
                     for m in mids])
    ids = np.asarray(sg["mat_id"], int) - 1
    temp_ess = jnp.asarray(a_by[ids])
    if elem_rotation is None:
        return temp_ess
    R = jnp.asarray(elem_rotation, float).reshape(temp_ess.shape[0], 9)
    return _rotate_cte_each(temp_ess, R)


def elastic_constants(C_m):
    """In:  C_m.  Out: ({E1 E2 E3 G12 G13 G23 nu12 nu13 nu23} from S = C_m^-1, S (6, 6))."""
    S = np.linalg.inv(np.asarray(C_m, float))
    return {"E1": 1 / S[0, 0], "E2": 1 / S[1, 1], "E3": 1 / S[2, 2],
            "G12": 1 / S[5, 5], "G13": 1 / S[4, 4], "G23": 1 / S[3, 3],
            "nu12": -S[0, 1] / S[0, 0], "nu13": -S[0, 2] / S[0, 0],
            "nu23": -S[1, 2] / S[1, 1]}, S


# ---- the periodic 3-D beam SG

def periodic_beam_points(sg):
    """In:  sg 3-D.  Out: (V, 3) nodes in solver order (x1, x2, x3) = (mesh z, mesh x, mesh y)."""
    return np.asarray(sg["nodes"], float)[:, :3][:, [2, 0, 1]]


# ================================================================ SG input
ELASTIC_KEYS = ("E", "G", "nu", "engineering", "C", "elastic")
_HEADER_KEYS = ("msg", "n_model", "refined", "aperiodic", "omega", "reference",
                "analysis", "dim", "solver")


def _tokens(row):
    """In:  one yaml mesh row, any flow style.  Out: list of str tokens."""
    if not isinstance(row, (list, tuple)):
        row = [row]
    return " ".join(str(v) for v in row).replace(",", " ").split()


# ---------------------------------------------------------------- mesh blocks read without the yaml parser
_MESH_KEYS = (b"nodes", b"cells", b"elements", b"orientation", b"elementOrientations", b"mat_id")
_TOP_KEY = re.compile(rb"([A-Za-z_][\w\-]*)[ \t]*:(?=[ \t\r\n]|\Z)")


def _byte_set(chars):
    """In:  bytes.  Out: (256,) bool table, True for every byte in chars."""
    table = np.zeros(256, bool)
    table[list(chars)] = True
    return table


_PLAIN_BYTES = _byte_set(b"0123456789 \t\r\n,[]-+.eE")     # a mesh block of numbers holds only these
_SPACE_BYTES = _byte_set(b" \t\r\n")
_NOT_TOP_BYTES = _byte_set(b" \t\r\n#-")                     # first bytes of lines inside a top-level block


class _MeshRows(tuple):
    """(counts (R,) numbers per row, tokens (sum counts,) str) of one mesh block read without the yaml parser."""


def _mesh_rows(block, flat):
    """In:  block (bytes after `key:` up to the next top-level key), flat (True for mat_id: one list of numbers).
    Out: _MeshRows for rows `- [a, b, ...]` (a row may wrap over lines) or `- a b ...` (one line each), or one
         flow list `[a, b, ...]`, None for any other spelling (that block is read by yaml)."""
    b = np.frombuffer(block, np.uint8)
    if not _PLAIN_BYTES[b].all():
        return None
    sp = _SPACE_BYTES[b]
    is_entry = (b == 45) & np.r_[True, sp[:-1]] & np.r_[sp[1:], True]    # "- " starts a sequence entry
    lb, rb, comma = b == 91, b == 93, b == 44
    tok = ~(sp | is_entry | lb | rb | comma)
    first = np.flatnonzero(tok & ~np.r_[False, tok[:-1]])               # first byte of every number
    vis = np.flatnonzero(~sp)                                            # every visible byte
    if vis.size == 0:
        return None
    k = np.flatnonzero(comma[vis])                                       # a comma sits between two numbers
    if k.size and (k[0] == 0 or k[-1] == vis.size - 1
                   or not (tok[vis[k - 1]].all() and tok[vis[k + 1]].all())):
        return None
    entry, lbp, rbp, cmp = (np.flatnonzero(x) for x in (is_entry, lb, rb, comma))
    if lbp.size != rbp.size or (lbp >= rbp).any() or (rbp[:-1] >= lbp[1:]).any():
        return None                                                      # brackets [ ] [ ] ..., never nested

    def inside(pos):
        """In: byte positions.  Out: True where the byte lies between a [ and its ]."""
        if lbp.size == 0:
            return np.zeros(pos.size, bool)
        i = np.searchsorted(lbp, pos, side="right") - 1
        return (i >= 0) & (pos < rbp[np.maximum(i, 0)])
    n_tok = first.size
    if entry.size == 0:                                                  # one flow list
        if lbp.size != 1 or b[vis[0]] != 91 or b[vis[-1]] != 93:
            return None
        if flat:
            counts = np.array([n_tok], np.int64)
        elif cmp.size == max(n_tok - 1, 0):
            counts = np.ones(n_tok, np.int64)
        else:
            return None
    else:                                                                # one entry per row
        newline = np.flatnonzero(b == 10)
        if newline.size == 0 or vis[0] < newline[0]:                     # the key line holds nothing
            return None
        j = np.searchsorted(vis, newline)
        has = j < vis.size
        lead, start = vis[j[has]], newline[has]
        has = lead < np.r_[newline[1:], b.size][has]
        lead, column = lead[has], lead[has] - start[has]                 # first visible byte of every line
        at_entry = is_entry[lead]
        if not at_entry[0] or int(at_entry.sum()) != entry.size \
                or (column[at_entry] != column[0]).any() or (column[~at_entry] <= column[0]).any():
            return None
        if lbp.size:                                                     # rows [a, b, ...], may wrap over lines
            more = lead[~at_entry]
            after = vis[np.minimum(np.searchsorted(vis, entry) + 1, vis.size - 1)]
            if flat or lbp.size != entry.size or inside(entry).any() or not inside(first).all() \
                    or not inside(cmp).all() or not inside(more).all() or (b[after] != 91).any() \
                    or (b[more] == 91).any():
                return None
        elif not at_entry.all():                                         # rows a b ..., one line each
            return None
        counts = (np.array([n_tok], np.int64) if flat
                  else np.diff(np.r_[np.searchsorted(first, entry), n_tok]).astype(np.int64))
    clean = b.copy()
    clean[~(tok | sp)] = 32
    tokens = clean.tobytes().decode("ascii").split()
    if len(tokens) != n_tok:
        return None
    return _MeshRows((counts, tokens))


_LABELS_KEY = re.compile(rb"^( *)labels:(?=[ \t\r\n]|\Z)", re.M)
_LABELS_WORD = b"_opensg_labels_"
_LABELS_MIN_BYTES = 2048        # a smaller sets block reads faster through yaml


def _labels_lists(block):
    """In:  block (bytes of the top-level `sets:` block).
    Out: (the block with every `labels:` list of plain integers, `- n` lines or one flow list `[n, ...]`, replaced by
         a placeholder word, {placeholder: (L,) int64 labels}). A list in any other spelling stays for yaml."""
    found = list(_LABELS_KEY.finditer(block))
    if len(block) < _LABELS_MIN_BYTES or not found or _LABELS_WORD in block or b"{" in block:
        return block, {}
    b = np.frombuffer(block, np.uint8)
    starts = np.r_[0, np.flatnonzero(b == 10) + 1]
    starts = starts[starts < b.size]
    vis = np.flatnonzero(~_SPACE_BYTES[b])
    j = np.searchsorted(vis, starts)
    lead = vis[np.minimum(j, vis.size - 1)]
    has = (j < vis.size) & (lead < np.r_[starts[1:], b.size])
    starts, lead = starts[has], lead[has]                                # lines with a visible byte
    column = lead - starts
    entry = (b[lead] == 45) & ((lead + 1 == b.size) | _SPACE_BYTES[b[np.minimum(lead + 1, b.size - 1)]])
    pieces, labels, pos, stops = [], {}, 0, {}
    for m in found:
        c = len(m.group(1))
        if c not in stops:                       # lines that end a value whose key sits in column c
            stops[c] = starts[(column < c) | ((column == c) & ~entry)]
        k = np.searchsorted(stops[c], m.end())
        stop = int(stops[c][k]) if k < stops[c].size else len(block)
        value = block[m.end():stop]
        rows = _mesh_rows(value, False)          # counts 1 on every row: one number per list item
        if rows is None or (rows[0] != 1).any() or (b"[" in value and value.lstrip()[:1] != b"["):
            continue
        try:
            lab = np.array(rows[1], np.int64)
        except (ValueError, OverflowError):
            continue
        if ((lab >= 2 ** 53) | (lab <= -2 ** 53)).any():               # _num reads such words through float
            continue
        word = _LABELS_WORD + b"%d_" % len(labels)
        pieces += [block[pos:m.end()], b" " + word + b"\n"]
        pos = stop
        labels[word.decode("ascii")] = lab
    pieces.append(block[pos:])
    return b"".join(pieces), labels


def _put_labels(v, labels, used):
    """In:  parsed `sets` value, {placeholder: labels}, used (list).  Out: None, v with every placeholder value replaced
         by its labels array, the placeholders found appended to used."""
    if isinstance(v, dict):
        for k, x in v.items():
            if isinstance(x, str) and x in labels:
                v[k] = labels[x]
                used.append(x)
            else:
                _put_labels(x, labels, used)
    elif isinstance(v, list):
        for x in v:
            _put_labels(x, labels, used)


def _label_array(v):
    """In:  labels of one element set (int64 array or yaml list).  Out: (L,) int64, int() of every label."""
    if isinstance(v, np.ndarray) and v.dtype == np.int64:
        return v
    a = np.asarray(v)
    if a.ndim == 1 and a.dtype.kind in "iu" and a.dtype != np.uint64:
        return a.astype(np.int64)
    return np.asarray([int(x) for x in v], np.int64)


def _listed(v):
    """In:  yaml value with int64 label arrays.  Out: the same with every array a list of int (the shell `sets`)."""
    if isinstance(v, dict):
        return {k: _listed(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_listed(x) for x in v]
    return v.tolist() if isinstance(v, np.ndarray) else v


def _load_sg_yaml(path):
    """In:  path.  Out: the yaml mapping, its plain-number mesh blocks (nodes, cells, elements, orientation, mat_id)
         as _MeshRows read in one numpy step each, the plain-integer `labels:` lists of `sets` as (L,) int64
         arrays, every other block parsed by libyaml (CBaseLoader)."""
    from yaml import CBaseLoader as _YL          # every scalar a str, fast
    with open(path) as f:
        text = f.read()
    data = text.encode("utf-8")
    if data.startswith((b"---", b"%")) or b"\n---" in data or b"\n..." in data:
        return yaml.load(text, Loader=_YL)
    b = np.frombuffer(data, np.uint8)
    starts = np.r_[0, np.flatnonzero(b == 10) + 1]
    starts = starts[starts < b.size]
    top = starts[~_NOT_TOP_BYTES[b[starts]]].tolist()
    keys, ends = [], []
    for s in top:
        m = _TOP_KEY.match(data, s)
        if m is None:
            return yaml.load(text, Loader=_YL)
        keys.append(m.group(1))
        ends.append(m.end())
    if len(set(keys)) != len(keys):
        return yaml.load(text, Loader=_YL)
    rest, mesh, labels, sets_at = [data[:top[0]] if top else data], {}, {}, None
    for i, key in enumerate(keys):
        stop = top[i + 1] if i + 1 < len(top) else len(data)
        if key == b"sets":
            block, labels = _labels_lists(data[top[i]:stop])
            sets_at = (len(rest), data[top[i]:stop])
            rest.append(block)
            continue
        rows = _mesh_rows(data[ends[i]:stop], key == b"mat_id") if key in _MESH_KEYS else None
        if rows is None:
            rest.append(data[top[i]:stop])
        else:
            mesh[key.decode("ascii")] = rows
    raw = None
    if labels:
        try:
            raw = yaml.load(b"".join(rest).decode("utf-8"), Loader=_YL)
        except yaml.YAMLError:
            raw = None
        used = []
        if isinstance(raw, dict):
            _put_labels(raw.get("sets"), labels, used)
        if sorted(used) != sorted(labels):          # a placeholder landed elsewhere: the sets block goes to yaml
            rest[sets_at[0]] = sets_at[1]
            raw = None
    if raw is None:
        raw = yaml.load(b"".join(rest).decode("utf-8"), Loader=_YL)
    if raw is None and mesh:
        raw = {}
    if isinstance(raw, dict):
        raw.update(mesh)
    return raw


def _block_numbers(rows, dtype):
    """In:  rows (_MeshRows or the yaml list of a mesh block), int or float.
    Out: counts (R,) numbers per row, values (sum counts,) of dtype."""
    if isinstance(rows, _MeshRows):
        counts, tokens = rows
    else:
        tok = [_tokens(r) for r in rows]
        counts = np.array([len(t) for t in tok], np.int64)
        tokens = [v for t in tok for v in t]
    return counts, np.array(tokens, dtype=np.int64 if dtype is int else np.float64)


def _block_padded(counts, values):
    """In:  counts (R,), values (sum counts,).  Out: (R, max(3, w)) array, row r holds its counts[r] values then 0."""
    w = int(counts.max())
    out = np.zeros((counts.size, max(3, w)))
    row = np.repeat(np.arange(counts.size), counts)
    out[row, np.arange(values.size) - np.repeat(np.cumsum(counts) - counts, counts)] = values
    return out, w


def _block_matrix(counts, values):
    """In:  counts (R,), values (sum counts,).  Out: (R, w) array (same w on every row), (0,) for no row."""
    if counts.size == 0:
        return values
    if (counts != counts[0]).any():
        raise ValueError("mesh rows of different lengths: %d and %d numbers"
                         % (int(counts.min()), int(counts.max())))
    return values.reshape(counts.size, int(counts[0]))


def _block_lists(counts, values):
    """In:  counts (R,), values (sum counts,) int.  Out: list of R lists of int (element connectivity)."""
    if counts.size and (counts == counts[0]).all():
        return values.reshape(counts.size, int(counts[0])).tolist()
    flat, ends = values.tolist(), np.cumsum(counts).tolist()
    return [flat[e - n:e] for e, n in zip(ends, counts.tolist())]


def _num(v):
    """In:  yaml value (str scalars).  Out: the same with numbers as int / float."""
    if isinstance(v, dict):
        return {k: _num(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_num(x) for x in v]
    if isinstance(v, str):
        try:
            f = float(v)
        except ValueError:
            return v
        return int(f) if (f.is_integer() and "." not in v
                          and "e" not in v.lower()) else f
    return v


def _cte_values(v, name):
    """In:  yaml cte value, material name.  Out: list of 1, 3 or 6 finite floats."""
    items = list(v) if isinstance(v, (list, tuple)) else [v]
    try:
        out = [float(x) for x in items]
    except (TypeError, ValueError):
        out = None
    if out is None or len(out) not in (1, 3, 6) \
            or not all(np.isfinite(out)):
        raise ValueError("material %s: cte needs 1, 3 or 6 finite numbers,"
                         " got %r" % (name, v))
    return out


def _extras(m, out, mid):
    """In:  yaml material m, canonical block out, id.  Out: out with density, angle, cte, conductivity, name."""
    rho = m.get("rho", m.get("density"))
    if rho is not None and float(rho) > 0.0:
        out["density"] = float(rho)
    ang = m.get("angle")
    if ang is not None and float(ang) != 0.0:
        out["angle"] = float(ang)
    if "cte" in m:
        out["cte"] = _cte_values(m["cte"], m.get("name", mid))
    if m.get("conductivity") is not None:
        out["conductivity"] = m["conductivity"]
    if "name" in m:
        out["name"] = str(m["name"])
    return out


def _material_list_entry(m, mid):
    """In:  list-form material (flat or `elastic:`), id.  Out: type-1 block (conduction-only block without E/G/nu)."""
    m = _num(m)
    if not any(m.get(k) is not None for k in ELASTIC_KEYS):
        out = {} if m.get("type") is None else {"type": int(m["type"])}
        return _extras(m, out, mid)
    el = m.get("elastic", m)
    if not all(k in el for k in ("E", "G", "nu")):
        raise ValueError("material %r carries no E/G/nu" % m.get("name", m))

    def three(v):
        a = np.asarray(v, float).ravel()
        return list(np.broadcast_to(a, (3,)))
    out = {"type": 1, "engineering": (three(el["E"]) + three(el["G"])
                                      + three(el["nu"]))}
    return _extras(m, out, mid)


def _mat_id_from_sets(sets, n_elem, materials, mat_names):
    """In:  `sets: element:` list, n_elem, materials, names.  Out: (n_elem,) 1-based ids (by name, else by position)."""
    if len(sets) != len(materials):
        raise ValueError("%d element sets but %d materials"
                         % (len(sets), len(materials)))
    names = [str(s.get("name", "")) for s in sets]
    by_name = (all(n in mat_names for n in names)
               and len(set(names)) == len(names))
    mat_id = np.zeros(int(n_elem), int)
    for k, s in enumerate(sets):
        mid = (mat_names.index(names[k]) + 1) if by_name else (k + 1)
        raw_lab = s.get("labels", [])
        if isinstance(raw_lab, str) and raw_lab.strip().lower() == "all":
            mat_id[:] = mid
            continue
        lab = _label_array(raw_lab)
        if lab.size and (lab.min() < 1 or lab.max() > n_elem):
            raise ValueError("element set %r references a label outside"
                             " 1..%d" % (names[k], n_elem))
        mat_id[lab - 1] = mid
    if (mat_id == 0).any():
        raise ValueError("%d of %d elements belong to no element set"
                         % (int((mat_id == 0).sum()), n_elem))
    return mat_id


def _elements(rows):
    """In:  rows of the yaml `elements` block (1-based node numbers).  Out: list of lists, 0-based."""
    counts, values = _block_numbers(rows, int)
    return _block_lists(counts, values - 1)


def read_sg(path):
    """In:  path.
    Out: dict msg, header {msg n_model refined aperiodic omega reference analysis dim solver found in the file} and
         solid: dim, nodes (V, d), cells 0-based, mat_id (E,) 1-based, materials {id: block}, orientation (E, 9) | None
         shell: nodes (V, 3), cells 0-based, orientation (E, 9), sections, materials, sets."""
    raw = _load_sg_yaml(path)
    if not isinstance(raw, dict):
        raise ValueError("%s is not an SG yaml" % path)
    if "elementOrientations" in raw:            # the legacy frame key
        if "orientation" in raw:
            raise ValueError("%s carries the frame block twice" % path)
        raw["orientation"] = raw.pop("elementOrientations")
    header = _num({k: raw[k] for k in _HEADER_KEYS if k in raw})
    keys = set(raw)
    dialect = ("solid" if keys & {"cells", "mat_id"} else
               "shell" if {"elements", "sections", "orientation"} <= keys else
               "solid" if "elements" in keys else None)
    msg = str(header.get("msg", dialect)).strip().lower()
    if msg not in ("solid", "shell") or (dialect and dialect != msg):
        raise SystemExit("%s: msg %r does not match the mesh dialect %r"
                         % (path, header.get("msg"), dialect))
    nodes, w = _block_padded(*_block_numbers(raw["nodes"], float))
    nodes = nodes[:, :3] if w <= 3 else nodes
    if msg == "shell":
        return {"msg": "shell", "header": header, "nodes": nodes,
                "cells": _elements(raw["elements"]),
                "orientation": _block_matrix(*_block_numbers(raw["orientation"], float)),
                "sections": _num(raw["sections"]),
                "materials": _num(raw["materials"]),
                "sets": _listed(_num(raw.get("sets")))}
    if "sections" in raw and "cells" not in raw and "orientation" not in raw:
        sg = _read_plate_1d(raw, nodes[:, 0], _elements(raw["elements"]))
        sg.update(msg="solid", header=header, orientation=None)
        return sg
    if "cells" in raw:
        cells = _block_lists(*_block_numbers(raw["cells"], int))
        nodes = nodes[:, :w]                     # this spelling keeps the file's node width
    else:
        cells = _elements(raw["elements"])
    n_elem = len(cells)
    mats_raw = raw["materials"]
    if isinstance(mats_raw, dict):
        materials = {int(k): _num(v) for k, v in mats_raw.items()}
        for k, m in materials.items():
            if isinstance(m, dict) and "cte" in m:
                m["cte"] = _cte_values(m["cte"], m.get("name", k))
        mat_names = None
    else:
        blocks = [_material_list_entry(m, k + 1)
                  for k, m in enumerate(mats_raw)]
        materials = {k + 1: b for k, b in enumerate(blocks)}
        mat_names = [b.get("name") for b in blocks]
    if "mat_id" in raw:
        mat_id = (_block_numbers(raw["mat_id"], int)[1] if isinstance(raw["mat_id"], _MeshRows)
                  else np.asarray([int(v) for v in _tokens(raw["mat_id"])], np.int64))
    elif (raw.get("sets") or {}).get("element"):
        mat_id = _mat_id_from_sets(_num(raw["sets"]["element"]), n_elem,
                                   list(materials.values()),
                                   mat_names or []).astype(np.int64)
    elif len(materials) == 1:
        mat_id = np.full(n_elem, min(materials), np.int64)
    else:
        raise ValueError("%s: no mat_id and no element sets" % path)
    ori = raw.get("orientation")
    if ori is not None:
        ori = _block_matrix(*_block_numbers(ori, float)).reshape(n_elem, 9)
    dim = header.get("dim")
    if dim is None:
        span = nodes.max(axis=0) - nodes.min(axis=0)
        used = span > 1e-9 * max(float(span.max()), 1.0)
        dim = int(np.nonzero(used)[0].max() + 1) if used.any() else 1
    return {"msg": "solid", "header": header, "dim": int(dim),
            "nodes": nodes, "cells": cells, "mat_id": mat_id,
            "materials": materials,
            "orientation": ori}


def _conductivity_ess(sg, elem_rotation):
    """In:  sg, elem_rotation (E, 9) or None
    Out: k_ess (E, 3, 3) in the SG axes (ply angle about y3, then the element frame), None without conductivity"""
    mats = sg["materials"]
    mids = sorted(mats)
    given = [m for m in mids if mats[m].get("conductivity") is not None]
    if not given:
        return None
    if len(given) < len(mids):
        raise ValueError("material %s gives no conductivity while another material does: give it for every "
                         "material" % next(mats[m].get("name", m) for m in mids if m not in given))
    ang, _ = ply_angles_used(sg)
    K_m = [rotate_conductivity(conductivity_tensor(mats[m]["conductivity"]), ang[m]) for m in mids]
    K_e = np.stack(K_m)[np.searchsorted(np.asarray(mids), np.asarray(sg["mat_id"], int))]
    if elem_rotation is None:
        return K_e
    M = np.asarray(elem_rotation, float).reshape(-1, 3, 3)
    return np.einsum("eki,ekl,elj->eij", M, K_e, M)


def material_arrays(sg, n_model):
    """In:  sg (msg: solid), n_model
    Out: C_ess (E, 6, 6) or None (conductivity alone), temp_ess (E, 6) or None, k_ess (E, 3, 3) or None, SG axes"""
    mats = sg["materials"]
    elastic = [any(mats[m].get(k) is not None for k in ELASTIC_KEYS) for m in sorted(mats)]
    if any(elastic) and not all(elastic):
        raise ValueError("some materials give elastic constants and others do not: give them for every material, "
                         "or for none (the conductivity alone)")
    frames = None if sg.get("orientation") is None else elem_rotation_from_yaml(sg["orientation"])
    k_ess = _conductivity_ess(sg, frames) if n_model == 3 else None
    if not all(elastic):
        if k_ess is None:
            raise ValueError("no material gives elastic constants: the conductivity alone runs with n_model 3 and "
                             "`conductivity` in every material")
        return None, None, k_ess
    return get_heterogeneous_C_matrix(sg, None, None, frames)[0], get_heterogeneous_cte(sg, None, None, frames), k_ess


def element_sections(sg):
    """In: sg (msg: shell).  Out: sec (E,) section of each element, from the element sets the sections name."""
    names = [s.get("elementSet") for s in sg["sections"]]
    sec = np.full(len(sg["cells"]), -1, np.int64)
    for st in ((sg.get("sets") or {}).get("element") or []):
        if st["name"] in names:
            sec[_label_array(st["labels"]) - 1] = names.index(st["name"])
    if len(names) == 1:
        sec[sec < 0] = 0
    if (sec < 0).any():
        raise ValueError("element %d is in no element set of a section" % int(np.flatnonzero(sec < 0)[0] + 1))
    return sec


# ================================================================ the 1-D layup SG
LAYUP_ELEMENT_ORDER = 4         # one line element per ply, order 4 = 5 nodes, exact for the through-thickness warping


def layup_sg(layup, materials, reference):
    """In:  layup, materials, reference.
    Out: 1-D SG dict: dim 1, nodes (V, 3) with x3 from the reference plane in column 0, cells (n_ply, 5) end nodes
         first, mat_id (n_ply,) = ply number, materials {ply number: type 2, ply-rotated C (6, 6), cte (6,) if given}."""
    by_name = {b.get("name"): b for b in (_material_list_entry(m, k + 1) for k, m in enumerate(materials))}
    p, n_ply = LAYUP_ELEMENT_ORDER, len(layup)
    t = [float(ply[1]) for ply in layup]
    z = np.concatenate([[0.0], np.cumsum(t)])                    # ply faces, x3 from the bottom
    nodes = np.zeros((p * n_ply + 1, 3))
    nodes[:-1, 0] = (z[:-1, None] + (z[1:] - z[:-1])[:, None] * np.arange(p) / p).ravel()
    nodes[-1, 0] = z[-1]
    nodes[:, 0] -= float(reference) * sum(t)
    plies = {}
    for k, (name, _, angle) in enumerate(layup):
        m = by_name[str(name)]
        plies[k + 1] = {"type": 2, "C": rotate_C(C_from_eng(m["engineering"]), float(angle)),
                        "density": float(m.get("density", 0.0))}
        if "cte" in m:
            plies[k + 1]["cte"] = [float(v) for v in rotate_cte(cte_column(m), float(angle))]
    return {"dim": 1, "nodes": nodes, "cells": [[p * e, p * e + p] + list(range(p * e + 1, p * e + p))
                                                for e in range(n_ply)],
            "mat_id": np.arange(1, n_ply + 1), "materials": plies}


def layup_sgs(sg, reference):
    """In:  sg (msg: shell), reference.  Out: list of 1-D layup SG dicts, one per section (layup_sg)."""
    return [layup_sg(s["layup"], sg["materials"], reference) for s in sg["sections"]]


def _read_plate_1d(raw, x3, elements, atol=1e-9):
    """In:  parsed yaml of the 1-D plate spelling (sg: plate_1d), one 5-node element per ply, the plies in `sections`
         (elementSet, material, angle, optional thickness), reference_fraction in `sg` or the first node at -reference h,
         x3 node coordinates (V,), elements 0-based node lists, one per ply.
    Out: SG dict of layup_sg."""
    sets = {s["name"]: (_label_array(s["labels"]) - 1).tolist() for s in _num(raw["sets"])["element"]}
    layup = []
    for sec in _num(raw["sections"]):
        eids = sets[sec["elementSet"]]
        if len(eids) != 1 or len(elements[eids[0]]) != LAYUP_ELEMENT_ORDER + 1:
            raise ValueError("ply %r: the 1-D layup SG has one %d-node element per ply"
                             % (sec["elementSet"], LAYUP_ELEMENT_ORDER + 1))
        span = abs(x3[elements[eids[0]][-1]] - x3[elements[eids[0]][0]])
        t = float(sec.get("thickness", span))
        if abs(t - span) > atol * max(span, 1e-300):
            raise ValueError("ply %r declares thickness %g but its element spans %g" % (sec["elementSet"], t, span))
        layup.append((sec["material"], t, sec["angle"]))
    h = sum(ply[1] for ply in layup)
    head = _num(raw.get("sg") or {})
    ref = float(head["reference_fraction"]) if "reference_fraction" in head else (float(-x3[0] / h) if h > 0 else 0.0)
    return layup_sg(layup, raw["materials"], ref)


# ================================================================ profiling

def profile(f, *args, n_calls=3, **kwargs):
    """In:  f, its args and kwargs, n_calls steady calls after the first
    Out: (result of the last call, {first, mean, min, max, std (s), peak_host (bytes), peak_device (bytes or None),
         stages_first, stages: the stage times of the first call and of the mean steady call {stage: s}}).
    The first call (compile and trace) against the steady calls, each ended by jax.block_until_ready, the line femx
    timeit prints (femx bff5be4 fe_jax/profiling.py), the peak resident host memory from a sampling thread and the
    peak JAX device memory when a GPU is there."""
    import statistics
    import threading
    import time
    import psutil
    proc = psutil.Process()
    peak = [proc.memory_info().rss]
    stop = threading.Event()

    def sample():
        while not stop.wait(PROFILE_SAMPLE_S):
            peak[0] = max(peak[0], proc.memory_info().rss)
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    steady = {}
    try:
        stage_timing(True)
        t0 = time.perf_counter()
        out = jax.block_until_ready(f(*args, **kwargs))
        first = time.perf_counter() - t0
        first_st = stage_timing(True)
        times = []
        for _ in range(n_calls):
            t0 = time.perf_counter()
            out = jax.block_until_ready(f(*args, **kwargs))
            times.append(time.perf_counter() - t0)
            for s, v in stage_timing(True).items():
                steady[s] = steady.get(s, 0.0) + v / n_calls
    finally:
        stage_timing(False)
        stop.set()
        th.join()
    peak_host = max(peak[0], proc.memory_info().rss)
    gpus = [d for d in jax.devices() if d.platform == "gpu"]
    peak_dev = max((d.memory_stats() or {}).get("peak_bytes_in_use", 0) for d in gpus) if gpus else None
    mean = sum(times) / n_calls
    std = statistics.stdev(times) if n_calls > 1 else 0.0
    print(f'Call to "{getattr(f, "__name__", "f")}" JIT took {first - mean:.6f} sec and calls took {mean:.6f} sec / '
          f'call (n_calls: {n_calls} min: {min(times):.6f} max: {max(times):.6f} std-dev: {std:.6f})')
    print("Peak host memory: %.3f GB%s" % (peak_host / 1e9, "" if peak_dev is None else
                                           ", peak device memory: %.3f GB" % (peak_dev / 1e9)))
    return out, dict(first=first, mean=mean, min=min(times), max=max(times), std=std, peak_host=peak_host,
                     peak_device=peak_dev, stages_first=first_st, stages=steady)


PROFILE_SAMPLE_S = 0.01         # host memory sampling interval of profile (s)


# ---- stage timing (opensg --profile)

STAGES = ("reading and materials", "periodicity", "mesh tables", "assembly", "constraint rows", "solve", "law",
          "thermal", "conduction", "mass", "writing")
_stage_times = None             # {stage: s} while stage timing is on, None when off
_stage_stack = []               # open stages: [name, start, time of the stages inside]


class _NoStage:
    """The stage marker while timing is off: does nothing."""
    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_NO_STAGE = _NoStage()


def _barrier():
    """Waits until every JAX array computed so far is ready."""
    for a in jax.live_arrays():
        a.block_until_ready()


class _Stage:
    """A stage marker while timing is on: its own time (the stages inside it not counted), ended by _barrier."""
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        import time
        _barrier()
        _stage_stack.append([self.name, time.perf_counter(), 0.0])
        return self

    def __exit__(self, *exc):
        import time
        _barrier()
        name, t0, inner = _stage_stack.pop()
        dt = time.perf_counter() - t0
        if _stage_times is not None:
            _stage_times[name] = _stage_times.get(name, 0.0) + dt - inner
        if _stage_stack:
            _stage_stack[-1][2] += dt
        return False


def stage(name):
    """In:  name, one of STAGES.  Out: context marker of that stage, free while stage timing is off."""
    return _NO_STAGE if _stage_times is None else _Stage(name)


def stage_timing(on):
    """In:  on (bool).  Out: the stage times collected since the last call {stage: s}, timing on or off after it."""
    global _stage_times
    out = dict(_stage_times or {})
    _stage_times = {} if on else None
    return out


def stage_table(first, steady):
    """Prints one row per stage: first call (s), mean steady call (s), share of the steady call."""
    total = sum(steady.values()) or 1.0
    print("\n%-22s %10s %10s %7s" % ("stage", "first s", "steady s", "share"))
    for s in STAGES:
        if s in first or s in steady:
            print("%-22s %10.4f %10.4f %6.1f%%" % (s, first.get(s, 0.0), steady.get(s, 0.0),
                                                     100.0 * steady.get(s, 0.0) / total))
    print("%-22s %10.4f %10.4f" % ("total", sum(first.values()), sum(steady.values())))


# ================================================================ batch run

def msg_batch(folder, pattern="*.yaml", workers=None):
    """In:  folder, pattern, workers
    Out: one dict per SG yaml of folder that matches pattern, in name order: station (file name without .yaml),
         status ("ok" or "failed"), error (str or None), model, dofs (rows of V0), time (s), solver, diag (main
         diagonal of the constitutive law, or k_eff when only the conductivity is asked), result (the dict of
         sg_main.run, None when the station failed).
    workers None or 1: every yaml goes through sg_main.run in this one Python process, so JAX compiles each kernel
    once for all stations of the same element type. workers > 1: a pool of that many spawned processes, each
    station in one of them, the threads of each process set by OMP_NUM_THREADS (the script that calls msg_batch
    needs the "if __name__ == '__main__':" guard). The files of run are written next to each yaml. A failing station
    is reported and the others go on. <folder>/batch_summary.txt holds one row per station. folder may also be one
    yaml: that station alone, no summary file (the job of one pool process)."""
    import glob
    import time
    import traceback
    from opensg.sg_main import _LAWS, _yaml_keys, run
    from opensg.sg_solvers import _DIRECT_WALL
    one = os.path.isfile(folder)
    paths = [folder] if one else sorted(glob.glob(os.path.join(folder, pattern)))
    if not paths:
        raise ValueError("no file matches %s" % os.path.join(folder, pattern))
    n_proc = 1 if workers is None else int(workers)
    if n_proc < 1:
        raise ValueError("workers: None or a count of processes >= 1, got %r" % (workers,))
    rows = []
    t_all = time.perf_counter()
    if n_proc > 1 and len(paths) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        print("Batch of %d stations on %d processes" % (len(paths), min(n_proc, len(paths))), flush=True)
        with ProcessPoolExecutor(min(n_proc, len(paths)), mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(msg_batch, path) for path in paths]
            for path, job in zip(paths, jobs):
                try:
                    rows.append(job.result()[0])
                except Exception as e:      # the process of this station died (memory, signal)
                    rows.append(dict(station=os.path.splitext(os.path.basename(path))[0], status="failed",
                                     error="%s: %s" % (type(e).__name__, (str(e).strip().splitlines() or [""])[0]),
                                     model="-", dofs=None, time=None, solver="-", diag=None, result=None))
    else:
        for i, path in enumerate(paths):
            station = os.path.splitext(os.path.basename(path))[0]
            print("\n==== station %s%s" % ("" if one else "%d of %d: " % (i + 1, len(paths)), station), flush=True)
            row = dict(station=station, status="failed", error=None, model="-", dofs=None, time=None, solver="-",
                       diag=None, result=None)
            t0 = time.perf_counter()
            try:
                hdr = _yaml_keys(path, ("n_model", "refined", "solver"))
                n_model = int(hdr.get("n_model", 0) or 0)
                refined = 0 if n_model == 3 else int(hdr.get("refined", 0) or 0)
                row["model"] = _LAWS.get((n_model, refined), ("-",))[0].replace(" ", "-")
                out = run(path)
                r = out["homo"]
                row.update(status="ok", result=out)
                if r.get("V0") is not None:
                    row["dofs"] = int(np.shape(r["V0"])[0])
                law = r.get("const_law")
                row["diag"] = np.diag(np.asarray(law)) if law is not None else np.diag(np.atleast_2d(r["k_eff"]))
                solver = r.get("solver") or hdr.get("solver") or "auto"
                if solver == "auto" and row["dofs"] is not None and row["dofs"] < _DIRECT_WALL:
                    solver = "direct"
                row["solver"] = solver
            except (Exception, SystemExit) as e:
                row["error"] = "%s: %s" % (type(e).__name__, (str(e).strip().splitlines() or [""])[0])
                traceback.print_exc()
                print("station %s failed, the batch goes on" % station, flush=True)
            row["time"] = time.perf_counter() - t0
            rows.append(row)
    if one:
        return rows
    t_all = time.perf_counter() - t_all
    n_ok = sum(r["status"] == "ok" for r in rows)
    with open(os.path.join(folder, "batch_summary.txt"), "w") as f:
        f.write("# OpenSG batch run of %s (pattern %s), %s, %d process%s\n"
                % (os.path.abspath(folder), pattern, time.strftime("%Y-%m-%d %H:%M:%S"), min(n_proc, len(paths)),
                   "" if min(n_proc, len(paths)) == 1 else "es"))
        f.write("# %d stations, %d ok, %d failed, total time %.2f s (the first station of each element type "
                "in each process includes the JAX compile)\n" % (len(rows), n_ok, len(rows) - n_ok, t_all))
        f.write("# law_diagonal: main diagonal of the constitutive law in the order of <station>.out, "
                "or k_eff when only the conductivity is asked\n")
        w = max(len("station"), *(len(r["station"]) for r in rows))
        f.write("%-*s %-7s %-20s %9s %9s %-8s law_diagonal\n" % (w, "station", "status", "model", "dofs", "time_s",
                                                                 "solver"))
        for r in rows:
            f.write("%-*s %-7s %-20s %9s %9s %-8s %s\n" % (
                w, r["station"], r["status"], r["model"], "-" if r["dofs"] is None else r["dofs"],
                "-" if r["time"] is None else "%.2f" % r["time"], r["solver"],
                "-" if r["diag"] is None else " ".join("%.10e" % v for v in r["diag"])))
        for r in rows:
            if r["error"] is not None:
                f.write("# failed %s: %s\n" % (r["station"], r["error"]))
    print("\nBatch of %d stations: %d ok, %d failed, %.2f s, summary in %s"
          % (len(rows), n_ok, len(rows) - n_ok, t_all, os.path.join(folder, "batch_summary.txt")), flush=True)
    return rows
