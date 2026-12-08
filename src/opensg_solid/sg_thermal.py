"""sg_thermal.py -- the thermal side of the solid engine: the material
values of `cte` and `conductivity`, and the MSG homogenization of the
steady heat conduction (the effective thermal conductivity).

Formulation: X. Liu, B. Peng, W. Yu, "Multiscale modeling of the effective
thermal conductivity of 2D woven composites by mechanics of structure
genome and neural networks", International Journal of Heat and Mass
Transfer 179 (2021) 121673, equations (6) to (14) and (18).  The
temperature inside the SG is the macro temperature plus a fluctuation w,
periodic on the SG and with zero average.  The fluctuation has one unknown
per node and three load cases, the three unit macro temperature gradients.
The structure is that of the elastic SG problem, with the gradient in place
of the strain and the 3x3 conductivity K in place of C:

    E    = sum int G^T K G dV        (N x N per element)
    D_hg = sum int G^T K dV          (N x 3 per element)
    D_gg = sum int K dV              (3 x 3)
    E V0 = -D_hg                     (three right-hand sides)
    K_eff = (D_gg + V0^T D_hg) / omega

G holds the gradients of the shape functions in the SG axes (y1, y2, y3).
A 1-D or 2-D SG fills the LAST slots of (y1, y2, y3), as the elastic kernel
of sg_assembly does.  The node map, the pinned node, the boundary nodes of
the aperiodic mode, the element batches of a mixed SG, the SG measure and
the sparse direct solver are those of the elastic solve.

Both thermal values are second-order tensors in the material axes.  One
rotation rule serves both: the ply angle about y3 (Q T Q^T), then the
element frame (M^T T M, the direction rotate_C_with_matrix uses).

Voigt order of the six values: [11 22 33 23 13 12].  The CTE carries the
engineering shears (2a23 2a13 2a12), the conductivity the tensor
components (k23 k13 k12).

# ----------------------------------------------------------------------------
# ALL VARIABLES USED IN THIS MODULE
# ----------------------------------------------------------------------------
# inputs
#   v                   a yaml value: one number or a list of 1, 3 or 6
#   kind                "cte" | "conductivity"
#   sc                  parsed SG dict (sg_mesh.load_sg_input)
#   material_param, angles, elem_rotation   as sg_materials
#   x_end               (E, N, d) element node coordinates, d = SG dimension
#   dphi_dxi_qnp, W_q   (Q, N, p) parametric basis gradients, (Q,) weights
#   K_ess               (E, 3, 3) per-element conductivity in the SG axes
#   periodic_cells      (E, N) reduced (periodic) node connectivity
#   n_nodes             number of reduced nodes (the unknowns)
#   omega               the SG measure of the elastic solve
#   bdofs               (n_b,) reduced node ids with w = 0, or None
#   batches             mixed SG: list of {x_end, dphi_dxi_qnp, W_q,
#                       periodic_cells, idx}
# working
#   g                   (e, Q, N, 3) shape gradients in the SG axes
#   wq                  (e, Q) |det J| times the quadrature weight
#   Ke, Dhg_e           (e, N, N), (e, N, 3) element blocks
#   A                   (n_nodes, n_nodes) pinned csr
# outputs
#   k_eff               (3, 3) effective conductivity, SG axes
#   V0                  (n_nodes, 3) fluctuation per unit gradient
# ----------------------------------------------------------------------------
"""
import time

import numpy as np

_KINDS = ("cte", "conductivity")
# the element blocks are built in slabs of at most this many bytes
_SLAB_BYTES = 2.0e8


# ------------------------------------------------------------- material side
def thermal_values(v, name, kind):
    """The six thermal values of one material block, in its own axes.

    In:  v -- the yaml value: one number (isotropic), three numbers (along
         the material axes 1 2 3) or six numbers ([11 22 33 23 13 12]),
         name -- the material name or id, quoted in a message,
         kind "cte" (six = a11 a22 a33 2a23 2a13 2a12, per degree) or
         "conductivity" (six = k11 k22 k33 k23 k13 k12).
    Out: (6,) float ndarray.  Raises ValueError on another count, a
         non-finite value or a value that is not a number (a quoted
         number included)."""
    if kind not in _KINDS:
        raise ValueError("kind must be 'cte' or 'conductivity', got %r"
                         % (kind,))
    items = list(v) if isinstance(v, (list, tuple, np.ndarray)) else [v]
    bad = [x for x in items
           if isinstance(x, (str, bytes, bool, np.bool_))
           or not isinstance(x, (int, float, np.integer, np.floating))]
    if bad:
        raise ValueError(
            "material %s: %s needs numbers, got %r (a quoted or non-numeric"
            " value)" % (name, kind, v))
    out = np.array([float(x) for x in items], float)
    if out.size not in (1, 3, 6) or not np.all(np.isfinite(out)):
        raise ValueError(
            "material %s: %s needs 1, 3 or 6 finite numbers, got %d value(s)"
            " %r" % (name, kind, out.size, v))
    if out.size == 1:
        return np.array([out[0], out[0], out[0], 0.0, 0.0, 0.0])
    if out.size == 3:
        return np.array([out[0], out[1], out[2], 0.0, 0.0, 0.0])
    return out


def sym_tensor(v6, kind):
    """The 3x3 symmetric tensor of six Voigt values.

    In:  v6 (6,) [11 22 33 23 13 12], kind "cte" (engineering shears,
         halved here) or "conductivity" (tensor components).
    Out: (3, 3) float ndarray."""
    v = np.asarray(v6, float).ravel()
    h = 0.5 if kind == "cte" else 1.0
    if kind not in _KINDS:
        raise ValueError("kind must be 'cte' or 'conductivity', got %r"
                         % (kind,))
    return np.array([[v[0], h * v[5], h * v[4]],
                     [h * v[5], v[1], h * v[3]],
                     [h * v[4], h * v[3], v[2]]])


def voigt(T, kind):
    """The six Voigt values of a 3x3 tensor, the inverse of sym_tensor.

    In:  T (3, 3), kind "cte" (shears doubled) or "conductivity".
    Out: (6,) float ndarray [11 22 33 23 13 12]."""
    T = np.asarray(T, float)
    f = 2.0 if kind == "cte" else 1.0
    if kind not in _KINDS:
        raise ValueError("kind must be 'cte' or 'conductivity', got %r"
                         % (kind,))
    return np.array([T[0, 0], T[1, 1], T[2, 2], f * T[1, 2], f * T[0, 2],
                     f * T[0, 1]])


def rotate_tensor(T, angle_deg=0.0, frame=None):
    """A second-order tensor from the material axes to the SG axes.

    The ply angle first, Q T Q^T with Q = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    (the fiber at +angle about y3, the sense of the CTE rotation of
    sg_materials), then the element frame, M^T (.) M with the rows of M the
    frame axes e1 e2 e3 in solver components (rotate_C_with_matrix).

    In:  T (3, 3), angle_deg float, frame (9,) or (3, 3) or None.
    Out: (3, 3) float ndarray."""
    T = np.asarray(T, float)
    if float(angle_deg) != 0.0:
        th = np.deg2rad(float(angle_deg))
        c, s = np.cos(th), np.sin(th)
        Q = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        T = Q @ T @ Q.T
    if frame is not None:
        M = np.asarray(frame, float).reshape(3, 3)
        T = M.T @ T @ M
    return T


def element_cte(sc, material_param=None, angles=None, elem_rotation=None):
    """The per-element CTE columns of the solid engine, (E, 6) or None.

    The CTE stays a load case of the elastic solve, and its material side
    stays sg_materials.get_heterogeneous_cte. This name returns exactly its
    numbers.

    In:  as sg_materials.get_heterogeneous_cte.
    Out: (E, 6) float ndarray in the SG axes, or None when no material
         gives `cte`."""
    from .sg_materials import get_heterogeneous_cte
    a = get_heterogeneous_cte(sc, material_param, angles, elem_rotation)
    return None if a is None else np.asarray(a, float)


def conductivity_requested(materials):
    """True when some material block gives `conductivity`.

    In:  materials {id: block}.
    Out: bool."""
    return any(isinstance(m, dict) and m.get("conductivity") is not None
               for m in materials.values())


# the keys of a material block that give its elastic law: type 0 (E, nu),
# type 1 (engineering), type 2 (C), and the flat (E, G, nu) and nested
# (`elastic:`) entries of the list-form `materials:` block
ELASTIC_KEYS = ("E", "G", "nu", "engineering", "C", "elastic")


def has_elastic_constants(m):
    """True when a material block gives elastic constants.

    In:  m -- one material block (dict).
    Out: bool, True when the block holds any key of ELASTIC_KEYS."""
    return isinstance(m, dict) and any(m.get(k) is not None
                                       for k in ELASTIC_KEYS)


# a yaml null as the untyped libyaml loader of the SG readers returns it:
# `E: null` -> 'null', `E: ~` -> '~', `E:` with no value -> ''
_NULL_TEXT = ("null", "Null", "NULL", "~", "")


def refuse_null_elastic_keys(materials, where=""):
    """Refuse an elastic key written as a yaml null.

    The SG readers parse with the untyped libyaml loader, which returns a
    null as the text 'null', '~' or ''.  Such a key would count as given
    (has_elastic_constants) and fail later in the elastic path, so it is
    refused here, on the conductivity-only and the elastic path alike.

    In:  materials {id: block} as read (before any conversion), where str --
         the file, quoted in a message.
    Out: None.  Raises ValueError with one line naming the material and the
         key."""
    pre = (where + ": ") if where else ""
    for k, m in materials.items():
        if not isinstance(m, dict):
            continue
        keys = [(key, m[key]) for key in ELASTIC_KEYS if key in m]
        if isinstance(m.get("elastic"), dict):
            keys += [("elastic." + key, m["elastic"][key])
                     for key in ("E", "G", "nu") if key in m["elastic"]]
        for key, v in keys:
            if v is None or (isinstance(v, str) and v.strip() in _NULL_TEXT):
                raise ValueError(
                    "%smaterial %s: %s is null: leave the key out for a"
                    " conductivity-only run, or give a value"
                    % (pre, m.get("name", k), key))


def conduction_only(materials, n_model, where=""):
    """Whether the solid model solves the conduction problem alone.

    Every material gives elastic constants: False, the run is the elastic
    solve (and the conduction after it when `conductivity` is given).  No
    material gives them: True when every material gives `conductivity`,
    none gives `cte` and n_model is 3.  Every other case is refused before
    any solve.

    In:  materials {id: block}, n_model int, where str -- the file, quoted
         in a message.
    Out: bool.  Raises ValueError with one line: some materials give
         elastic constants and others do not (naming the first without
         them), no elastic constants with `cte` (the CTE needs the elastic
         law), no elastic constants with n_model 1 or 2 (the conductivity
         is the solid model's), neither elastic constants nor
         conductivity."""
    pre = (where + ": ") if where else ""
    mids = sorted(materials)

    def _name(m):
        b = materials[m]
        return str(b.get("name", m)) if isinstance(b, dict) else str(m)
    bare = [m for m in mids if not has_elastic_constants(materials[m])]
    if not bare:
        return False
    if len(bare) < len(mids):
        given = [m for m in mids if m not in bare]
        raise ValueError(
            "%smaterial %s gives no elastic constants while material %s"
            " does: give elastic constants for every material, or for none"
            " (the conduction-only run)" % (pre, _name(bare[0]),
                                            _name(given[0])))
    if not conductivity_requested(materials):
        raise ValueError(
            "%sno material gives elastic constants or conductivity: there"
            " is nothing to compute" % pre)
    cte = [m for m in mids if materials[m].get("cte") is not None]
    if cte:
        raise ValueError(
            "%smaterial %s gives cte but no material gives elastic"
            " constants: the CTE needs the elastic law" % (pre,
                                                           _name(cte[0])))
    if int(n_model) != 3:
        raise ValueError(
            "%sno material gives elastic constants and n_model is %d: the"
            " conductivity is the solid model's, run it with n_model 3"
            % (pre, int(n_model)))
    return True


def check_conductivity(materials, where=""):
    """Validate the `conductivity` of every material block in place.

    No block gives it: nothing happens.  Some block gives it: every block
    must, each value becomes a list of 1, 3 or 6 floats.

    In:  materials {id: block} (changed in place), where str -- the file,
         quoted in a message.
    Out: bool, True when the key is requested.  Raises ValueError."""
    if not conductivity_requested(materials):
        return False
    pre = (where + ": ") if where else ""
    miss = [str(m.get("name", k)) if isinstance(m, dict) else str(k)
            for k, m in sorted(materials.items())
            if not isinstance(m, dict) or m.get("conductivity") is None]
    if miss:
        raise ValueError(
            "%smaterial %s gives no conductivity while another material"
            " does: give conductivity for every material (a missing"
            " conductivity has no safe default)" % (pre, ", ".join(miss)))
    for k, m in materials.items():
        nm = m.get("name", k)
        raw = m["conductivity"]
        thermal_values(raw, nm, "conductivity")          # refuses
        m["conductivity"] = [float(x) for x in (
            raw if isinstance(raw, (list, tuple, np.ndarray)) else [raw])]
    return True


def refuse_quoted_conductivity(path):
    """Refuse a quoted `conductivity` number in the `materials:` block of
    an SG yaml.

    The SG readers parse with the untyped libyaml loader, which cannot tell
    1.5 from "1.5".  This check composes only the `materials:` block of the
    file and reads the style of each scalar.

    In:  path str, the yaml file.
    Out: None.  Raises ValueError naming the material."""
    import yaml
    lines, take = [], False
    with open(path) as f:
        for ln in f:
            if ln[:1] not in (" ", "\t", "-", "#", "\n", "\r") and ln.strip():
                take = ln.split(":")[0].strip() == "materials"
            if take:
                lines.append(ln)
    if not lines:
        return
    try:
        root = yaml.compose("".join(lines))
    except yaml.YAMLError:
        return                                   # the reader reports it
    if root is None or not isinstance(root, yaml.MappingNode):
        return
    mats = [v for k, v in root.value if k.value == "materials"]
    if not mats:
        return
    node = mats[0]
    if isinstance(node, yaml.SequenceNode):
        entries = [(i + 1, m) for i, m in enumerate(node.value)]
    elif isinstance(node, yaml.MappingNode):
        entries = [(k.value, m) for k, m in node.value]
    else:
        return
    for mid, m in entries:
        if not isinstance(m, yaml.MappingNode):
            continue
        name = mid
        cond = None
        for k, v in m.value:
            if k.value == "name" and isinstance(v, yaml.ScalarNode):
                name = v.value
            elif k.value == "conductivity":
                cond = v
        if cond is None:
            continue
        scal = (cond.value if isinstance(cond, yaml.SequenceNode)
                else [cond])
        if any(isinstance(s, yaml.ScalarNode) and s.style in ("'", '"')
               for s in scal):
            raise ValueError(
                "%s: material %s: conductivity is quoted, give numbers"
                % (path, name))


def element_conductivity(sc, material_param=None, angles=None,
                         elem_rotation=None):
    """The per-element conductivity in the SG axes, (E, 3, 3) or None.

    The ply angle rule of the stiffness (sg_materials.ply_angles_used),
    the same material-to-element gather and the same element frames, the
    ply angle first and then the frame.

    In:  sc dict with sc["mat_id"] 1-BASED and material blocks with the
         optional key `conductivity`, material_param and angles as
         sg_materials.build_material_C, elem_rotation (E, 9) in the
         solver's order or None.
    Out: (E, 3, 3) float ndarray, or None when no material gives
         `conductivity`.  Raises ValueError when only some do."""
    mats = sc["materials"]
    if not conductivity_requested(mats):
        return None
    mids = sorted(mats)
    miss = [str(mats[m].get("name", m)) for m in mids
            if mats[m].get("conductivity") is None]
    if miss:
        raise ValueError(
            "material %s gives no conductivity while another material"
            " does: give conductivity for every material" % ", ".join(miss))
    from .sg_materials import ply_angles_used
    ang, _ = ply_angles_used(sc, material_param, angles)
    K_m = {m: rotate_tensor(
        sym_tensor(thermal_values(mats[m]["conductivity"],
                                  mats[m].get("name", m), "conductivity"),
                   "conductivity"), ang[m]) for m in mids}
    ids = np.asarray(sc["mat_id"], int)
    table = np.stack([K_m[m] for m in mids])
    pos = np.searchsorted(np.asarray(mids), ids)
    K_e = table[pos]
    if elem_rotation is None:
        return K_e
    M = np.asarray(elem_rotation, float).reshape(K_e.shape[0], 3, 3)
    return np.einsum("eki,ekl,elj->eij", M, K_e, M)


# --------------------------------------------------------- conduction solve
def _element_blocks(x_end, dphi_dxi_qnp, W_q, K_ess):
    """The element blocks of the conduction problem, in slabs.

    In:  x_end (E, N, d), dphi_dxi_qnp (Q, N, p), W_q (Q,), K_ess (E, 3, 3).
    Out: Ke (E, N, N) = int G^T K G dV, Dhg_e (E, N, 3) = int G^T K dV,
         Dgg (3, 3) = sum int K dV."""
    x = np.asarray(x_end, float)
    dp = np.asarray(dphi_dxi_qnp, float)
    W = np.asarray(W_q, float)
    K = np.asarray(K_ess, float)
    E, N, d = x.shape
    Q = dp.shape[0]
    Ke = np.empty((E, N, N))
    Dhg_e = np.empty((E, N, 3))
    Dgg = np.zeros((3, 3))
    chunk = max(1, int(_SLAB_BYTES / (8.0 * Q * N * (12 + N))))
    for a in range(0, E, chunk):
        b = min(E, a + chunk)
        xs, Ks = x[a:b], K[a:b]
        # the Jacobian and the gradients as the elastic kernel builds them
        J = np.einsum("end,qnp->eqdp", xs, dp)
        if d > 1:
            G = np.linalg.inv(J)
            det = np.abs(np.linalg.det(J))
        else:
            G = 1.0 / J
            det = np.abs(J[..., 0, 0])
        dx = np.einsum("eqpd,qnp->eqnd", G, dp)
        g = np.zeros(dx.shape[:3] + (3,))
        g[..., 3 - d:] = dx                    # the last slots of (y1 y2 y3)
        wq = det * W[None, :]
        gK = np.einsum("eqni,eij->eqnj", g, Ks)
        Ke[a:b] = np.einsum("eqnj,eqmj,eq->enm", gK, g, wq)
        Dhg_e[a:b] = np.einsum("eqnj,eq->enj", gK, wq)
        Dgg += np.einsum("eq,eij->ij", wq, Ks)
    return Ke, Dhg_e, Dgg


def conduction_homo(x_end, dphi_dxi_qnp, W_q, K_ess, periodic_cells,
                    n_nodes, omega, n_sg, bdofs=None, batches=None):
    """The effective thermal conductivity of an SG (Liu, Peng and Yu 2021).

    In:  x_end (E, N, n_sg), dphi_dxi_qnp (Q, N, p), W_q (Q,) -- the tables
         of the elastic solve (fe_tables, mesh_to_jax), K_ess (E, 3, 3)
         per-element conductivity in the SG axes (global element order),
         periodic_cells (E, N) reduced node connectivity of the elastic
         solve, n_nodes int number of reduced nodes, omega float the SG
         measure of the elastic solve, n_sg int SG dimension,
         bdofs (n_b,) reduced NODE ids held at w = 0 (the aperiodic mode)
         or None (the first reduced node is pinned, as in the elastic
         solve), batches -- a mixed SG: the list of element batches
         (sg_mixed.build_batches with periodic_cells attached), each
         taking its elements of K_ess by its `idx`; x_end, dphi_dxi_qnp,
         W_q and periodic_cells are then not read.
    Out: {"k_eff": (3, 3), "V0": (n_nodes, 3), "time": float seconds}."""
    from .sg_assembly import _sparse_direct_solve, assemble_pinned_csr
    t0 = time.perf_counter()
    del n_sg                         # the SG dimension is that of x_end
    K_ess = np.asarray(K_ess, float)
    if batches is None:
        parts = [(x_end, dphi_dxi_qnp, W_q, K_ess, periodic_cells)]
    else:
        parts = [(b["x_end"], b["dphi_dxi_qnp"], b["W_q"],
                  K_ess[np.asarray(b["idx"])], b["periodic_cells"])
                 for b in batches]
    n_nodes = int(n_nodes)
    nb = None if bdofs is None else np.asarray(bdofs, np.int64)
    A, Dhg, Dgg = None, np.zeros((n_nodes, 3)), np.zeros((3, 3))
    pin = None
    for x_b, dp_b, W_b, K_b, pc_b in parts:
        Ke, Dhg_e, Dgg_b = _element_blocks(x_b, dp_b, W_b, K_b)
        pc = np.asarray(pc_b, np.int64)
        A_b, pin = assemble_pinned_csr(Ke, pc, n_nodes, bdofs=nb, sym=True,
                                       ndof=1)
        A = A_b if A is None else A + A_b
        flat = pc.ravel()
        for k in range(3):
            Dhg[:, k] += np.bincount(flat, weights=Dhg_e[..., k].ravel(),
                                     minlength=n_nodes)
        Dgg += Dgg_b
    RHS = -Dhg.copy()
    RHS[pin] = 0.0                   # w = 0 on the pinned nodes
    V0 = np.asarray(_sparse_direct_solve(A.tocsr(), RHS, sym=True),
                    float).reshape(n_nodes, 3)
    k_eff = (Dgg + V0.T @ Dhg) / float(omega)
    return {"k_eff": k_eff, "V0": V0, "time": time.perf_counter() - t0}
