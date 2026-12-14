"""sg_failure.py -- initial failure of one SG: failure index and strength ratio from the dehomogenized stresses.

yaml_path:   SG input (msg: solid) with a strength block in each material and a failure block (str)
homo:        msg_homo result of the same yaml, None runs msg_homo (dict)
stress:      stress in the material axes, order 11 22 33 23 13 12 (..., 6)
strain:      strain in the material axes, engineering shear, order 11 22 33 23 13 12 (..., 6)
values:      stress or strain in the material axes, whichever the criterion reads (..., 6)
strength:    strength constants of one material, positive numbers (dict): isotropic Xt Xc S, anisotropic
             Xt Yt Zt Xc Yc Zc S23 S13 S12, stresses for the stress criteria, strains for the strain criteria
criterion:   criterion name, one of CRITERIA (str)
"""
import os

import numpy as np
import yaml

from opensg.sg_dehom import msg_dehom, read_dehom, read_load_table
from opensg.sg_homo import msg_homo
from opensg.sg_utilities import elem_rotation_from_yaml, read_sg

# SwiftComp 2.1 manual sec. 10 (pp. 40-41) and SwiftComp source Recovery.f03 StrengthRatio (lines 638-1048).
# Isotropic materials: max principal stress, max principal strain, max shear stress (Tresca), max shear strain, Mises.
# Other materials: max stress, max strain, Tsai-Hill, Tsai-Wu, Hashin. True = the criterion reads the strain.
CRITERIA = {"max_principal_stress": False, "max_principal_strain": True, "max_shear_stress": False,
            "max_shear_strain": True, "mises": False,
            "max_stress": False, "max_strain": True, "tsai_hill": False, "tsai_wu": False, "hashin": False}
ISOTROPIC = ("max_principal_stress", "max_principal_strain", "max_shear_stress", "max_shear_strain", "mises")
NORMAL = ("Xt", "Yt", "Zt", "Xc", "Yc", "Zc")
SHEAR = ("S23", "S13", "S12")


# ---- criteria at one point: failure index and strength ratio, SwiftComp's formulas

def _ratio_linear(fi):
    """Strength ratio of a criterion linear in the load: 1 / FI, infinite at FI = 0 (Recovery.f03 749)."""
    with np.errstate(divide="ignore"):
        return np.where(fi > 0.0, 1.0 / np.where(fi > 0.0, fi, 1.0), np.inf)


def _ratio_quadratic(a, b):
    """Strength ratio R of a criterion a R^2 + b R = 1: the positive root, infinite when there is none
    (Recovery.f03 929-944 Tsai-Wu, 1012-1022 Hashin compressive matrix)."""
    disc = b * b + 4.0 * a
    safe_a = np.where(np.abs(a) > 0.0, a, 1.0)
    root = np.where(disc > 0.0, (np.sqrt(np.where(disc > 0.0, disc, 0.0)) - b) / (2.0 * safe_a), np.inf)
    root = np.where(root < 0.0, np.inf, root)
    with np.errstate(divide="ignore"):
        lin = np.where(b > 0.0, 1.0 / np.where(b > 0.0, b, 1.0), np.inf)
    return np.where(np.abs(a) > 0.0, root, lin)


def _principal(values, engineering):
    """Principal values (..., 3) of the symmetric tensor of values, half the shear when engineering."""
    h = 0.5 if engineering else 1.0
    v = np.asarray(values, float)
    t = np.stack([np.stack([v[..., 0], h * v[..., 5], h * v[..., 4]], -1),
                  np.stack([h * v[..., 5], v[..., 1], h * v[..., 3]], -1),
                  np.stack([h * v[..., 4], h * v[..., 3], v[..., 2]], -1)], -2)
    return np.linalg.eigvalsh(t)


def failure_index(values, strength, criterion):
    """In:  values (..., 6), strength, criterion.
    Out: fi (...) failure index, sr (...) strength ratio (load factor at first failure, inf when the load never
         fails the point), mode (...) Hashin failure mode or None.
    The formulas are those of SwiftComp, Recovery.f03 StrengthRatio, with the strengths of manual sec. 10."""
    if criterion not in CRITERIA:
        raise ValueError("unknown failure criterion %r: use one of %s" % (criterion, ", ".join(CRITERIA)))
    v = np.asarray(values, float)
    s = {k: float(x) for k, x in strength.items()}
    need = (("Xt", "Xc") if criterion in ("max_principal_stress", "max_principal_strain") else
            ("S",) if criterion in ("max_shear_stress", "max_shear_strain") else
            ("Xt",) if criterion == "mises" else
            NORMAL + SHEAR if criterion in ("max_stress", "max_strain", "tsai_wu") else
            ("Xt", "Yt", "Zt") + SHEAR if criterion == "tsai_hill" else
            ("Xt", "Yt", "Xc", "Yc", "S23", "S12"))
    missing = [k for k in need if k not in s]
    if missing:
        raise ValueError("criterion %s needs the strengths %s, missing %s" % (criterion, " ".join(need),
                                                                               " ".join(missing)))
    mode = None
    if criterion in ("max_principal_stress", "max_principal_strain"):          # Recovery.f03 711-752
        p = _principal(v, criterion.endswith("strain"))
        hi, lo = p[..., 2], p[..., 0]
        fi = np.where(hi > 0.0, np.where(lo > 0.0, hi / s["Xt"], np.maximum(hi / s["Xt"], np.abs(lo) / s["Xc"])),
                      np.abs(lo) / s["Xc"])
        sr = _ratio_linear(fi)
    elif criterion in ("max_shear_stress", "max_shear_strain"):                # Recovery.f03 755-794
        p = _principal(v, criterion.endswith("strain"))
        fi = (p[..., 2] - p[..., 0]) * (1.0 if criterion.endswith("strain") else 0.5) / s["S"]
        sr = _ratio_linear(fi)
    elif criterion == "mises":                                                 # Recovery.f03 797-812
        fi = np.sqrt(0.5 * ((v[..., 0] - v[..., 1]) ** 2 + (v[..., 1] - v[..., 2]) ** 2 + (v[..., 2] - v[..., 0]) ** 2
                            + 6.0 * (v[..., 3] ** 2 + v[..., 4] ** 2 + v[..., 5] ** 2))) / s["Xt"]
        sr = _ratio_linear(fi)
    elif criterion in ("max_stress", "max_strain"):                            # Recovery.f03 816-845
        t = np.array([s[k] for k in NORMAL[:3]])
        c = np.array([s[k] for k in NORMAL[3:]])
        normal = np.where(v[..., :3] > 0.0, v[..., :3] / t, np.abs(v[..., :3]) / c)
        shear = np.abs(v[..., 3:]) / np.array([s[k] for k in SHEAR])
        fi = np.concatenate([normal, shear], -1).max(-1)
        sr = _ratio_linear(fi)
    elif criterion == "tsai_hill":                                             # Recovery.f03 878-899
        X, Y, Z = 1.0 / s["Xt"], 1.0 / s["Yt"], 1.0 / s["Zt"]
        F, G, H = 0.5 * (Y * Y + Z * Z - X * X), 0.5 * (Z * Z + X * X - Y * Y), 0.5 * (X * X + Y * Y - Z * Z)
        fi = (H * (v[..., 0] - v[..., 1]) ** 2 + F * (v[..., 1] - v[..., 2]) ** 2 + G * (v[..., 2] - v[..., 0]) ** 2
              + (v[..., 3] / s["S23"]) ** 2 + (v[..., 4] / s["S13"]) ** 2 + (v[..., 5] / s["S12"]) ** 2)
        pos = fi > 0.0
        sr = np.where(pos, 1.0 / np.sqrt(np.where(pos, fi, 1.0)), np.inf)
        fi = np.where(pos, fi, 0.0)
    elif criterion == "tsai_wu":                                               # Recovery.f03 904-947
        Xt, Yt, Zt, Xc, Yc, Zc = (1.0 / s[k] for k in NORMAL)
        F1, F2, F3 = Xt - Xc, Yt - Yc, Zt - Zc
        F11, F22, F33 = Xt * Xc, Yt * Yc, Zt * Zc
        F12, F23, F13 = F33 - F11 - F22, F11 - F22 - F33, F22 - F11 - F33
        b = F1 * v[..., 0] + F2 * v[..., 1] + F3 * v[..., 2]
        a = (F11 * v[..., 0] ** 2 + F22 * v[..., 1] ** 2 + F33 * v[..., 2] ** 2
             + (v[..., 3] / s["S23"]) ** 2 + (v[..., 4] / s["S13"]) ** 2 + (v[..., 5] / s["S12"]) ** 2
             + F12 * v[..., 0] * v[..., 1] + F13 * v[..., 0] * v[..., 2] + F23 * v[..., 1] * v[..., 2])
        fi = np.maximum(a + b, 0.0)
        sr = _ratio_quadratic(a, b)
    else:                                                                      # hashin, Recovery.f03 952-1046
        Xt, Yt, Xc, Yc = (1.0 / s[k] for k in ("Xt", "Yt", "Xc", "Yc"))
        R, S = 1.0 / s["S23"], 1.0 / s["S12"]
        axial = (v[..., 5] ** 2 + v[..., 4] ** 2) * S * S
        tens_f = v[..., 0] >= 0.0
        fib = np.where(tens_f, (v[..., 0] * Xt) ** 2 + axial, np.abs(v[..., 0]) * Xc)
        fpos = fib > 0.0
        safe = np.where(fpos, fib, 1.0)
        fib_sr = np.where(fpos, np.where(tens_f, 1.0 / np.sqrt(safe), 1.0 / safe), np.inf)
        fib = np.where(fpos, fib, 0.0)
        s23 = v[..., 1] + v[..., 2]
        trans = (v[..., 3] ** 2 - v[..., 1] * v[..., 2]) * R * R
        tens_m = s23 >= 0.0
        mt = (s23 * Yt) ** 2 + trans + axial
        mt_pos = mt > 0.0
        mt_sr = np.where(mt_pos, 1.0 / np.sqrt(np.where(mt_pos, mt, 1.0)), np.inf)
        a = (s23 * R / 2.0) ** 2 + trans + axial
        b = ((R / Yc / 2.0) ** 2 - 1.0) * s23 * Yc
        mat = np.where(tens_m, np.where(mt_pos, mt, 0.0), np.maximum(a + b, 0.0))
        mat_sr = np.where(tens_m, mt_sr, _ratio_quadratic(a, b))
        fiber_first = fib_sr < mat_sr
        sr = np.where(fiber_first, fib_sr, mat_sr)
        fi = np.maximum(fib, mat)
        mode = np.where(fiber_first, np.where(tens_f, "tensile fiber", "compressive fiber"),
                        np.where(tens_m, "tensile matrix", "compressive matrix"))
    return fi, sr, mode


def strength_ratio(values, strength, criterion):
    """In:  values (..., 6), strength, criterion.  Out: sr (...), the factor on the load at first failure."""
    return failure_index(values, strength, criterion)[1]


# ---- material axes of every element

def _voigt_rotation(r):
    """In:  r (..., 3, 3) direction cosines.  Out: K (..., 6, 6), stress in the SG axes = K stress in the material
    axes, the same K as sg_utilities.rotate_C_with_matrix (C in the SG axes = K C K^T)."""
    r11, r12, r13 = r[..., 0, 0], r[..., 0, 1], r[..., 0, 2]
    r21, r22, r23 = r[..., 1, 0], r[..., 1, 1], r[..., 1, 2]
    r31, r32, r33 = r[..., 2, 0], r[..., 2, 1], r[..., 2, 2]
    rows = [[r11 ** 2, r12 ** 2, r13 ** 2, 2 * r12 * r13, 2 * r11 * r13, 2 * r11 * r12],
            [r21 ** 2, r22 ** 2, r23 ** 2, 2 * r22 * r23, 2 * r21 * r23, 2 * r21 * r22],
            [r31 ** 2, r32 ** 2, r33 ** 2, 2 * r32 * r33, 2 * r31 * r33, 2 * r31 * r32],
            [r21 * r31, r22 * r32, r23 * r33, r22 * r33 + r23 * r32, r21 * r33 + r23 * r31, r21 * r32 + r22 * r31],
            [r11 * r31, r12 * r32, r13 * r33, r12 * r33 + r13 * r32, r11 * r33 + r13 * r31, r11 * r32 + r12 * r31],
            [r11 * r21, r12 * r22, r13 * r23, r12 * r23 + r13 * r22, r11 * r23 + r13 * r21, r11 * r22 + r12 * r21]]
    return np.stack([np.stack(row, -1) for row in rows], -2)


def _ply_rotation(angle_deg):
    """In:  angle_deg (E,).  Out: (E, 3, 3) direction cosines of a ply turned by the angle about x3, the rotation of
    sg_utilities.rotate_C (its R equals _voigt_rotation of this matrix)."""
    t = np.deg2rad(np.asarray(angle_deg, float))
    c, s, z, o = np.cos(t), np.sin(t), np.zeros_like(t), np.ones_like(t)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def _top_block(yaml_path, key):
    """In:  yaml_path, key.  Out: the parsed top-level block `key:` of the yaml, None when it has none."""
    lines, inside = [], False
    with open(yaml_path) as f:
        for line in f:
            if line.startswith(key + ":"):
                inside = True
            elif inside and line.strip() and line[0] not in " \t#-":
                break
            if inside:
                lines.append(line)
    return yaml.safe_load("".join(lines))[key] if lines else None


def _materials(yaml_path):
    """In:  yaml_path.  Out: {material id: {name, isotropic, angle, strength, strain_limit, criterion}}, ids as read_sg
    numbers them (the keys of a mapping, 1, 2, ... down a list)."""
    raw = _top_block(yaml_path, "materials") or {}
    items = raw.items() if isinstance(raw, dict) else enumerate(raw, 1)
    out = {}
    for mid, m in items:
        m = m or {}
        el = m.get("elastic", m)
        iso = int(m["type"]) == 0 if "type" in m else not isinstance(el.get("E"), (list, tuple))
        out[int(mid)] = dict(name=str(m.get("name", mid)), isotropic=iso,
                             angle=float(m.get("angle", 0.0) or 0.0), strength=m.get("strength"),
                             strain_limit=m.get("strain_limit"), criterion=m.get("criterion"))
    return out


def element_frames(yaml_path, sg):
    """In:  yaml_path, sg (read_sg of it).  Out: T_ess (E, 6, 6) stress in the SG axes = T stress in the material
    axes of each element (element frame, then ply angle), mat_e (E,) material id of each element."""
    mats = _materials(yaml_path)
    n_elem = len(sg["mat_id"])
    if sg.get("orientation") is None and sorted(sg["materials"]) == list(range(1, n_elem + 1)) and \
            _top_block(yaml_path, "sections"):            # 1-D layup SG: one element per ply, ply angle about x3
        names = {m["name"]: k for k, m in mats.items()}
        plies = _top_block(yaml_path, "sections")
        mat_e = np.array([names[str(p["material"])] for p in plies], np.int64)
        return _voigt_rotation(_ply_rotation([float(p.get("angle", 0.0)) for p in plies])), mat_e
    mat_e = np.asarray(sg["mat_id"], np.int64)
    T = _voigt_rotation(_ply_rotation([mats[int(m)]["angle"] for m in mat_e]))
    if sg.get("orientation") is not None:
        R = np.asarray(elem_rotation_from_yaml(sg["orientation"]), float).reshape(-1, 3, 3)
        T = _voigt_rotation(np.swapaxes(R, 1, 2)) @ T
    return T, mat_e


# ---- the pipeline

def _criteria(block, mats):
    """In:  failure block, materials.  Out: {material id: criterion}; the block gives one name for every material or
    a mapping {material name or id: name}, a criterion key in a material overrides it."""
    c = block.get("criterion")
    out = {}
    for mid, m in mats.items():
        name = m["criterion"] or (c.get(m["name"], c.get(mid)) if isinstance(c, dict) else c)
        if name is None:
            raise ValueError("material %s has no failure criterion" % m["name"])
        name = str(name)
        if name not in CRITERIA:
            raise ValueError("material %s: unknown failure criterion %r, use one of %s"
                             % (m["name"], name, ", ".join(CRITERIA)))
        if (name in ISOTROPIC) != m["isotropic"]:
            raise ValueError("material %s: %s is a criterion for %s materials" % (
                m["name"], name, "isotropic" if name in ISOTROPIC else "orthotropic and anisotropic"))
        key = "strain_limit" if CRITERIA[name] else "strength"
        if not m[key]:
            raise ValueError("material %s: criterion %s needs a %s block" % (m["name"], name, key))
        out[mid] = name
    return out


def _cases(yaml_path, block):
    """In:  yaml_path, failure block.  Out: load cases of the block (cases, table as in the dehom block), else the
    cases of the dehom block."""
    cases = [dict(case=str(c["case"]), kind=str(c["kind"]), values=np.array([float(x) for x in c["values"]]))
             for c in block.get("cases") or []]
    if block.get("table"):
        cases += read_load_table(os.path.join(os.path.dirname(os.path.abspath(yaml_path)), str(block["table"])))
    return cases or read_dehom(yaml_path)


def _element_means(res, T_ess, n_elem):
    """In:  one msg_dehom result, T_ess, n_elem.  Out: strain_e, stress_e (E, 6) volume means in the material axes."""
    e, w = np.asarray(res["element"]), np.asarray(res["weight"])
    vol = np.bincount(e, w, n_elem)
    means = []
    for f in (res["strain"], res["stress"]):
        f = np.asarray(f)
        means.append(np.stack([np.bincount(e, w * f[:, k], n_elem) for k in range(6)], -1) / vol[:, None])
    strain_e = np.einsum("eji,ej->ei", T_ess, means[0])
    stress_e = np.linalg.solve(T_ess, means[1][..., None])[..., 0]
    return strain_e, stress_e


def _evaluate(strain, stress, mat, crit, mats):
    """In:  strain, stress (N, 6) material axes, mat (N,) material id, crit, mats.  Out: fi, sr, mode (N,)."""
    fi, sr = np.zeros(len(mat)), np.full(len(mat), np.inf)
    mode = np.full(len(mat), "", dtype=object)
    for mid, name in crit.items():
        sel = mat == mid
        if not sel.any():
            continue
        src = strain if CRITERIA[name] else stress
        f, r, m = failure_index(src[sel], mats[mid]["strain_limit" if CRITERIA[name] else "strength"], name)
        fi[sel], sr[sel] = f, r
        if m is not None:
            mode[sel] = m
    return fi, sr, mode


def msg_failure(yaml_path, homo=None):
    """In:  yaml_path, homo (msg_homo result of this yaml, None runs msg_homo)
    Out: {criterion {material id: name},
          cases: per load case {case, kind, element: {fi, sr, mode} (E,) on the element volume means of the material
                 axes stress or strain (SwiftComp FI, characteristic length 0), point: {fi, sr, mode} (P,) at the
                 Gauss points of msg_dehom, critical: {element (1-based), fi, sr, mode} of the smallest strength
                 ratio},
          strengths (H, 2) the load at first failure along each macro direction, positive and negative
                 (SwiftComp F), with modes (H, 2), when the failure block names `strengths: force | strain`,
          envelope (P, 2) when the failure block gives `envelope: {kind, directions [i, j]}` (SwiftComp FE)}"""
    block = _top_block(yaml_path, "failure")
    if not block:
        raise ValueError("%s has no failure block" % yaml_path)
    unknown = set(block) - {"criterion", "cases", "table", "strengths", "envelope"}
    if unknown:
        raise ValueError("the failure block has the keys criterion, cases, table, strengths, envelope, it gives %s"
                         % ", ".join(sorted(unknown)))
    sg = read_sg(yaml_path)
    if sg["msg"] != "solid":
        raise ValueError("msg_failure reads msg: solid SGs (the shell wall recovery is not in it yet)")
    mats = _materials(yaml_path)
    crit = _criteria(block, mats)
    T_ess, mat_e = element_frames(yaml_path, sg)
    n_elem = len(mat_e)
    homo = msg_homo(yaml_path) if homo is None else homo
    cases = _cases(yaml_path, block)
    out = dict(criterion=crit, cases=[])
    for case, res in zip(cases, msg_dehom(yaml_path, homo, cases) if cases else []):
        strain_e, stress_e = _element_means(res, T_ess, n_elem)
        fi, sr, mode = _evaluate(strain_e, stress_e, mat_e, crit, mats)
        e = np.asarray(res["element"])
        Tp = T_ess[e]
        strain_p = np.einsum("pji,pj->pi", Tp, np.asarray(res["strain"]))
        stress_p = np.linalg.solve(Tp, np.asarray(res["stress"])[..., None])[..., 0]
        fi_p, sr_p, mode_p = _evaluate(strain_p, stress_p, mat_e[e], crit, mats)
        k = int(np.argmin(sr))
        out["cases"].append(dict(case=case["case"], kind=case["kind"], element=dict(fi=fi, sr=sr, mode=mode),
                                 point=dict(fi=fi_p, sr=sr_p, mode=mode_p),
                                 critical=dict(element=k + 1, fi=float(fi[k]), sr=float(sr[k]), mode=mode[k])))
    want_str, want_env = block.get("strengths"), block.get("envelope")
    if not (want_str or want_env):
        return out
    H = np.asarray(homo["const_law"]).shape[0] if int(sg["header"].get("n_model", 3)) != 2 else 6
    unit = {}

    def per_unit(kind):
        """Element means of the material axes fields under the H unit loads of this kind, (H, E, 6) twice."""
        if kind not in unit:
            if kind not in ("force", "strain"):
                raise ValueError("failure: the load kind is force or strain, got %r" % kind)
            cs = [dict(case="u%d" % (h + 1), kind=kind, values=np.eye(H)[h]) for h in range(H)]
            m = [_element_means(r, T_ess, n_elem) for r in msg_dehom(yaml_path, homo, cs)]
            unit[kind] = (np.stack([a for a, _ in m]), np.stack([b for _, b in m]))
        return unit[kind]

    def sr_min(kind, load):
        """Smallest strength ratio over the elements at +load and at -load, with the mode of each."""
        U_e, S_e = per_unit(kind)
        eps, sig = np.einsum("h,hek->ek", load, U_e), np.einsum("h,hek->ek", load, S_e)
        res = []
        for sgn in (1.0, -1.0):
            _, sr, mode = _evaluate(sgn * eps, sgn * sig, mat_e, crit, mats)
            k = int(np.argmin(sr))
            res.append((float(sr[k]), mode[k]))
        return res

    if want_str:
        rows = [sr_min(str(want_str), np.eye(H)[h]) for h in range(H)]
        out["strengths"] = np.array([[r[0][0], r[1][0]] for r in rows])
        out["strength_modes"] = [[r[0][1], r[1][1]] for r in rows]
    if want_env:
        kind = str(want_env.get("kind", "force"))
        i, j = (int(d) - 1 for d in want_env["directions"])
        out["envelope"] = failure_envelope(lambda load: sr_min(kind, load), H, i, j)
    return out


def failure_envelope(sr_min, H, i, j):
    """In:  sr_min(load (H,)) -> [(sr at +load, mode), (sr at -load, mode)], H, directions i, j (0-based).
    Out: points (P, 2) in the (i, j) load plane, built as SwiftComp builds them (Problem.f03 846-1000): the four
    intercepts X, X', Y, Y', then 8 sectors of 4 to 8 rays, each ray giving its failure point at +ray and -ray."""
    def load(x, y):
        v = np.zeros(H)
        v[i] += x
        v[j] += y
        return v
    (Xt, _), (Xc, _) = sr_min(load(1.0, 0.0))
    (Yt, _), (Yc, _) = sr_min(load(0.0, 1.0))
    Xc, Yc = -Xc, -Yc
    pts = [(Xt, 0.0), (Xc, 0.0), (0.0, Yt), (0.0, Yc)]
    smallest = min(Xt, abs(Xc), Yt, abs(Yc)) - np.finfo(float).eps
    for fixed, var, flip in ((Xt, Yt, False), (Xt, Yc, False), (Xc, Yc, False), (Xc, Yt, False),
                             (Yt, Xt, True), (Yc, Xt, True), (Yc, Xc, True), (Yt, Xc, True)):
        n = min(int(abs(var) / smallest) * 4, 8)
        for k in range(1, n + 1):
            v = k * var / n
            mag = 1.0 / np.sqrt(fixed * fixed + v * v)
            x, y = (v * mag, fixed * mag) if flip else (fixed * mag, v * mag)
            (sp, _), (sn, _) = sr_min(load(x, y))
            pts += [(x * sp, y * sp), (-x * sn, -y * sn)]
    return np.array(pts)
