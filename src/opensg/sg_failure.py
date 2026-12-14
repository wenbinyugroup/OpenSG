"""sg_failure.py -- initial failure of one SG: failure index and strength ratio from the dehomogenized stresses.

yaml_path:   SG input (msg: solid) with a strength block in each material and a failure block (str)
homo:        msg_homo result of the same yaml, None runs msg_homo (Result or dict)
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

from opensg.sg_constitutive import ply_rotation as _ply_rotation, voigt_rotation as _voigt_rotation
from opensg.sg_dehom import _model, msg_dehom, read_dehom, read_load_table
from opensg.sg_errors import InputError
from opensg.sg_homo import msg_homo
from opensg.sg_utilities import elem_rotation_from_yaml, read_sg

# SwiftComp 2.1 manual sec. 10 (pp. 40-41) and SwiftComp source Recovery.f03 StrengthRatio (lines 638-1048).
# True = the criterion reads the strain. The first five are for isotropic materials.
CRITERIA = {"max_principal_stress": False, "max_principal_strain": True, "max_shear_stress": False,
            "max_shear_strain": True, "mises": False,
            "max_stress": False, "max_strain": True, "tsai_hill": False, "tsai_wu": False, "hashin": False}
ISOTROPIC = ("max_principal_stress", "max_principal_strain", "max_shear_stress", "max_shear_strain", "mises")
NORMAL = ("Xt", "Yt", "Zt", "Xc", "Yc", "Zc")
SHEAR = ("S23", "S13", "S12")


# ---- criteria at one point: failure index and strength ratio, SwiftComp's formulas

def _ratio_linear(fi):
    """Strength ratio of a criterion linear in the load (Recovery.f03 749).

    Parameters
    ----------
    fi : ndarray, (...)
        Failure index.

    Returns
    -------
    ndarray, (...)
        1 / fi, inf where fi <= 0.
    """
    with np.errstate(divide="ignore"):
        return np.where(fi > 0.0, 1.0 / np.where(fi > 0.0, fi, 1.0), np.inf)


def _ratio_quadratic(a, b):
    """Strength ratio R of a criterion a R^2 + b R = 1 (Recovery.f03 929-944, 1012-1022).

    Parameters
    ----------
    a, b : ndarray, (...)
        Quadratic and linear coefficients.

    Returns
    -------
    ndarray, (...)
        The positive root, inf when there is none.
    """
    disc = b * b + 4.0 * a
    safe_a = np.where(np.abs(a) > 0.0, a, 1.0)
    root = np.where(disc > 0.0, (np.sqrt(np.where(disc > 0.0, disc, 0.0)) - b) / (2.0 * safe_a), np.inf)
    root = np.where(root < 0.0, np.inf, root)
    with np.errstate(divide="ignore"):
        lin = np.where(b > 0.0, 1.0 / np.where(b > 0.0, b, 1.0), np.inf)
    return np.where(np.abs(a) > 0.0, root, lin)


def _principal(values, engineering):
    """Principal values of the symmetric tensor of Voigt values.

    Parameters
    ----------
    values : ndarray, (..., 6)
        Order 11 22 33 23 13 12.
    engineering : bool
        Shear entries are engineering (halved in the tensor).

    Returns
    -------
    ndarray, (..., 3)
        Principal values, ascending.
    """
    half = 0.5 if engineering else 1.0
    v_k = np.asarray(values, float)
    T_ij = np.stack([np.stack([v_k[..., 0], half * v_k[..., 5], half * v_k[..., 4]], -1),
                     np.stack([half * v_k[..., 5], v_k[..., 1], half * v_k[..., 3]], -1),
                     np.stack([half * v_k[..., 4], half * v_k[..., 3], v_k[..., 2]], -1)], -2)
    return np.linalg.eigvalsh(T_ij)


def failure_index(values, strength, criterion):
    """Failure index, strength ratio and mode of SwiftComp's criteria (Recovery.f03 StrengthRatio).

    Parameters
    ----------
    values : ndarray, (..., 6)
        Stress or strain in the material axes.
    strength : dict
        Strength constants of the material.
    criterion : str
        One of CRITERIA.

    Returns
    -------
    fi : ndarray, (...)
        Failure index.
    sr : ndarray, (...)
        Strength ratio, the load factor at first failure, inf when the load never fails the point.
    mode : ndarray of str, (...), or None
        Hashin failure mode, None for the other criteria.

    Raises
    ------
    InputError
        For an unknown criterion or a missing strength.
    """
    if criterion not in CRITERIA:
        raise InputError("unknown failure criterion %r: use one of %s" % (criterion, ", ".join(CRITERIA)))
    v_k = np.asarray(values, float)
    s = {k: float(x) for k, x in strength.items()}
    need = (("Xt", "Xc") if criterion in ("max_principal_stress", "max_principal_strain") else
            ("S",) if criterion in ("max_shear_stress", "max_shear_strain") else
            ("Xt",) if criterion == "mises" else
            NORMAL + SHEAR if criterion in ("max_stress", "max_strain", "tsai_wu") else
            ("Xt", "Yt", "Zt") + SHEAR if criterion == "tsai_hill" else
            ("Xt", "Yt", "Xc", "Yc", "S23", "S12"))
    missing = [k for k in need if k not in s]
    if missing:
        raise InputError("criterion %s needs the strengths %s, missing %s" % (criterion, " ".join(need),
                                                                               " ".join(missing)))
    mode = None
    if criterion in ("max_principal_stress", "max_principal_strain"):          # Recovery.f03 711-752
        p_k = _principal(v_k, criterion.endswith("strain"))
        hi, lo = p_k[..., 2], p_k[..., 0]
        fi = np.where(hi > 0.0, np.where(lo > 0.0, hi / s["Xt"], np.maximum(hi / s["Xt"], np.abs(lo) / s["Xc"])),
                      np.abs(lo) / s["Xc"])
        sr = _ratio_linear(fi)
    elif criterion in ("max_shear_stress", "max_shear_strain"):                # Recovery.f03 755-794
        p_k = _principal(v_k, criterion.endswith("strain"))
        fi = (p_k[..., 2] - p_k[..., 0]) * (1.0 if criterion.endswith("strain") else 0.5) / s["S"]
        sr = _ratio_linear(fi)
    elif criterion == "mises":                                                 # Recovery.f03 797-812
        fi = np.sqrt(0.5 * ((v_k[..., 0] - v_k[..., 1]) ** 2 + (v_k[..., 1] - v_k[..., 2]) ** 2
                            + (v_k[..., 2] - v_k[..., 0]) ** 2
                            + 6.0 * (v_k[..., 3] ** 2 + v_k[..., 4] ** 2 + v_k[..., 5] ** 2))) / s["Xt"]
        sr = _ratio_linear(fi)
    elif criterion in ("max_stress", "max_strain"):                            # Recovery.f03 816-845
        t_k = np.array([s[k] for k in NORMAL[:3]])
        c_k = np.array([s[k] for k in NORMAL[3:]])
        normal = np.where(v_k[..., :3] > 0.0, v_k[..., :3] / t_k, np.abs(v_k[..., :3]) / c_k)
        shear = np.abs(v_k[..., 3:]) / np.array([s[k] for k in SHEAR])
        fi = np.concatenate([normal, shear], -1).max(-1)
        sr = _ratio_linear(fi)
    elif criterion == "tsai_hill":                                             # Recovery.f03 878-899
        X, Y, Z = 1.0 / s["Xt"], 1.0 / s["Yt"], 1.0 / s["Zt"]
        F, G, H = 0.5 * (Y * Y + Z * Z - X * X), 0.5 * (Z * Z + X * X - Y * Y), 0.5 * (X * X + Y * Y - Z * Z)
        fi = (H * (v_k[..., 0] - v_k[..., 1]) ** 2 + F * (v_k[..., 1] - v_k[..., 2]) ** 2
              + G * (v_k[..., 2] - v_k[..., 0]) ** 2
              + (v_k[..., 3] / s["S23"]) ** 2 + (v_k[..., 4] / s["S13"]) ** 2 + (v_k[..., 5] / s["S12"]) ** 2)
        pos = fi > 0.0
        sr = np.where(pos, 1.0 / np.sqrt(np.where(pos, fi, 1.0)), np.inf)
        fi = np.where(pos, fi, 0.0)
    elif criterion == "tsai_wu":                                               # Recovery.f03 904-947
        Xt, Yt, Zt, Xc, Yc, Zc = (1.0 / s[k] for k in NORMAL)
        F1, F2, F3 = Xt - Xc, Yt - Yc, Zt - Zc
        F11, F22, F33 = Xt * Xc, Yt * Yc, Zt * Zc
        F12, F23, F13 = F33 - F11 - F22, F11 - F22 - F33, F22 - F11 - F33
        b = F1 * v_k[..., 0] + F2 * v_k[..., 1] + F3 * v_k[..., 2]
        a = (F11 * v_k[..., 0] ** 2 + F22 * v_k[..., 1] ** 2 + F33 * v_k[..., 2] ** 2
             + (v_k[..., 3] / s["S23"]) ** 2 + (v_k[..., 4] / s["S13"]) ** 2 + (v_k[..., 5] / s["S12"]) ** 2
             + F12 * v_k[..., 0] * v_k[..., 1] + F13 * v_k[..., 0] * v_k[..., 2] + F23 * v_k[..., 1] * v_k[..., 2])
        fi = np.maximum(a + b, 0.0)
        sr = _ratio_quadratic(a, b)
    else:                                                                      # hashin, Recovery.f03 952-1046
        Xt, Yt, Xc, Yc = (1.0 / s[k] for k in ("Xt", "Yt", "Xc", "Yc"))
        R, S = 1.0 / s["S23"], 1.0 / s["S12"]
        axial = (v_k[..., 5] ** 2 + v_k[..., 4] ** 2) * S * S
        tens_f = v_k[..., 0] >= 0.0
        fib = np.where(tens_f, (v_k[..., 0] * Xt) ** 2 + axial, np.abs(v_k[..., 0]) * Xc)
        fpos = fib > 0.0
        safe = np.where(fpos, fib, 1.0)
        fib_sr = np.where(fpos, np.where(tens_f, 1.0 / np.sqrt(safe), 1.0 / safe), np.inf)
        fib = np.where(fpos, fib, 0.0)
        s23 = v_k[..., 1] + v_k[..., 2]
        trans = (v_k[..., 3] ** 2 - v_k[..., 1] * v_k[..., 2]) * R * R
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
    """Strength ratio of a criterion.

    Parameters
    ----------
    values : ndarray, (..., 6)
        Stress or strain in the material axes.
    strength : dict
        Strength constants.
    criterion : str
        One of CRITERIA.

    Returns
    -------
    ndarray, (...)
        The factor on the load at first failure.
    """
    return failure_index(values, strength, criterion)[1]


# ---- material axes of every element

def _top_block(yaml_path, key):
    """Parse one top-level block of a yaml alone.

    Parameters
    ----------
    yaml_path : str
        SG yaml.
    key : str
        Top-level key.

    Returns
    -------
    object or None
        The parsed block, None when the yaml has none.
    """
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
    """Failure inputs of every material of a yaml, numbered as read_sg numbers them.

    Parameters
    ----------
    yaml_path : str
        SG yaml.

    Returns
    -------
    dict
        {material id: {name, isotropic, angle, strength, strain_limit, criterion}}.
    """
    raw = _top_block(yaml_path, "materials") or {}
    items = raw.items() if isinstance(raw, dict) else enumerate(raw, 1)
    out = {}
    for mid, mat in items:
        mat = mat or {}
        elastic = mat.get("elastic", mat)
        iso = int(mat["type"]) == 0 if "type" in mat else not isinstance(elastic.get("E"), (list, tuple))
        out[int(mid)] = dict(name=str(mat.get("name", mid)), isotropic=iso,
                             angle=float(mat.get("angle", 0.0) or 0.0), strength=mat.get("strength"),
                             strain_limit=mat.get("strain_limit"), criterion=mat.get("criterion"))
    return out


def element_frames(yaml_path, sg):
    """Voigt rotation from the material axes to the SG axes of each element (element frame, then ply angle).

    Parameters
    ----------
    yaml_path : str
        SG yaml.
    sg : SG
        read_sg of it.

    Returns
    -------
    T_ess : ndarray, (E, 6, 6)
        Stress in the SG axes = T stress in the material axes.
    mat_e : ndarray of int, (E,)
        Material id of each element.
    """
    mats = _materials(yaml_path)
    n_elem = len(sg.mat_id)
    if sg.orientation is None and sorted(sg.materials) == list(range(1, n_elem + 1)) and \
            _top_block(yaml_path, "sections"):            # 1-D layup SG: one element per ply, ply angle about x3
        names = {m["name"]: k for k, m in mats.items()}
        plies = _top_block(yaml_path, "sections")
        mat_e = np.array([names[str(p["material"])] for p in plies], np.int64)
        return _voigt_rotation(_ply_rotation([float(p.get("angle", 0.0)) for p in plies])), mat_e
    mat_e = np.asarray(sg.mat_id, np.int64)
    T_ess = _voigt_rotation(_ply_rotation([mats[int(m)]["angle"] for m in mat_e]))
    if sg.orientation is not None:
        R_eij = np.asarray(elem_rotation_from_yaml(sg.orientation), float).reshape(-1, 3, 3)
        T_ess = _voigt_rotation(np.swapaxes(R_eij, 1, 2)) @ T_ess
    return T_ess, mat_e


# ---- the pipeline

def _criteria(block, mats):
    """Criterion of every material: the block names one for all or a mapping, a material's own key overrides it.

    Parameters
    ----------
    block : dict
        Failure block.
    mats : dict
        Result of _materials.

    Returns
    -------
    dict
        {material id: criterion name}.

    Raises
    ------
    InputError
        For a missing or unknown criterion, a criterion of the wrong material class, or a missing strength block.
    """
    crit_in = block.get("criterion")
    out = {}
    for mid, mat in mats.items():
        name = mat["criterion"] or (crit_in.get(mat["name"], crit_in.get(mid)) if isinstance(crit_in, dict)
                                    else crit_in)
        if name is None:
            raise InputError("material %s has no failure criterion" % mat["name"])
        name = str(name)
        if name not in CRITERIA:
            raise InputError("material %s: unknown failure criterion %r, use one of %s"
                             % (mat["name"], name, ", ".join(CRITERIA)))
        if (name in ISOTROPIC) != mat["isotropic"]:
            raise InputError("material %s: %s is a criterion for %s materials" % (
                mat["name"], name, "isotropic" if name in ISOTROPIC else "orthotropic and anisotropic"))
        key = "strain_limit" if CRITERIA[name] else "strength"
        if not mat[key]:
            raise InputError("material %s: criterion %s needs a %s block" % (mat["name"], name, key))
        out[mid] = name
    return out


def _cases(yaml_path, block):
    """Load cases of the failure block (kind, cases, loads), else those of the dehom block.

    Parameters
    ----------
    yaml_path : str
        SG yaml.
    block : dict
        Failure block.

    Returns
    -------
    list of dict
        Load cases.
    """
    kind = block.get("kind")
    cases = [dict(case=str(c.get("case", i + 1)), kind=str(c.get("kind", kind)),
                  values=np.array([float(x) for x in c["values"]]))
             for i, c in enumerate(block.get("cases") or [])]
    if block.get("loads"):
        if kind is None:
            raise InputError("the failure block names a load file: give its kind (kind: strain or kind: force)")
        cases += read_load_table(os.path.join(os.path.dirname(os.path.abspath(yaml_path)), str(block["loads"])),
                                 kind, *_model(yaml_path))
    return cases or read_dehom(yaml_path)


def _element_means(res, T_ess, n_elem):
    """Volume means of the strain and stress of each element, in the material axes.

    Parameters
    ----------
    res : dict
        One msg_dehom result (element, weight, strain, stress).
    T_ess : ndarray, (E, 6, 6)
        Result of element_frames.
    n_elem : int
        Number of elements E.

    Returns
    -------
    strain_ei : ndarray, (E, 6)
        Mean strain.
    stress_ei : ndarray, (E, 6)
        Mean stress.
    """
    elem_p, w_p = np.asarray(res["element"]), np.asarray(res["weight"])
    vol_e = np.bincount(elem_p, w_p, n_elem)
    means = []
    for field in (res["strain"], res["stress"]):
        field_pi = np.asarray(field)
        means.append(np.stack([np.bincount(elem_p, w_p * field_pi[:, k], n_elem) for k in range(6)], -1)
                     / vol_e[:, None])
    strain_ei = np.einsum("eji,ej->ei", T_ess, means[0])
    stress_ei = np.linalg.solve(T_ess, means[1][..., None])[..., 0]
    return strain_ei, stress_ei


def _evaluate(strain, stress, mat, crit, mats):
    """Failure index, strength ratio and mode at N points of known material.

    Parameters
    ----------
    strain, stress : ndarray, (N, 6)
        In the material axes.
    mat : ndarray of int, (N,)
        Material id.
    crit : dict
        Result of _criteria.
    mats : dict
        Result of _materials.

    Returns
    -------
    fi_n : ndarray, (N,)
    sr_n : ndarray, (N,)
    mode_n : ndarray of object, (N,)
        Hashin mode, "" for the other criteria.
    """
    fi_n, sr_n = np.zeros(len(mat)), np.full(len(mat), np.inf)
    mode_n = np.full(len(mat), "", dtype=object)
    for mid, name in crit.items():
        sel = mat == mid
        if not sel.any():
            continue
        src = strain if CRITERIA[name] else stress
        fi, sr, mode = failure_index(src[sel], mats[mid]["strain_limit" if CRITERIA[name] else "strength"], name)
        fi_n[sel], sr_n[sel] = fi, sr
        if mode is not None:
            mode_n[sel] = mode
    return fi_n, sr_n, mode_n


def msg_failure(yaml_path, homo=None):
    """Initial failure of an msg: solid SG for its load cases, and optionally its strengths and failure envelope.

    Parameters
    ----------
    yaml_path : str
        SG yaml with a failure block.
    homo : dict or None
        msg_homo result of this yaml, None runs msg_homo.

    Returns
    -------
    dict
        criterion : dict {material id: name}.
        cases : list of dict, per load case {case, kind, element: {fi, sr, mode} (E,) on the element volume means
        (SwiftComp FI, characteristic length 0), point: {fi, sr, mode} (P,) at the Gauss points, critical:
        {element (1-based), fi, sr, mode} of the smallest strength ratio}.
        strengths : ndarray (H, 2), the load at first failure along each macro direction, positive and negative
        (SwiftComp F), with strength_modes (H, 2), when the block names strengths: force | strain.
        envelope : ndarray (P, 2), when the block gives envelope: {kind, directions [i, j]} (SwiftComp FE).

    Raises
    ------
    InputError
        For a missing or wrong failure block, a non-solid SG, or a wrong load kind.
    """
    block = _top_block(yaml_path, "failure")
    if not block:
        raise InputError("%s has no failure block" % yaml_path)
    unknown = set(block) - {"criterion", "cases", "kind", "loads", "strengths", "envelope"}
    if unknown:
        raise InputError("the failure block has the keys criterion, cases, kind, loads, strengths, envelope, it gives %s"
                         % ", ".join(sorted(unknown)))
    sg = read_sg(yaml_path)
    if sg.msg != "solid":
        raise InputError("msg_failure reads msg: solid SGs (the shell wall recovery is not in it yet)")
    mats = _materials(yaml_path)
    crit = _criteria(block, mats)
    T_ess, mat_e = element_frames(yaml_path, sg)
    n_elem = len(mat_e)
    homo = msg_homo(yaml_path) if homo is None else homo
    cases = _cases(yaml_path, block)
    out = dict(criterion=crit, cases=[])
    for case, res in zip(cases, msg_dehom(yaml_path, homo, cases) if cases else []):
        strain_ei, stress_ei = _element_means(res, T_ess, n_elem)
        fi_e, sr_e, mode_e = _evaluate(strain_ei, stress_ei, mat_e, crit, mats)
        elem_p = np.asarray(res["element"])
        T_pss = T_ess[elem_p]
        strain_pi = np.einsum("pji,pj->pi", T_pss, np.asarray(res["strain"]))
        stress_pi = np.linalg.solve(T_pss, np.asarray(res["stress"])[..., None])[..., 0]
        fi_p, sr_p, mode_p = _evaluate(strain_pi, stress_pi, mat_e[elem_p], crit, mats)
        k = int(np.argmin(sr_e))
        out["cases"].append(dict(case=case["case"], kind=case["kind"], element=dict(fi=fi_e, sr=sr_e, mode=mode_e),
                                 point=dict(fi=fi_p, sr=sr_p, mode=mode_p),
                                 critical=dict(element=k + 1, fi=float(fi_e[k]), sr=float(sr_e[k]), mode=mode_e[k])))
    want_str, want_env = block.get("strengths"), block.get("envelope")
    if not (want_str or want_env):
        return out
    H = np.asarray(homo["const_law"]).shape[0] if int(3 if sg.n_model is None else sg.n_model) != 2 else 6
    unit = {}

    def per_unit(kind):
        """Element means in the material axes under the H unit loads of one kind.

        Parameters
        ----------
        kind : str
            "force" or "strain".

        Returns
        -------
        tuple of ndarray
            Strain and stress means, (H, E, 6) each.

        Raises
        ------
        InputError
            For another kind.
        """
        if kind not in unit:
            if kind not in ("force", "strain"):
                raise InputError("failure: the load kind is force or strain, got %r" % kind)
            unit_cases = [dict(case="u%d" % (h + 1), kind=kind, values=np.eye(H)[h]) for h in range(H)]
            means = [_element_means(r, T_ess, n_elem) for r in msg_dehom(yaml_path, homo, unit_cases)]
            unit[kind] = (np.stack([a for a, _ in means]), np.stack([b for _, b in means]))
        return unit[kind]

    def sr_min(kind, load_h):
        """Smallest strength ratio over the elements at +load and at -load.

        Parameters
        ----------
        kind : str
            "force" or "strain".
        load_h : ndarray, (H,)
            Load direction.

        Returns
        -------
        list of tuple
            [(sr, mode) at +load, (sr, mode) at -load].
        """
        strain_hei, stress_hei = per_unit(kind)
        eps_ei, sig_ei = np.einsum("h,hek->ek", load_h, strain_hei), np.einsum("h,hek->ek", load_h, stress_hei)
        found = []
        for sgn in (1.0, -1.0):
            _, sr_e, mode_e = _evaluate(sgn * eps_ei, sgn * sig_ei, mat_e, crit, mats)
            k = int(np.argmin(sr_e))
            found.append((float(sr_e[k]), mode_e[k]))
        return found

    if want_str:
        rows = [sr_min(str(want_str), np.eye(H)[h]) for h in range(H)]
        out["strengths"] = np.array([[row[0][0], row[1][0]] for row in rows])
        out["strength_modes"] = [[row[0][1], row[1][1]] for row in rows]
    if want_env:
        kind = str(want_env.get("kind", "force"))
        i, j = (int(d) - 1 for d in want_env["directions"])
        out["envelope"] = failure_envelope(lambda load_h: sr_min(kind, load_h), H, i, j)
    return out


def failure_envelope(sr_min, H, i, j):
    """Failure envelope in the (i, j) load plane, built as SwiftComp builds it (Problem.f03 846-1000).

    Parameters
    ----------
    sr_min : callable
        load (H,) -> [(sr at +load, mode), (sr at -load, mode)].
    H : int
        Number of macro loads.
    i, j : int
        Load directions, 0-based.

    Returns
    -------
    ndarray, (P, 2)
        Failure points: the four intercepts, then 8 sectors of 4 to 8 rays, each at +ray and -ray.
    """
    def load(x, y):
        v_h = np.zeros(H)
        v_h[i] += x
        v_h[j] += y
        return v_h
    (Xt, _), (Xc, _) = sr_min(load(1.0, 0.0))
    (Yt, _), (Yc, _) = sr_min(load(0.0, 1.0))
    Xc, Yc = -Xc, -Yc
    pts = [(Xt, 0.0), (Xc, 0.0), (0.0, Yt), (0.0, Yc)]
    smallest = min(Xt, abs(Xc), Yt, abs(Yc)) - np.finfo(float).eps
    for fixed, var, flip in ((Xt, Yt, False), (Xt, Yc, False), (Xc, Yc, False), (Xc, Yt, False),
                             (Yt, Xt, True), (Yc, Xt, True), (Yc, Xc, True), (Yt, Xc, True)):
        n_ray = min(int(abs(var) / smallest) * 4, 8)
        for k in range(1, n_ray + 1):
            v = k * var / n_ray
            mag = 1.0 / np.sqrt(fixed * fixed + v * v)
            x, y = (v * mag, fixed * mag) if flip else (fixed * mag, v * mag)
            (sp, _), (sn, _) = sr_min(load(x, y))
            pts += [(x * sp, y * sp), (-x * sn, -y * sn)]
    return np.array(pts)
