"""sg_utilities.py -- SG input and its key table, materials, element properties, the 1-D layup SG, profiling, batch run.

OPENSG_SLAB_BYTES:  memory budget of one element slab in bytes (environment, default 4e9)
path:               SG yaml file, msg: solid or msg: shell (str)
raw:                parsed SG yaml, every scalar a str (dict)
header:             top-level keys of an SG yaml, values as str or numbers (dict)
sg:                 SG of read_sg or layup_sg (sg_types.SG)
params_c:           engineering constants E1 E2 E3 G12 G13 G23 nu12 nu13 nu23 (9,)
C_ss:               stiffness of one material, Voigt xx yy zz yz xz xy, engineering shears (6, 6)
angle:              ply angle about y3 in degrees, fiber at +angle (float)
material_param:     engineering constants per material, overrides the blocks, or None (n_mat, 9)
angles:             ply angle per material in degrees, overrides the blocks, or None (n_mat,)
orientation_ef:     element frames as the yaml writes them, components (y2, y3, axial) (E, 9)
elem_rotation:      element frames in solver order (axial, y2, y3), or None (E, 9)
R_f:                one element frame, flattened direction cosines (9,)
n_model:            macro model, 1 beam, 2 plate, 3 solid (int)
layup:              plies bottom (OML) first, each (material name, thickness, angle in degrees) (n_ply, 3)
materials:          material table of the yaml, each {name, E G nu (3,) flat or under elastic, optional cte} (list)
reference:          reference plane of the node coordinates, 0 bottom (OML) .. 1 top (IML) (float)
f:                  function profile times, called as f(*args, **kwargs) (callable)
n_calls:            steady calls of profile after the first (int)
name:               pipeline stage of a stage marker, one of STAGES (str)
on:                 stage timing on or off (bool)
first, steady:      stage times of the first call and the mean steady call {stage: s} (dict)
folder:             folder of SG yamls, or one SG yaml (str)
pattern:            file pattern of the SG yamls in folder (str)
workers:            processes of the batch, None or 1 runs every SG in this process (int)
"""
import os
import re
import warnings

import numpy as np
import yaml

import jax
import jax.numpy as jnp

from opensg.sg_constitutive import (conductivity_tensor, cte_column, rotate_conductivity, rotate_cte,
                                    rotate_cte_with_matrix)
from opensg.sg_errors import InputError, MeshError
from opensg.sg_types import SG


def slab_budget():
    """Element-slab memory budget.

    Returns
    -------
    float
        Bytes, OPENSG_SLAB_BYTES or 4e9.
    """
    return float(os.environ.get("OPENSG_SLAB_BYTES", 4e9))


# ================================================================ materials
def C_from_eng(params_c):
    """Stiffness of one material from its engineering constants.

    Parameters
    ----------
    params_c : array_like, shape (9,)
        E1 E2 E3 G12 G13 G23 nu12 nu13 nu23.

    Returns
    -------
    numpy.ndarray, shape (6, 6)
        Inverse of the compliance.
    """
    E1, E2, E3, G12, G13, G23, nu12, nu13, nu23 = (float(x) for x in params_c)
    S_ss = np.zeros((6, 6))
    S_ss[0, 0] = 1.0 / E1
    S_ss[1, 1] = 1.0 / E2
    S_ss[2, 2] = 1.0 / E3
    S_ss[3, 3] = 1.0 / G23
    S_ss[4, 4] = 1.0 / G13
    S_ss[5, 5] = 1.0 / G12
    S_ss[0, 1] = S_ss[1, 0] = -nu12 / E1
    S_ss[0, 2] = S_ss[2, 0] = -nu13 / E1
    S_ss[1, 2] = S_ss[2, 1] = -nu23 / E2
    return np.linalg.inv(S_ss)


def rotate_C(C_ss, angle):
    """Stiffness turned by the ply angle about y3.

    Parameters
    ----------
    C_ss : array, shape (6, 6)
        Stiffness in the ply axes.
    angle : float
        Ply angle in degrees.

    Returns
    -------
    numpy.ndarray, shape (6, 6)
        R C R^T, C itself at angle 0.
    """
    if float(angle) == 0.0:
        return np.asarray(C_ss, float)
    theta = np.deg2rad(float(angle))
    c, s = np.cos(theta), np.sin(theta)
    cs = c * s
    R_ss = np.array([
        [c ** 2, s ** 2, 0, 0, 0, -2 * cs],
        [s ** 2, c ** 2, 0, 0, 0, 2 * cs],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, c, s, 0],
        [0, 0, 0, -s, c, 0],
        [cs, -cs, 0, 0, 0, c ** 2 - s ** 2]])
    return R_ss @ np.asarray(C_ss, float) @ R_ss.T


def build_material_C(sg, material_param=None, angles=None):
    """Stiffness of every material, ply angle applied.

    Parameters
    ----------
    sg : SG
        SG, materials {id: type 0 E nu | type 1 engineering | type 2 C, optional angle}.
    material_param : array, shape (n_mat, 9), optional
        Engineering constants per material, overrides the blocks.
    angles : array, shape (n_mat,), optional
        Ply angle per material in degrees, overrides the blocks.

    Returns
    -------
    numpy.ndarray, shape (n_mat, 6, 6)
        Stiffness per material in sorted id order.
    """
    if material_param is not None:
        C_list = [C_from_eng(p_c) for p_c in np.asarray(material_param, float)]
        angle_list = None
    else:
        C_list, angle_list = [], []
        for mid in sorted(sg.materials):
            material = sg.materials[mid]
            if material["type"] == 0:
                E, nu = float(material["E"]), float(material["nu"])
                G = E / (2.0 * (1.0 + nu))
                C_list.append(C_from_eng([E, E, E, G, G, G, nu, nu, nu]))
            elif material["type"] == 1:
                C_list.append(C_from_eng(material["engineering"]))
            else:
                C_list.append(np.asarray(material["C"], float))
            angle_list.append(float(material.get("angle", 0.0)))
    C_mss = np.stack(C_list)
    if angles is not None:
        C_mss = np.stack([rotate_C(C_ss, angle)
                          for C_ss, angle in zip(C_mss, np.asarray(angles, float))])
    elif angle_list is not None and any(a != 0.0 for a in angle_list):
        C_mss = np.stack([rotate_C(C_ss, angle) for C_ss, angle in zip(C_mss, angle_list)])
    return C_mss


def ply_angles_used(sg, material_param=None, angles=None):
    """Ply angle build_material_C applies to each material.

    Parameters
    ----------
    sg : SG
        SG.
    material_param : array, shape (n_mat, 9), optional
        As in build_material_C.
    angles : array, shape (n_mat,), optional
        As in build_material_C.

    Returns
    -------
    angle_of : dict
        {material id: angle in degrees}.
    as_given : list of int
        Ids of type-2 blocks used as written.
    """
    mids = sorted(sg.materials)
    if angles is not None:
        return dict(zip(mids, (float(t) for t in
                               np.asarray(angles, float)))), []
    if material_param is not None:
        return {m: 0.0 for m in mids}, []
    materials = sg.materials
    angle_of = {m: float(materials[m].get("angle", 0.0) or 0.0) for m in mids}
    as_given = [m for m in mids
                if int(materials[m].get("type", -1)) == 2
                and materials[m].get("angle") is None]
    return angle_of, as_given


def rotate_C_with_matrix(C_ss, R_f):
    """Stiffness from the element frame to the SG frame.

    Parameters
    ----------
    C_ss : array, shape (6, 6)
        Stiffness in the element frame.
    R_f : array, shape (9,)
        Element frame, direction cosines read column-major.

    Returns
    -------
    jax.Array, shape (6, 6)
        K C K^T, K the Voigt stress transform.
    """
    R_dd = R_f.reshape(3, 3)
    r11, r12, r13 = R_dd[0, 0], R_dd[1, 0], R_dd[2, 0]
    r21, r22, r23 = R_dd[0, 1], R_dd[1, 1], R_dd[2, 1]
    r31, r32, r33 = R_dd[0, 2], R_dd[1, 2], R_dd[2, 2]
    K_ss = jnp.array([
        [r11**2, r12**2, r13**2, 2*r12*r13, 2*r11*r13, 2*r11*r12],
        [r21**2, r22**2, r23**2, 2*r22*r23, 2*r21*r23, 2*r21*r22],
        [r31**2, r32**2, r33**2, 2*r32*r33, 2*r31*r33, 2*r31*r32],
        [r21*r31, r22*r32, r23*r33, r22*r33 + r23*r32, r21*r33 + r23*r31,
         r21*r32 + r22*r31],
        [r11*r31, r12*r32, r13*r33, r12*r33 + r13*r32, r11*r33 + r13*r31,
         r11*r32 + r12*r31],
        [r11*r21, r12*r22, r13*r23, r12*r23 + r13*r22, r11*r23 + r13*r21,
         r11*r22 + r12*r21]])
    return K_ss @ C_ss @ K_ss.T


_rotate_C_each = jax.jit(jax.vmap(rotate_C_with_matrix))
_rotate_cte_each = jax.jit(jax.vmap(rotate_cte_with_matrix))


def elem_rotation_from_yaml(orientation_ef):
    """Element frames in solver order from the yaml frames.

    Parameters
    ----------
    orientation_ef : array, shape (E, 9)
        Frames as the yaml writes them, components (y2, y3, axial).

    Returns
    -------
    numpy.ndarray, shape (E, 9)
        Each vector cycled [a, b, c] -> [c, a, b].
    """
    o_edd = np.asarray(orientation_ef, float).reshape(-1, 3, 3)
    return o_edd[:, :, [2, 0, 1]].reshape(-1, 9)


def get_heterogeneous_C_matrix(sg, material_param=None, angles=None,
                               elem_rotation=None):
    """Stiffness of every element.

    Parameters
    ----------
    sg : SG
        SG, mat_id (E,) 1-based.
    material_param : array, shape (n_mat, 9), optional
        As in build_material_C.
    angles : array, shape (n_mat,), optional
        As in build_material_C.
    elem_rotation : array, shape (E, 9), optional
        Element frames in solver order.

    Returns
    -------
    C_ess : jax.Array, shape (E, 6, 6)
        Stiffness in the SG frame.
    C_mat_ess : jax.Array, shape (E, 6, 6)
        Stiffness in the element frame.
    """
    C_mss = build_material_C(sg, material_param, angles)
    mat_e = np.asarray(sg.mat_id, int) - 1
    C_mat_ess = jnp.asarray(C_mss[mat_e])
    if elem_rotation is None:
        return C_mat_ess, C_mat_ess
    R_ef = jnp.asarray(elem_rotation, float).reshape(C_mat_ess.shape[0], 9)
    return _rotate_C_each(C_mat_ess, R_ef), C_mat_ess


def get_heterogeneous_cte(sg, material_param=None, angles=None,
                          elem_rotation=None):
    """Free thermal strain per unit temperature of every element.

    Parameters
    ----------
    sg : SG
        SG, mat_id (E,) 1-based.
    material_param : array, shape (n_mat, 9), optional
        As in build_material_C.
    angles : array, shape (n_mat,), optional
        As in build_material_C.
    elem_rotation : array, shape (E, 9), optional
        Element frames in solver order.

    Returns
    -------
    jax.Array, shape (E, 6) or None
        Thermal strain in the SG frame, None when no material gives a cte.
    """
    mids = sorted(sg.materials)
    if not any(sg.materials[m].get("cte") is not None for m in mids):
        return None
    angle_of, _ = ply_angles_used(sg, material_param, angles)
    a_ms = np.stack([np.zeros(6) if sg.materials[m].get("cte") is None
                     else rotate_cte(cte_column(sg.materials[m]), angle_of[m])
                     for m in mids])
    mat_e = np.asarray(sg.mat_id, int) - 1
    temp_ess = jnp.asarray(a_ms[mat_e])
    if elem_rotation is None:
        return temp_ess
    R_ef = jnp.asarray(elem_rotation, float).reshape(temp_ess.shape[0], 9)
    return _rotate_cte_each(temp_ess, R_ef)


def elastic_constants(C_ss):
    """Engineering constants of a stiffness.

    Parameters
    ----------
    C_ss : array, shape (6, 6)
        Stiffness.

    Returns
    -------
    constants : dict
        E1 E2 E3 G12 G13 G23 nu12 nu13 nu23 (float).
    S_ss : numpy.ndarray, shape (6, 6)
        Compliance.
    """
    S_ss = np.linalg.inv(np.asarray(C_ss, float))
    return {"E1": 1 / S_ss[0, 0], "E2": 1 / S_ss[1, 1], "E3": 1 / S_ss[2, 2],
            "G12": 1 / S_ss[5, 5], "G13": 1 / S_ss[4, 4], "G23": 1 / S_ss[3, 3],
            "nu12": -S_ss[0, 1] / S_ss[0, 0], "nu13": -S_ss[0, 2] / S_ss[0, 0],
            "nu23": -S_ss[1, 2] / S_ss[1, 1]}, S_ss


# ---- the periodic 3-D beam SG

def periodic_beam_points(sg):
    """Nodes of a 3-D beam SG in solver order.

    Parameters
    ----------
    sg : SG
        SG with nodes (V, 3).

    Returns
    -------
    numpy.ndarray, shape (V, 3)
        (x1, x2, x3) = (mesh z, mesh x, mesh y).
    """
    return np.asarray(sg.nodes, float)[:, :3][:, [2, 0, 1]]


# ================================================================ SG input
ELASTIC_KEYS = ("E", "G", "nu", "engineering", "C", "elastic")
_HEADER_KEYS = ("msg", "n_model", "refined", "aperiodic", "omega", "reference",
                "analysis", "dim", "solver")


# ================================================================ yaml key table and the check at read time
# every yaml key the code reads, one row (block, key, type, default, units, allowed, meaning), checked by _check_value
YAML_KEYS = (
    ("top", "msg", "str", "from the mesh keys", "", "solid|shell",
     "SG meshed with solid elements, or with Reissner-Mindlin wall elements"),
    ("top", "n_model", "int", "required by msg_homo", "", "1|2|3", "macro model: 1 beam, 2 plate, 3 solid"),
    ("top", "refined", "int", "required by msg_homo for n_model 1 and 2", "", "0|1",
     "0 classical, 1 refined (Timoshenko beam, Reissner-Mindlin plate), ignored for n_model 3"),
    ("top", "solver", "str", "auto", "", "auto|iterative|direct|superlu|cg_cheb|cg_amg", "linear solver"),
    ("top", "aperiodic", "int", "0", "", "0|1",
     "1 forces the aperiodic route along the first macro direction even when its faces match"),
    ("top", "omega", "float", "the SG measure", "length^dim", "> 0",
     "measure the law is divided by, n_model 3 only, for an SG with voids at its boundary"),
    ("top", "reference", "float", "0", "", "0..1",
     "msg: shell wall reference surface, 0 OML, 0.5 mid-surface, 1 IML"),
    ("top", "dim", "int", "from the node spread", "", "1|2|3", "SG dimension of a msg: solid SG"),
    ("top", "analysis", "any", "none", "", "", "kept in the header, no route reads it"),
    ("top", "nodes", "mesh", "required", "length", "", "node coordinates, one row of 1 to 3 numbers per node"),
    ("top", "cells", "mesh", "cells or elements", "", "", "elements, 0-based node numbers in gmsh order"),
    ("top", "elements", "mesh", "cells or elements", "", "", "elements, 1-based node numbers in gmsh order"),
    ("top", "mat_id", "mesh", "one material, or the element sets", "", "", "1-based material id of each element"),
    ("top", "orientation", "mesh", "the SG frame", "", "",
     "element frame, 9 numbers per element (msg: shell e1 e2 e3, e3 the inward wall normal)"),
    ("top", "elementOrientations", "mesh", "none", "", "", "older spelling of orientation"),
    ("top", "materials", "materials", "required", "", "", "{id: material block} or a list of material blocks"),
    ("top", "sets", "block sets", "none", "", "", "element sets"),
    ("top", "sections", "blocks section", "none", "", "", "msg: shell wall layups, or the plies of a 1-D layup SG"),
    ("top", "sg", "block sg", "none", "", "", "header of a 1-D layup SG"),
    ("top", "dehom", "block dehom", "none", "", "", "load cases of the dehomogenization"),
    ("top", "failure", "block failure", "none", "", "", "failure criteria and load cases"),
    ("top", "nonlinear", "block nonlinear", "none", "", "", "macro strain of the nonlinear classical beam"),
    ("material", "type", "int", "from the keys given", "", "0|1|2", "0 isotropic, 1 orthotropic, 2 anisotropic"),
    ("material", "name", "id", "the material id", "", "", "name used by element sets and layups"),
    ("material", "E", "numbers", "none", "stress", "1|3 values > 0", "Young's modulus, or E1 E2 E3"),
    ("material", "G", "numbers", "none", "stress", "1|3 values > 0", "shear modulus, or G12 G13 G23"),
    ("material", "nu", "numbers", "none", "", "1|3 values", "Poisson ratio, or nu12 nu13 nu23"),
    ("material", "elastic", "block elastic", "none", "", "", "E, G and nu of the list form"),
    ("material", "engineering", "numbers", "none", "stress", "9 values", "E1 E2 E3 G12 G13 G23 nu12 nu13 nu23"),
    ("material", "C", "numbers", "none", "stress", "36 values", "6 x 6 stiffness, order 11 22 33 23 13 12"),
    ("material", "angle", "float", "0", "degree", "", "ply angle about y3, fiber at +angle"),
    ("material", "density", "float", "0", "mass/length^3", ">= 0", "mass per unit volume"),
    ("material", "rho", "float", "0", "mass/length^3", ">= 0", "older spelling of density"),
    ("material", "cte", "numbers", "none", "1/temperature", "1|3|6 values",
     "thermal expansion: 1 isotropic, 3 alpha11 alpha22 alpha33, 6 with 2alpha23 2alpha13 2alpha12"),
    ("material", "conductivity", "numbers", "none", "power/(length temperature)", "1|3|6 values",
     "k11 k22 k33 k23 k13 k12, 1 isotropic, 3 the diagonal"),
    ("material", "strength", "block strength", "none", "stress", "", "strengths for the failure criteria"),
    ("material", "strain_limit", "block strength", "none", "", "", "strain limits for the failure criteria"),
    ("material", "criterion", "criterion", "the failure block", "", "", "failure criterion of this material"),
    ("material", "aux", "any", "none", "", "", "written by other tools, not read"),
    ("material", "full_name", "any", "none", "", "", "written by other tools, not read"),
    ("elastic", "E", "numbers", "required", "stress", "1|3 values > 0", "Young's modulus, or E1 E2 E3"),
    ("elastic", "G", "numbers", "required", "stress", "1|3 values > 0", "shear modulus, or G12 G13 G23"),
    ("elastic", "nu", "numbers", "required", "", "1|3 values", "Poisson ratio, or nu12 nu13 nu23"),
    ("strength", "Xt", "float", "none", "stress", "> 0", "tension along 1, isotropic: the tension"),
    ("strength", "Yt", "float", "none", "stress", "> 0", "tension along 2"),
    ("strength", "Zt", "float", "none", "stress", "> 0", "tension along 3"),
    ("strength", "Xc", "float", "none", "stress", "> 0", "compression along 1, isotropic: the compression"),
    ("strength", "Yc", "float", "none", "stress", "> 0", "compression along 2"),
    ("strength", "Zc", "float", "none", "stress", "> 0", "compression along 3"),
    ("strength", "S23", "float", "none", "stress", "> 0", "shear in the 2-3 plane"),
    ("strength", "S13", "float", "none", "stress", "> 0", "shear in the 1-3 plane"),
    ("strength", "S12", "float", "none", "stress", "> 0", "shear in the 1-2 plane"),
    ("strength", "S", "float", "none", "stress", "> 0", "isotropic shear"),
    ("sets", "element", "blocks set", "none", "", "", "element sets"),
    ("set", "name", "id", "none", "", "", "set name, a material name or a section elementSet"),
    ("set", "labels", "labels", "none", "", "", "1-based element numbers, or all"),
    ("section", "elementSet", "id", "required", "", "", "element set of the section"),
    ("section", "layup", "layup", "none", "length, degree", "",
     "msg: shell plies from the OML side, each [material name, thickness, angle]"),
    ("section", "material", "id", "none", "", "", "1-D layup SG: material name of the ply"),
    ("section", "angle", "float", "0", "degree", "", "1-D layup SG: ply angle"),
    ("section", "thickness", "float", "the element span", "length", "> 0", "1-D layup SG: ply thickness"),
    ("section", "type", "any", "none", "", "", "written by other tools, not read"),
    ("sg", "reference_fraction", "float", "from the node coordinates", "", "0..1",
     "reference plane of a 1-D layup SG, 0 bottom, 1 top"),
    ("sg", "type", "any", "none", "", "", "written by other tools, not read"),
    ("sg", "thickness", "any", "none", "", "", "written by other tools, not read"),
    ("sg", "n_ply", "any", "none", "", "", "written by other tools, not read"),
    ("sg", "n_per_layer", "any", "none", "", "", "written by other tools, not read"),
    ("sg", "elem_order", "any", "none", "", "", "written by other tools, not read"),
    ("dehom", "kind", "str", "required with a load file", "", "strain|force",
     "the load file rows (and the cases without kind) are macro strains or stress resultants"),
    ("dehom", "loads", "str", "<base>_loads.txt when it exists", "", "", "load file, path from the yaml folder"),
    ("dehom", "cases", "blocks case", "none", "", "", "load cases written in the yaml, before the load file rows"),
    ("dehom", "vtu", "bool", "false", "", "true|false", "write the ParaView files of every load case"),
    ("case", "case", "id", "dehom: the position in the list", "", "", "load case id"),
    ("case", "kind", "str", "dehom: the kind of the block", "", "strain|force",
     "the values are macro strains or stress resultants"),
    ("case", "values", "numbers", "none", "", "", "one value per macro strain of the model"),
    ("case", "d1", "numbers", "none", "", "6 values", "x1 derivative of the refined plate strains"),
    ("case", "d2", "numbers", "none", "", "6 values", "x2 derivative of the refined plate strains"),
    ("case", "dT", "float", "none", "temperature", "", "uniform temperature change"),
    ("case", "grad", "numbers", "none", "temperature/length", "3 values", "macro temperature gradient"),
    ("failure", "criterion", "criterion", "required unless every material names one", "", "",
     "one criterion, or {material name: criterion}"),
    ("failure", "cases", "blocks case", "the dehom cases", "", "", "load cases"),
    ("failure", "kind", "str", "required with a load file", "", "strain|force",
     "the load file rows (and the cases without kind) are macro strains or stress resultants"),
    ("failure", "loads", "str", "none", "", "", "load file, path from the yaml folder"),
    ("failure", "strengths", "str", "none", "", "force|strain", "strength ratios under unit loads of this kind"),
    ("failure", "envelope", "block envelope", "none", "", "", "failure envelope in one load plane"),
    ("envelope", "kind", "str", "force", "", "force|strain", "load kind of the envelope"),
    ("envelope", "directions", "numbers", "required", "", "2 values >= 1", "the two 1-based load directions"),
    ("nonlinear", "strain", "numbers", "required", "", "", "macro strain eps11 k1 k2 k3"),
    ("nonlinear", "steps", "int", "1", "", ">= 1", "load steps"),
    ("nonlinear", "tol", "float", "1e-9", "", "> 0", "residual over load, 2-norms, per step"),
    ("nonlinear", "max_iter", "int", "25", "", ">= 1", "Newton iterations per step"),
)
CRITERIA_NAMES = ("max_principal_stress", "max_principal_strain", "max_shear_stress", "max_shear_strain", "mises",
                  "max_stress", "max_strain", "tsai_hill", "tsai_wu", "hashin")
_KEY_ROWS = {}
for _row in YAML_KEYS:
    _KEY_ROWS.setdefault(_row[0], {})[_row[1]] = _row


def _shown(v):
    """Short text of a yaml value for a message.

    Parameters
    ----------
    v : object
        Yaml value.

    Returns
    -------
    str
        repr cut to 60 characters.
    """
    text = repr(v)
    return text if len(text) <= 60 else text[:57] + "..."


def _refuse(path, name, v, allowed):
    """InputError that names the key, the value found and what is allowed.

    Parameters
    ----------
    path : str
        SG yaml file.
    name : str
        Key with its block, as materials[2].E.
    v : object
        Value found.
    allowed : str
        What is allowed.

    Returns
    -------
    InputError
        To raise.
    """
    return InputError("%s: %s is %s, allowed: %s" % (path, name, _shown(v), allowed))


def _in_range(x, allowed):
    """Whether one number meets a range of the key table.

    Parameters
    ----------
    x : float
        Value.
    allowed : str
        "lo..hi", "> x", ">= x" or "".

    Returns
    -------
    bool
        True when x is inside.
    """
    if ".." in allowed:
        lo, hi = (float(s) for s in allowed.split(".."))
        return lo <= x <= hi
    if allowed.startswith(">="):
        return x >= float(allowed[2:])
    if allowed.startswith(">"):
        return x > float(allowed[1:])
    return True


def _is_number(v):
    """Whether a yaml value is one finite number.

    Parameters
    ----------
    v : object
        Value after _num.

    Returns
    -------
    bool
        True for a finite int or float.
    """
    return isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(v))


def _flat(v):
    """Leaves of a nested list.

    Parameters
    ----------
    v : list or scalar
        Yaml value.

    Returns
    -------
    list
        Every leaf in order.
    """
    return [x for item in v for x in _flat(item)] if isinstance(v, (list, tuple)) else [v]


def _check_value(v, row, name, path):
    """Check one yaml value against its row of the key table.

    Parameters
    ----------
    v : object
        Value, numbers as int or float (after _num), a mesh block as read.
    row : tuple
        (block, key, type, default, units, allowed, meaning). type: int, float, str, bool, id, numbers, mesh,
        labels, layup, criterion, materials, any, "block <b>" or "blocks <b>". allowed: "a|b", "lo..hi", "> x",
        ">= x" or "<n|m> values" then a range. default "required": _check_block refuses a block without the key.
    name : str
        Key with its block, for the message.
    path : str
        SG yaml file.

    Raises
    ------
    InputError
        A value of the wrong type or outside the allowed values.
    """
    kind, allowed = row[2], row[5]
    if kind in ("mesh", "any"):
        return
    if kind.startswith("block "):
        _check_block(v, kind[6:], name + ".", path)
    elif kind.startswith("blocks "):
        if not isinstance(v, list):
            raise _refuse(path, name, v, "a list of blocks")
        for i, item in enumerate(v):
            _check_block(item, kind[7:], "%s[%d]." % (name, i + 1), path)
    elif kind == "materials":
        items = v.items() if isinstance(v, dict) else enumerate(v, 1) if isinstance(v, list) else None
        if items is None:
            raise _refuse(path, name, v, "{id: material block} or a list of material blocks")
        for mid, item in items:
            if isinstance(v, dict) and not (isinstance(mid, int) or str(mid).strip().isdigit()):
                raise _refuse(path, "material id of materials", mid, "an integer")
            _check_block(item, "material", "%s[%s]." % (name, mid), path)
    elif kind == "labels":
        if not (isinstance(v, np.ndarray) or (isinstance(v, str) and v.strip().lower() == "all")
                or (isinstance(v, list) and all(_is_number(x) and float(x).is_integer() for x in _flat(v)))):
            raise _refuse(path, name, v, "1-based element numbers or all")
    elif kind == "layup":
        ok = isinstance(v, list) and all(isinstance(p, list) and len(p) == 3 and _is_number(p[1]) and p[1] > 0
                                         and _is_number(p[2]) for p in v)
        if not ok:
            raise _refuse(path, name, v, "plies [material name, thickness > 0, angle]")
    elif kind == "criterion":
        names = list(v.values()) if isinstance(v, dict) else [v]
        bad = [c for c in names if str(c).strip() not in CRITERIA_NAMES]
        if bad:
            raise _refuse(path, name, bad[0], "|".join(CRITERIA_NAMES))
    elif kind == "numbers":
        leaves = _flat(v)
        if not all(_is_number(x) for x in leaves):
            raise _refuse(path, name, v, "finite numbers")
        if " values" in allowed:
            counts, cond = allowed.split(" values")
            if len(leaves) not in [int(c) for c in counts.split("|")] or not all(
                    _in_range(float(x), cond.strip()) for x in leaves):
                raise _refuse(path, name, v, allowed)
    elif kind == "bool":
        if str(v).strip().lower() not in ("true", "false", "yes", "no", "on", "off", "1", "0"):
            raise _refuse(path, name, v, "true|false")
    elif kind == "id":
        if isinstance(v, (dict, list)):
            raise _refuse(path, name, v, "a name or a number")
    elif kind == "str":
        if isinstance(v, (dict, list)) or ("|" in allowed and str(v).strip().lower() not in allowed.split("|")):
            raise _refuse(path, name, v, allowed or "text")
    else:
        integral = _is_number(v) and float(v).is_integer()
        if not (_is_number(v) if kind == "float" else integral):
            raise _refuse(path, name, v, "an integer" if kind == "int" else "a number")
        if "|" in allowed and v not in [int(c) for c in allowed.split("|")] or not _in_range(float(v), allowed):
            raise _refuse(path, name, v, allowed)


def _check_block(block_v, block, where, path):
    """Check one yaml block against the key table: required keys, values, unknown keys.

    Parameters
    ----------
    block_v : dict
        The block, numbers as int or float.
    block : str
        Block name of the key table (top, material, case ...).
    where : str
        Prefix of the key names in the messages, as "materials[2].".
    path : str
        SG yaml file.

    Raises
    ------
    InputError
        Not a block, a required key missing, or a value refused by _check_value.
    """
    rows = _KEY_ROWS[block]
    block_v = {} if block_v in ("", None) else block_v      # a key with nothing under it is an empty block
    if not isinstance(block_v, dict):
        raise _refuse(path, where.rstrip(".") or "the yaml", block_v, "a block of key: value lines")
    for key, row in rows.items():
        if row[3] == "required" and key not in block_v:
            raise InputError("%s: %s%s is missing, it is required" % (path, where, key))
    for key, v in block_v.items():
        row = rows.get(key)
        if row is None:
            import difflib
            close = difflib.get_close_matches(str(key), list(rows), n=1, cutoff=0.0)
            warnings.warn("%s: unknown key %s%s is not read, the closest known key is %s%s"
                          % (path, where, key, where, close[0] if close else "none"))
            continue
        _check_value(v if row[2] == "mesh" else _num(v), row, where + str(key), path)


def check_header(header, path):
    """Check the top-level scalar keys of an SG yaml (msg, n_model, refined, solver ...).

    Parameters
    ----------
    header : dict
        {key: value} of top-level keys, values as str or numbers, other keys skipped.
    path : str
        SG yaml file.

    Raises
    ------
    InputError
        A value outside YAML_KEYS.
    """
    for key, row in _KEY_ROWS["top"].items():
        if key in header and row[2] in ("int", "float", "str"):
            _check_value(_num(header[key]), row, key, path)


def check_yaml(raw, path):
    """Check a parsed SG yaml against YAML_KEYS: every value, the required keys, a warning per unknown key.

    Parameters
    ----------
    raw : dict
        Parsed SG yaml of _load_sg_yaml, every scalar a str.
    path : str
        SG yaml file.

    Raises
    ------
    InputError
        A value outside YAML_KEYS, a required key missing, or neither cells nor elements.
    """
    _check_block(raw, "top", "", path)
    if "cells" not in raw and "elements" not in raw:
        raise InputError("%s: cells or elements is missing, one of them is required" % path)


def _tokens(row):
    """Words of one yaml mesh row.

    Parameters
    ----------
    row : list or scalar
        One row in any flow style.

    Returns
    -------
    list of str
        Tokens.
    """
    if not isinstance(row, (list, tuple)):
        row = [row]
    return " ".join(str(v) for v in row).replace(",", " ").split()


# ---------------------------------------------------------------- mesh blocks read without the yaml parser
_MESH_KEYS = (b"nodes", b"cells", b"elements", b"orientation", b"elementOrientations", b"mat_id")
_TOP_KEY = re.compile(rb"([A-Za-z_][\w\-]*)[ \t]*:(?=[ \t\r\n]|\Z)")


def _byte_set(chars):
    """Lookup table of a byte set.

    Parameters
    ----------
    chars : bytes
        Bytes of the set.

    Returns
    -------
    numpy.ndarray, shape (256,)
        True for every byte in chars.
    """
    table_b = np.zeros(256, bool)
    table_b[list(chars)] = True
    return table_b


_PLAIN_BYTES = _byte_set(b"0123456789 \t\r\n,[]-+.eE")     # a mesh block of numbers holds only these
_SPACE_BYTES = _byte_set(b" \t\r\n")
_NOT_TOP_BYTES = _byte_set(b" \t\r\n#-")                     # first bytes of lines inside a top-level block


class _MeshRows(tuple):
    """(counts_r (R,) numbers per row, tokens_t (sum counts,) str) of one mesh block read without the yaml parser."""


def _mesh_rows(block, flat):
    """Read one plain-number mesh block in a few numpy steps.

    Parameters
    ----------
    block : bytes
        Bytes after `key:` up to the next top-level key.
    flat : bool
        True for mat_id, one list of numbers.

    Returns
    -------
    _MeshRows or None
        counts_r (R,) int64 and tokens_t (T,) str, None for a spelling left to yaml.
    """
    byte_b = np.frombuffer(block, np.uint8)
    if not _PLAIN_BYTES[byte_b].all():
        return None
    space_b = _SPACE_BYTES[byte_b]
    entry_b = (byte_b == 45) & np.r_[True, space_b[:-1]] & np.r_[space_b[1:], True]    # "- " starts an entry
    open_b, close_b, comma_b = byte_b == 91, byte_b == 93, byte_b == 44
    tok_b = ~(space_b | entry_b | open_b | close_b | comma_b)
    first_t = np.flatnonzero(tok_b & ~np.r_[False, tok_b[:-1]])        # first byte of every number
    vis_v = np.flatnonzero(~space_b)                                    # every visible byte
    if vis_v.size == 0:
        return None
    k_c = np.flatnonzero(comma_b[vis_v])                                # a comma sits between two numbers
    if k_c.size and (k_c[0] == 0 or k_c[-1] == vis_v.size - 1
                     or not (tok_b[vis_v[k_c - 1]].all() and tok_b[vis_v[k_c + 1]].all())):
        return None
    entry_r, open_k, close_k, comma_c = (np.flatnonzero(x) for x in (entry_b, open_b, close_b, comma_b))
    if open_k.size != close_k.size or (open_k >= close_k).any() or (close_k[:-1] >= open_k[1:]).any():
        return None                                                     # brackets [ ] [ ] ..., never nested

    def inside(pos_x):
        """Bytes inside a bracket pair.

        Parameters
        ----------
        pos_x : numpy.ndarray, shape (X,)
            Byte positions.

        Returns
        -------
        numpy.ndarray, shape (X,)
            True where the byte lies between a [ and its ].
        """
        if open_k.size == 0:
            return np.zeros(pos_x.size, bool)
        i_x = np.searchsorted(open_k, pos_x, side="right") - 1
        return (i_x >= 0) & (pos_x < close_k[np.maximum(i_x, 0)])
    n_tok = first_t.size
    if entry_r.size == 0:                                               # one flow list
        if open_k.size != 1 or byte_b[vis_v[0]] != 91 or byte_b[vis_v[-1]] != 93:
            return None
        if flat:
            counts_r = np.array([n_tok], np.int64)
        elif comma_c.size == max(n_tok - 1, 0):
            counts_r = np.ones(n_tok, np.int64)
        else:
            return None
    else:                                                               # one entry per row
        newline_l = np.flatnonzero(byte_b == 10)
        if newline_l.size == 0 or vis_v[0] < newline_l[0]:              # the key line holds nothing
            return None
        j_l = np.searchsorted(vis_v, newline_l)
        has_l = j_l < vis_v.size
        lead_l, start_l = vis_v[j_l[has_l]], newline_l[has_l]
        has_l = lead_l < np.r_[newline_l[1:], byte_b.size][has_l]
        lead_l, column_l = lead_l[has_l], lead_l[has_l] - start_l[has_l]    # first visible byte of every line
        at_entry_l = entry_b[lead_l]
        if not at_entry_l[0] or int(at_entry_l.sum()) != entry_r.size \
                or (column_l[at_entry_l] != column_l[0]).any() or (column_l[~at_entry_l] <= column_l[0]).any():
            return None
        if open_k.size:                                                 # rows [a, b, ...], may wrap over lines
            more_l = lead_l[~at_entry_l]
            after_r = vis_v[np.minimum(np.searchsorted(vis_v, entry_r) + 1, vis_v.size - 1)]
            if flat or open_k.size != entry_r.size or inside(entry_r).any() or not inside(first_t).all() \
                    or not inside(comma_c).all() or not inside(more_l).all() or (byte_b[after_r] != 91).any() \
                    or (byte_b[more_l] == 91).any():
                return None
        elif not at_entry_l.all():                                      # rows a b ..., one line each
            return None
        counts_r = (np.array([n_tok], np.int64) if flat
                    else np.diff(np.r_[np.searchsorted(first_t, entry_r), n_tok]).astype(np.int64))
    clean_b = byte_b.copy()
    clean_b[~(tok_b | space_b)] = 32
    tokens_t = clean_b.tobytes().decode("ascii").split()
    if len(tokens_t) != n_tok:
        return None
    return _MeshRows((counts_r, tokens_t))


_LABELS_KEY = re.compile(rb"^( *)labels:(?=[ \t\r\n]|\Z)", re.M)
_LABELS_WORD = b"_opensg_labels_"
_LABELS_MIN_BYTES = 2048        # a smaller sets block reads faster through yaml


def _labels_lists(block):
    """Replace the plain-integer `labels:` lists of the sets block by placeholder words.

    Parameters
    ----------
    block : bytes
        Bytes of the top-level `sets:` block.

    Returns
    -------
    block : bytes
        The block with every `- n` list or flow list `[n, ...]` of integers replaced by a placeholder word.
    labels : dict
        {placeholder (str): labels (L,) int64}.
    """
    found = list(_LABELS_KEY.finditer(block))
    if len(block) < _LABELS_MIN_BYTES or not found or _LABELS_WORD in block or b"{" in block:
        return block, {}
    byte_b = np.frombuffer(block, np.uint8)
    start_l = np.r_[0, np.flatnonzero(byte_b == 10) + 1]
    start_l = start_l[start_l < byte_b.size]
    vis_v = np.flatnonzero(~_SPACE_BYTES[byte_b])
    j_l = np.searchsorted(vis_v, start_l)
    lead_l = vis_v[np.minimum(j_l, vis_v.size - 1)]
    has_l = (j_l < vis_v.size) & (lead_l < np.r_[start_l[1:], byte_b.size])
    start_l, lead_l = start_l[has_l], lead_l[has_l]                     # lines with a visible byte
    column_l = lead_l - start_l
    entry_l = (byte_b[lead_l] == 45) & ((lead_l + 1 == byte_b.size)
                                        | _SPACE_BYTES[byte_b[np.minimum(lead_l + 1, byte_b.size - 1)]])
    pieces, labels, pos, stops = [], {}, 0, {}
    for m in found:
        c = len(m.group(1))
        if c not in stops:                       # lines that end a value whose key sits in column c
            stops[c] = start_l[(column_l < c) | ((column_l == c) & ~entry_l)]
        k = np.searchsorted(stops[c], m.end())
        stop = int(stops[c][k]) if k < stops[c].size else len(block)
        value = block[m.end():stop]
        rows = _mesh_rows(value, False)          # counts 1 on every row: one number per list item
        if rows is None or (rows[0] != 1).any() or (b"[" in value and value.lstrip()[:1] != b"["):
            continue
        try:
            lab_a = np.array(rows[1], np.int64)
        except (ValueError, OverflowError):
            continue
        if ((lab_a >= 2 ** 53) | (lab_a <= -2 ** 53)).any():           # _num reads such words through float
            continue
        word = _LABELS_WORD + b"%d_" % len(labels)
        pieces += [block[pos:m.end()], b" " + word + b"\n"]
        pos = stop
        labels[word.decode("ascii")] = lab_a
    pieces.append(block[pos:])
    return b"".join(pieces), labels


def _put_labels(v, labels, used):
    """Put the labels arrays back in place of their placeholders, in place.

    Parameters
    ----------
    v : dict or list
        Parsed `sets` value.
    labels : dict
        {placeholder: labels (L,) int64}.
    used : list of str
        The placeholders found are appended here.

    Returns
    -------
    None
    """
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
    """Labels of one element set as integers.

    Parameters
    ----------
    v : numpy.ndarray or list
        Labels, int64 array or yaml list.

    Returns
    -------
    numpy.ndarray, shape (L,)
        int64 labels.
    """
    if isinstance(v, np.ndarray) and v.dtype == np.int64:
        return v
    a_a = np.asarray(v)
    if a_a.ndim == 1 and a_a.dtype.kind in "iu" and a_a.dtype != np.uint64:
        return a_a.astype(np.int64)
    return np.asarray([int(x) for x in v], np.int64)


def _listed(v):
    """Turn every label array of a yaml value into a list.

    Parameters
    ----------
    v : dict, list or scalar
        Yaml value with int64 label arrays.

    Returns
    -------
    dict, list or scalar
        The same with every array a list of int.
    """
    if isinstance(v, dict):
        return {k: _listed(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_listed(x) for x in v]
    return v.tolist() if isinstance(v, np.ndarray) else v


def _load_sg_yaml(path):
    """Read an SG yaml, the mesh blocks and label lists without the yaml parser.

    Parameters
    ----------
    path : str
        SG yaml file.

    Returns
    -------
    dict
        The yaml mapping, every scalar a str. Plain-number mesh blocks (nodes, cells, elements, orientation,
        mat_id) as _MeshRows, plain-integer `labels:` lists of `sets` as (L,) int64 arrays.
    """
    from yaml import CBaseLoader as _YL          # every scalar a str, fast
    with open(path) as f:
        text = f.read()
    data = text.encode("utf-8")
    if data.startswith((b"---", b"%")) or b"\n---" in data or b"\n..." in data:
        return yaml.load(text, Loader=_YL)
    byte_b = np.frombuffer(data, np.uint8)
    start_l = np.r_[0, np.flatnonzero(byte_b == 10) + 1]
    start_l = start_l[start_l < byte_b.size]
    top_k = start_l[~_NOT_TOP_BYTES[byte_b[start_l]]].tolist()
    keys, ends = [], []
    for s in top_k:
        m = _TOP_KEY.match(data, s)
        if m is None:
            return yaml.load(text, Loader=_YL)
        keys.append(m.group(1))
        ends.append(m.end())
    if len(set(keys)) != len(keys):
        return yaml.load(text, Loader=_YL)
    rest, mesh, labels, sets_at = [data[:top_k[0]] if top_k else data], {}, {}, None
    for i, key in enumerate(keys):
        stop = top_k[i + 1] if i + 1 < len(top_k) else len(data)
        if key == b"sets":
            block, labels = _labels_lists(data[top_k[i]:stop])
            sets_at = (len(rest), data[top_k[i]:stop])
            rest.append(block)
            continue
        rows = _mesh_rows(data[ends[i]:stop], key == b"mat_id") if key in _MESH_KEYS else None
        if rows is None:
            rest.append(data[top_k[i]:stop])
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
    """Numbers of one mesh block.

    Parameters
    ----------
    rows : _MeshRows or list
        Mesh block, read by _mesh_rows or by yaml.
    dtype : type
        int or float.

    Returns
    -------
    counts_r : numpy.ndarray, shape (R,)
        Numbers per row.
    values_t : numpy.ndarray, shape (T,)
        All numbers, int64 or float64.
    """
    if isinstance(rows, _MeshRows):
        counts_r, tokens_t = rows
    else:
        tok = [_tokens(r) for r in rows]
        counts_r = np.array([len(t) for t in tok], np.int64)
        tokens_t = [v for t in tok for v in t]
    return counts_r, np.array(tokens_t, dtype=np.int64 if dtype is int else np.float64)


def _block_padded(counts_r, values_t):
    """Rows of a mesh block padded with zeros.

    Parameters
    ----------
    counts_r : numpy.ndarray, shape (R,)
        Numbers per row.
    values_t : numpy.ndarray, shape (T,)
        All numbers.

    Returns
    -------
    out_rc : numpy.ndarray, shape (R, max(3, width))
        Row r holds its counts_r[r] values then 0.
    width : int
        Largest row length.
    """
    width = int(counts_r.max())
    out_rc = np.zeros((counts_r.size, max(3, width)))
    row_t = np.repeat(np.arange(counts_r.size), counts_r)
    out_rc[row_t, np.arange(values_t.size) - np.repeat(np.cumsum(counts_r) - counts_r, counts_r)] = values_t
    return out_rc, width


def _block_matrix(counts_r, values_t):
    """Rows of a mesh block of equal length as a matrix.

    Parameters
    ----------
    counts_r : numpy.ndarray, shape (R,)
        Numbers per row.
    values_t : numpy.ndarray, shape (T,)
        All numbers.

    Returns
    -------
    numpy.ndarray, shape (R, w)
        (0,) for no row.

    Raises
    ------
    MeshError
        Rows of different lengths.
    """
    if counts_r.size == 0:
        return values_t
    if (counts_r != counts_r[0]).any():
        raise MeshError("mesh rows of different lengths: %d and %d numbers"
                        % (int(counts_r.min()), int(counts_r.max())))
    return values_t.reshape(counts_r.size, int(counts_r[0]))


def _block_lists(counts_r, values_t):
    """Rows of a mesh block as lists.

    Parameters
    ----------
    counts_r : numpy.ndarray, shape (R,)
        Numbers per row.
    values_t : numpy.ndarray, shape (T,)
        All numbers, int.

    Returns
    -------
    list of list of int
        R rows, element connectivity.
    """
    if counts_r.size and (counts_r == counts_r[0]).all():
        return values_t.reshape(counts_r.size, int(counts_r[0])).tolist()
    flat_t, ends_r = values_t.tolist(), np.cumsum(counts_r).tolist()
    return [flat_t[e - n:e] for e, n in zip(ends_r, counts_r.tolist())]


def _num(v):
    """Turn the number strings of a yaml value into numbers.

    Parameters
    ----------
    v : dict, list, tuple, str or scalar
        Yaml value with str scalars.

    Returns
    -------
    dict, list or scalar
        The same with numbers as int or float.
    """
    if isinstance(v, dict):
        return {k: _num(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_num(x) for x in v]
    if isinstance(v, str):
        try:
            number = float(v)
        except ValueError:
            return v
        return int(number) if (number.is_integer() and "." not in v
                               and "e" not in v.lower()) else number
    return v


def _cte_values(v, name):
    """CTE values of one material.

    Parameters
    ----------
    v : list or scalar
        Yaml cte value.
    name : str
        Material name, for the error message.

    Returns
    -------
    list of float
        1, 3 or 6 finite values.

    Raises
    ------
    InputError
        Not 1, 3 or 6 finite numbers.
    """
    items = list(v) if isinstance(v, (list, tuple)) else [v]
    try:
        cte_v = [float(x) for x in items]
    except (TypeError, ValueError):
        cte_v = None
    if cte_v is None or len(cte_v) not in (1, 3, 6) \
            or not all(np.isfinite(cte_v)):
        raise InputError("material %s: cte needs 1, 3 or 6 finite numbers,"
                         " got %r" % (name, v))
    return cte_v


def _extras(m, out, mid):
    """Copy the non-elastic material entries to the canonical block.

    Parameters
    ----------
    m : dict
        Yaml material.
    out : dict
        Canonical block, changed in place.
    mid : int
        Material id, for the error message.

    Returns
    -------
    dict
        out with density, angle, cte, conductivity and name when given.
    """
    rho = m.get("rho", m.get("density"))
    if rho is not None and float(rho) > 0.0:
        out["density"] = float(rho)
    angle = m.get("angle")
    if angle is not None and float(angle) != 0.0:
        out["angle"] = float(angle)
    if "cte" in m:
        out["cte"] = _cte_values(m["cte"], m.get("name", mid))
    if m.get("conductivity") is not None:
        out["conductivity"] = m["conductivity"]
    if "name" in m:
        out["name"] = str(m["name"])
    return out


def _material_list_entry(m, mid):
    """Canonical block of one list-form material.

    Parameters
    ----------
    m : dict
        Material, E G nu flat or under `elastic:`.
    mid : int
        Material id.

    Returns
    -------
    dict
        Type-1 block {type, engineering (9,), extras}, or a conduction-only block without elastic constants.

    Raises
    ------
    InputError
        An elastic block without E, G and nu.
    """
    m = _num(m)
    if not any(m.get(k) is not None for k in ELASTIC_KEYS):
        out = {} if m.get("type") is None else {"type": int(m["type"])}
        return _extras(m, out, mid)
    elastic = m.get("elastic", m)
    if not all(k in elastic for k in ("E", "G", "nu")):
        raise InputError("material %r carries no E/G/nu: give its elastic constants" % m.get("name", m))

    def three(v):
        """Three values from one or three.

        Parameters
        ----------
        v : float or list
            One or three values.

        Returns
        -------
        list of float
            Three values.
        """
        v_3 = np.asarray(v, float).ravel()
        return list(np.broadcast_to(v_3, (3,)))
    out = {"type": 1, "engineering": (three(elastic["E"]) + three(elastic["G"])
                                      + three(elastic["nu"]))}
    return _extras(m, out, mid)


def _mat_id_from_sets(sets, n_elem, materials, mat_names):
    """Material of each element from the element sets.

    Parameters
    ----------
    sets : list of dict
        `sets: element:` list, name and labels each.
    n_elem : int
        Number of elements.
    materials : list of dict
        Material blocks.
    mat_names : list of str
        Material names.

    Returns
    -------
    numpy.ndarray, shape (n_elem,)
        1-based material ids, by name, else by position.

    Raises
    ------
    InputError
        Set count differs from the material count, a label out of range, or an element in no set.
    """
    if len(sets) != len(materials):
        raise InputError("%d element sets but %d materials: give one element set per material"
                         % (len(sets), len(materials)))
    names = [str(s.get("name", "")) for s in sets]
    by_name = (all(n in mat_names for n in names)
               and len(set(names)) == len(names))
    mat_e = np.zeros(int(n_elem), int)
    for k, s in enumerate(sets):
        mid = (mat_names.index(names[k]) + 1) if by_name else (k + 1)
        raw_lab = s.get("labels", [])
        if isinstance(raw_lab, str) and raw_lab.strip().lower() == "all":
            mat_e[:] = mid
            continue
        lab_a = _label_array(raw_lab)
        if lab_a.size and (lab_a.min() < 1 or lab_a.max() > n_elem):
            raise InputError("element set %r references a label outside"
                             " 1..%d" % (names[k], n_elem))
        mat_e[lab_a - 1] = mid
    if (mat_e == 0).any():
        raise InputError("%d of %d elements belong to no element set: put every element in a set"
                         % (int((mat_e == 0).sum()), n_elem))
    return mat_e


def _elements(rows):
    """Element connectivity of the yaml `elements` block.

    Parameters
    ----------
    rows : _MeshRows or list
        Rows of 1-based node numbers.

    Returns
    -------
    list of list of int
        0-based node lists.
    """
    counts_r, values_t = _block_numbers(rows, int)
    return _block_lists(counts_r, values_t - 1)


def read_sg(path):
    """Read an SG yaml.

    Parameters
    ----------
    path : str
        SG yaml file.

    Returns
    -------
    SG
        msg, header {msg n_model refined aperiodic omega reference analysis dim solver found in the file}.
        Solid: dim (int), nodes (V, d), cells 0-based (E, N), mat_id (E,) 1-based, materials {id: block},
        orientation (E, 9) or None.
        Shell: nodes (V, 3), cells 0-based (E, N), orientation (E, 9), sections, materials, sets.

    Raises
    ------
    InputError
        Not an SG yaml, a key value outside YAML_KEYS, the frame block twice, no mat_id and no element sets.
    InputError
        msg does not match the mesh keys.
    """
    raw = _load_sg_yaml(path)
    if not isinstance(raw, dict):
        raise InputError("%s is not an SG yaml" % path)
    check_yaml(raw, path)
    if "elementOrientations" in raw:            # the legacy frame key
        if "orientation" in raw:
            raise InputError("%s carries the frame block twice: keep orientation or elementOrientations, not both"
                             % path)
        raw["orientation"] = raw.pop("elementOrientations")
    header = _num({k: raw[k] for k in _HEADER_KEYS if k in raw})
    keys = set(raw)
    dialect = ("solid" if keys & {"cells", "mat_id"} else
               "shell" if {"elements", "sections", "orientation"} <= keys else
               "solid" if "elements" in keys else None)
    msg = str(header.get("msg", dialect)).strip().lower()
    if msg not in ("solid", "shell") or (dialect and dialect != msg):
        raise InputError("%s: msg %r does not match the mesh dialect %r"
                         % (path, header.get("msg"), dialect))
    nodes_vd, width = _block_padded(*_block_numbers(raw["nodes"], float))
    nodes_vd = nodes_vd[:, :3] if width <= 3 else nodes_vd
    if msg == "shell":
        return SG(msg="shell", header=header, nodes=nodes_vd, cells=_elements(raw["elements"]),
                  orientation=_block_matrix(*_block_numbers(raw["orientation"], float)),
                  sections=_num(raw["sections"]), materials=_num(raw["materials"]),
                  sets=_listed(_num(raw.get("sets"))))
    if "sections" in raw and "cells" not in raw and "orientation" not in raw:
        sg = _read_plate_1d(raw, nodes_vd[:, 0], _elements(raw["elements"]))
        sg.header = header
        return sg
    if "cells" in raw:
        cells = _block_lists(*_block_numbers(raw["cells"], int))
        nodes_vd = nodes_vd[:, :width]          # this spelling keeps the file's node width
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
        mat_e = (_block_numbers(raw["mat_id"], int)[1] if isinstance(raw["mat_id"], _MeshRows)
                 else np.asarray([int(v) for v in _tokens(raw["mat_id"])], np.int64))
    elif (raw.get("sets") or {}).get("element"):
        mat_e = _mat_id_from_sets(_num(raw["sets"]["element"]), n_elem,
                                  list(materials.values()),
                                  mat_names or []).astype(np.int64)
    elif len(materials) == 1:
        mat_e = np.full(n_elem, min(materials), np.int64)
    else:
        raise InputError("%s: no mat_id and no element sets: give one of them" % path)
    orientation_ef = raw.get("orientation")
    if orientation_ef is not None:
        orientation_ef = _block_matrix(*_block_numbers(orientation_ef, float)).reshape(n_elem, 9)
    dim = header.get("dim")
    if dim is None:
        span_d = nodes_vd.max(axis=0) - nodes_vd.min(axis=0)
        used_d = span_d > 1e-9 * max(float(span_d.max()), 1.0)
        dim = int(np.nonzero(used_d)[0].max() + 1) if used_d.any() else 1
    return SG(msg="solid", header=header, dim=int(dim), nodes=nodes_vd, cells=cells, mat_id=mat_e,
              materials=materials, orientation=orientation_ef)


def _conductivity_ess(sg, elem_rotation):
    """Conductivity of every element in the SG axes.

    Parameters
    ----------
    sg : SG
        SG.
    elem_rotation : array, shape (E, 9) or None
        Element frames in solver order.

    Returns
    -------
    numpy.ndarray, shape (E, 3, 3) or None
        Conductivity, ply angle then element frame applied, None when no material gives one.

    Raises
    ------
    InputError
        Some materials give a conductivity and others do not.
    """
    materials = sg.materials
    mids = sorted(materials)
    given = [m for m in mids if materials[m].get("conductivity") is not None]
    if not given:
        return None
    if len(given) < len(mids):
        raise InputError("material %s gives no conductivity while another material does: give it for every "
                         "material" % next(materials[m].get("name", m) for m in mids if m not in given))
    angle_of, _ = ply_angles_used(sg)
    k_list = [rotate_conductivity(conductivity_tensor(materials[m]["conductivity"]), angle_of[m]) for m in mids]
    k_mat_ess = np.stack(k_list)[np.searchsorted(np.asarray(mids), np.asarray(sg.mat_id, int))]
    if elem_rotation is None:
        return k_mat_ess
    M_edd = np.asarray(elem_rotation, float).reshape(-1, 3, 3)
    return np.einsum("eki,ekl,elj->eij", M_edd, k_mat_ess, M_edd)


def material_arrays(sg, n_model):
    """Element material arrays of a solid SG.

    Parameters
    ----------
    sg : SG
        SG, msg solid.
    n_model : int
        1 beam, 2 plate, 3 solid.

    Returns
    -------
    C_ess : jax.Array, shape (E, 6, 6) or None
        Stiffness in the SG axes, None for the conductivity alone.
    temp_ess : jax.Array, shape (E, 6) or None
        Free thermal strain per unit temperature.
    k_ess : numpy.ndarray, shape (E, 3, 3) or None
        Conductivity.

    Raises
    ------
    InputError
        Elastic constants given for some materials only, or for none without a conductivity.
    """
    materials = sg.materials
    elastic_m = [any(materials[m].get(k) is not None for k in ELASTIC_KEYS) for m in sorted(materials)]
    if any(elastic_m) and not all(elastic_m):
        raise InputError("some materials give elastic constants and others do not: give them for every material, "
                         "or for none (the conductivity alone)")
    elem_rotation = None if sg.orientation is None else elem_rotation_from_yaml(sg.orientation)
    k_ess = _conductivity_ess(sg, elem_rotation) if n_model == 3 else None
    if not all(elastic_m):
        if k_ess is None:
            raise InputError("no material gives elastic constants: the conductivity alone runs with n_model 3 and "
                             "`conductivity` in every material")
        return None, None, k_ess
    return (get_heterogeneous_C_matrix(sg, None, None, elem_rotation)[0],
            get_heterogeneous_cte(sg, None, None, elem_rotation), k_ess)


def element_sections(sg):
    """Section of each element of a shell SG.

    Parameters
    ----------
    sg : SG
        SG, msg shell.

    Returns
    -------
    numpy.ndarray, shape (E,)
        Section index, from the element sets the sections name.

    Raises
    ------
    InputError
        An element in no element set of a section.
    """
    names = [s.get("elementSet") for s in sg.sections]
    sec_e = np.full(len(sg.cells), -1, np.int64)
    for st in ((sg.sets or {}).get("element") or []):
        if st["name"] in names:
            sec_e[_label_array(st["labels"]) - 1] = names.index(st["name"])
    if len(names) == 1:
        sec_e[sec_e < 0] = 0
    if (sec_e < 0).any():
        raise InputError("element %d is in no element set of a section: add it to the element set of its section"
                         % int(np.flatnonzero(sec_e < 0)[0] + 1))
    return sec_e


# ================================================================ the 1-D layup SG
LAYUP_ELEMENT_ORDER = 4         # one line element per ply, order 4 = 5 nodes, exact for the through-thickness warping


def layup_sg(layup, materials, reference):
    """1-D SG of a layup, one 5-node line element per ply.

    Parameters
    ----------
    layup : list, shape (n_ply, 3)
        Plies bottom (OML) first, each (material name, thickness, angle in degrees).
    materials : list of dict
        Material table of the yaml.
    reference : float
        Reference plane of the node coordinates, 0 bottom .. 1 top.

    Returns
    -------
    SG
        dim 1, nodes (V, 3) with x3 in column 0, cells (n_ply, 5) end nodes first, mat_id (n_ply,) = ply number,
        materials {ply number: type 2, C (6, 6) ply-rotated, density, cte (6,) if given}.
    """
    by_name = {b.get("name"): b for b in (_material_list_entry(m, k + 1) for k, m in enumerate(materials))}
    p, n_ply = LAYUP_ELEMENT_ORDER, len(layup)
    t_l = [float(ply[1]) for ply in layup]
    faces_z = np.concatenate([[0.0], np.cumsum(t_l)])           # ply faces, x3 from the bottom
    nodes_vd = np.zeros((p * n_ply + 1, 3))
    nodes_vd[:-1, 0] = (faces_z[:-1, None] + (faces_z[1:] - faces_z[:-1])[:, None] * np.arange(p) / p).ravel()
    nodes_vd[-1, 0] = faces_z[-1]
    nodes_vd[:, 0] -= float(reference) * sum(t_l)
    plies = {}
    for k, (name, _, angle) in enumerate(layup):
        material = by_name[str(name)]
        plies[k + 1] = {"type": 2, "C": rotate_C(C_from_eng(material["engineering"]), float(angle)),
                        "density": float(material.get("density", 0.0))}
        if "cte" in material:
            plies[k + 1]["cte"] = [float(v) for v in rotate_cte(cte_column(material), float(angle))]
    return SG(dim=1, nodes=nodes_vd,
              cells=[[p * e, p * e + p] + list(range(p * e + 1, p * e + p)) for e in range(n_ply)],
              mat_id=np.arange(1, n_ply + 1), materials=plies)


def layup_sgs(sg, reference):
    """1-D layup SG of every section of a shell SG.

    Parameters
    ----------
    sg : SG
        SG, msg shell.
    reference : float
        Reference plane, 0 bottom .. 1 top.

    Returns
    -------
    list of SG
        One layup_sg per section.
    """
    return [layup_sg(s["layup"], sg.materials, reference) for s in sg.sections]


def _read_plate_1d(raw, x3_v, elements, atol=1e-9):
    """Layup SG of the 1-D plate yaml spelling.

    Parameters
    ----------
    raw : dict
        Parsed yaml, plies in `sections` (elementSet, material, angle, optional thickness), optional
        `sg: reference_fraction`.
    x3_v : numpy.ndarray, shape (V,)
        Node coordinates.
    elements : list of list of int
        0-based node lists, one 5-node element per ply.
    atol : float
        Relative tolerance of a declared ply thickness.

    Returns
    -------
    SG
        SG of layup_sg.

    Raises
    ------
    MeshError
        A ply with other than one 5-node element, or a thickness that differs from its element.
    """
    sets = {s["name"]: (_label_array(s["labels"]) - 1).tolist() for s in _num(raw["sets"])["element"]}
    layup = []
    for sec in _num(raw["sections"]):
        eids = sets[sec["elementSet"]]
        if len(eids) != 1 or len(elements[eids[0]]) != LAYUP_ELEMENT_ORDER + 1:
            raise MeshError("ply %r: the 1-D layup SG has one %d-node element per ply"
                            % (sec["elementSet"], LAYUP_ELEMENT_ORDER + 1))
        span = abs(x3_v[elements[eids[0]][-1]] - x3_v[elements[eids[0]][0]])
        t = float(sec.get("thickness", span))
        if abs(t - span) > atol * max(span, 1e-300):
            raise MeshError("ply %r declares thickness %g but its element spans %g" % (sec["elementSet"], t, span))
        layup.append((sec["material"], t, sec["angle"]))
    h = sum(ply[1] for ply in layup)
    head = _num(raw.get("sg") or {})
    ref = float(head["reference_fraction"]) if "reference_fraction" in head else (float(-x3_v[0] / h) if h > 0 else 0.0)
    return layup_sg(layup, raw["materials"], ref)


# ================================================================ profiling

def profile(f, *args, n_calls=3, **kwargs):
    """Time a function: the first call against n_calls steady calls, with the peak memory.

    Parameters
    ----------
    f : callable
        Function, called as ``f(*args, **kwargs)``.
    n_calls : int
        Steady calls after the first.

    Returns
    -------
    out : object
        Result of the last call.
    timing : dict
        first, mean, min, max, std (s), peak_host (bytes), peak_device (bytes or None),
        stages_first, stages ({stage: s} of the first and of the mean steady call).
    """
    import statistics
    import threading
    import time
    import psutil
    proc = psutil.Process()
    peak = [proc.memory_info().rss]
    stop = threading.Event()

    def sample():
        """Record the peak resident memory until stop is set.

        Returns
        -------
        None
        """
        while not stop.wait(PROFILE_SAMPLE_S):
            peak[0] = max(peak[0], proc.memory_info().rss)
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    steady = {}
    try:
        stage_timing(True)
        t0 = time.perf_counter()
        out = jax.block_until_ready(f(*args, **kwargs))
        first = time.perf_counter() - t0
        first_st = stage_timing(True)
        times_c = []
        for _ in range(n_calls):
            t0 = time.perf_counter()
            out = jax.block_until_ready(f(*args, **kwargs))
            times_c.append(time.perf_counter() - t0)
            for s, v in stage_timing(True).items():
                steady[s] = steady.get(s, 0.0) + v / n_calls
    finally:
        stage_timing(False)
        stop.set()
        sampler.join()
    peak_host = max(peak[0], proc.memory_info().rss)
    gpus = [d for d in jax.devices() if d.platform == "gpu"]
    peak_dev = max((d.memory_stats() or {}).get("peak_bytes_in_use", 0) for d in gpus) if gpus else None
    mean = sum(times_c) / n_calls
    std = statistics.stdev(times_c) if n_calls > 1 else 0.0
    print(f'Call to "{getattr(f, "__name__", "f")}" JIT took {first - mean:.6f} sec and calls took {mean:.6f} sec / '
          f'call (n_calls: {n_calls} min: {min(times_c):.6f} max: {max(times_c):.6f} std-dev: {std:.6f})')
    print("Peak host memory: %.3f GB%s" % (peak_host / 1e9, "" if peak_dev is None else
                                           ", peak device memory: %.3f GB" % (peak_dev / 1e9)))
    return out, dict(first=first, mean=mean, min=min(times_c), max=max(times_c), std=std, peak_host=peak_host,
                     peak_device=peak_dev, stages_first=first_st, stages=steady)


PROFILE_SAMPLE_S = 0.01         # host memory sampling interval of profile (s)


# ---- stage timing (opensg --profile)

STAGES = ("reading and materials", "periodicity", "mesh tables", "assembly", "constraint rows", "solve", "law",
          "thermal", "conduction", "mass", "writing")
_stage_times = None             # {stage: s} while stage timing is on, None when off
_stage_stack = []               # open stages: [name, start, time of the stages inside]


class _NoStage:
    """Stage marker while timing is off: does nothing."""
    __slots__ = ()

    def __enter__(self):
        """Enter the marker.

        Returns
        -------
        _NoStage
            self.
        """
        return self

    def __exit__(self, *exc):
        """Leave the marker.

        Returns
        -------
        bool
            False, exceptions pass.
        """
        return False


_NO_STAGE = _NoStage()


def _barrier():
    """Wait until every JAX array computed so far is ready.

    Returns
    -------
    None
    """
    for a in jax.live_arrays():
        a.block_until_ready()


class _Stage:
    """Stage marker while timing is on: its own time, the stages inside not counted."""
    __slots__ = ("name",)

    def __init__(self, name):
        """Marker of one stage.

        Parameters
        ----------
        name : str
            One of STAGES.
        """
        self.name = name

    def __enter__(self):
        """Start the stage after a barrier.

        Returns
        -------
        _Stage
            self.
        """
        import time
        _barrier()
        _stage_stack.append([self.name, time.perf_counter(), 0.0])
        return self

    def __exit__(self, *exc):
        """End the stage after a barrier and add its time.

        Returns
        -------
        bool
            False, exceptions pass.
        """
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
    """Context marker of one pipeline stage.

    Parameters
    ----------
    name : str
        One of STAGES.

    Returns
    -------
    _Stage or _NoStage
        The marker, free while stage timing is off.
    """
    return _NO_STAGE if _stage_times is None else _Stage(name)


def stage_timing(on):
    """Switch stage timing and collect the times so far.

    Parameters
    ----------
    on : bool
        Timing on or off after the call.

    Returns
    -------
    dict
        {stage: s} collected since the last call.
    """
    global _stage_times
    out = dict(_stage_times or {})
    _stage_times = {} if on else None
    return out


def stage_table(first, steady):
    """Print one row per stage: first call, mean steady call, share of the steady call.

    Parameters
    ----------
    first : dict
        {stage: s} of the first call.
    steady : dict
        {stage: s} of the mean steady call.

    Returns
    -------
    None
    """
    total = sum(steady.values()) or 1.0
    print("\n%-22s %10s %10s %7s" % ("stage", "first s", "steady s", "share"))
    for s in STAGES:
        if s in first or s in steady:
            print("%-22s %10.4f %10.4f %6.1f%%" % (s, first.get(s, 0.0), steady.get(s, 0.0),
                                                     100.0 * steady.get(s, 0.0) / total))
    print("%-22s %10.4f %10.4f" % ("total", sum(first.values()), sum(steady.values())))


# ================================================================ batch run

def msg_batch(folder, pattern="*.yaml", workers=None):
    """Run every SG yaml of a folder through sg_main.run, one summary row per SG.

    Parameters
    ----------
    folder : str
        Folder of SG yamls, or one SG yaml (no summary file then).
    pattern : str
        File pattern of the SG yamls.
    workers : int, optional
        Processes, None or 1 runs every SG in this process.

    Returns
    -------
    list of dict
        One per SG in name order: station (str), status ("ok" or "failed"), error (str or None), model (str),
        dofs (int or None), time (s), solver (str), diag (law diagonal (H,) or k_eff diagonal (3,), or None),
        result (dict of sg_main.run or None). <folder>/batch_summary.txt holds one row per SG.

    Raises
    ------
    InputError
        No file matches, or workers < 1.
    """
    import glob
    import time
    import traceback
    from opensg.sg_main import _LAWS, _yaml_keys, run
    from opensg.sg_solvers import _DIRECT_WALL
    one = os.path.isfile(folder)
    paths = [folder] if one else sorted(glob.glob(os.path.join(folder, pattern)))
    if not paths:
        raise InputError("no file matches %s" % os.path.join(folder, pattern))
    n_proc = 1 if workers is None else int(workers)
    if n_proc < 1:
        raise InputError("workers: None or a count of processes >= 1, got %r" % (workers,))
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
                law_hh = r.get("const_law")
                row["diag"] = np.diag(np.asarray(law_hh)) if law_hh is not None else np.diag(np.atleast_2d(r["k_eff"]))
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
