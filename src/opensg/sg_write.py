"""sg_write.py -- the files of an opensg run: .out, .ech, dehomogenization and nonlinear text tables, VTU files.

path:          output file (str)
C:             constitutive law (H, H)
solve_time:    run time written at the end, or None (float)
model:         banner text (str)
date:          date and local time of the run, ISO 8601, written under the banner, or None (str)
solver:        solver used, written under the banner, or None (str)
constants:     write the engineering constants, 3-D solid law only (bool)
name:          law title: Timoshenko Beam, Euler-Bernoulli Beam, Classical Plate, Reissner-Mindlin, Cauchy Continuum (str)
cte:           effective CTE of the solid law [11 22 33 23 13 12], or None (6,)
thermal:       thermal coefficients of a plate or beam law (sg_constitutive.thermal_const_law), or None (dict)
conductivity:  effective thermal conductivity, or None (3, 3)
mass:          mass of the SG (sg_constitutive.mass_law), or None (dict)
report:        periodicity of each macro direction, from sg_constraints.detect_periodicity (dict)
title:         first line of the file, the SG input it belongs to (str)
cases:         load cases of sg_dehom (list of dict)
results:       sg_dehom.msg_dehom result, one dict per case (list of dict)
r:             sg_failure.msg_failure result, or sg_nonlinear.msg_nonlinear result (dict)
kind:          load kind of the first-failure loads or the envelope, force or strain (str)
env:           failure envelope points (P, 2)
directions:    the two 1-based macro directions of the envelope plane (list of int)
sg:            SG of sg_utilities.read_sg, the one the dehomogenization ran on (sg_types.SG)
fields:        sg_dehom.msg_dehom result: a list with one dict per load case, or one dict (list | dict)
thickness:     plate thickness for the plate engineering constants, or None (float)
"""
import base64

import numpy as np

from opensg.sg_constraints import ADJUST_H, ADJUST_SHARE, PERIODIC_RTOL
from opensg.sg_elements import element
from opensg.sg_errors import InputError, MeshError
from opensg.sg_constitutive import beam_section_properties, plate_engineering_constants
from opensg.sg_utilities import elastic_constants


RULE = " ----------------------------------------------------------\n"
AXES_TOL_DEG = 1e-8      # a principal-axes turn below this many degrees is written as the user axes
NUM = "%24.16E"         # number format of the text tables: 17 significant digits, every double reads back bit for bit


def knum(v):
    """Format a number as SwiftComp's .K files do.

    Parameters
    ----------
    v : float
        Number.

    Returns
    -------
    str
        19 characters, '%.7E' with a 3-digit exponent.
    """
    mant, expo = ("%.7E" % v).split("E")
    return "%19s" % ("%sE%s%03d" % (mant, expo[0], abs(int(expo))))


def _write_rows(f, M):
    """Write a matrix in knum format, one row per line.

    Parameters
    ----------
    f : file
        Open text file.
    M : array_like, (m, k)
        Matrix.

    Returns
    -------
    None
    """
    for row in np.asarray(M, float):
        f.write("".join(knum(v) for v in row) + "\n")


def _write_thermal(f, thermal):
    """Write the thermal stress resultant and thermal strain blocks.

    Parameters
    ----------
    f : file
        Open text file.
    thermal : dict
        resultant_labels, resultants, strain_labels, strains.

    Returns
    -------
    None
    """
    for block, labels, vals in (
            ("Thermal Stress Resultants", thermal["resultant_labels"],
             thermal["resultants"]),
            ("Thermal Strains", thermal["strain_labels"],
             thermal["strains"])):
        f.write("\n The Effective %s per Unit Temperature Change\n"
                " ----------------------------------------------------------\n"
                % block)
        for lbl, v in zip(labels, np.asarray(vals, float).ravel()):
            f.write("  %-9s=%s\n" % (lbl, knum(v)))


def _write_conductivity(f, conductivity):
    """Write the conductivity block and its inverse, the resistivity.

    Parameters
    ----------
    f : file
        Open text file.
    conductivity : array_like, (3, 3)
        Effective conductivity.

    Returns
    -------
    None
    """
    f.write("\n The Effective Thermal Conductivity\n"
            " ----------------------------------------------------------\n")
    _write_rows(f, np.asarray(conductivity, float).reshape(3, 3))
    f.write("\n The Effective Thermal Resistivity (inverse of the conductivity)\n" + RULE)
    _write_rows(f, np.linalg.inv(np.asarray(conductivity, float).reshape(3, 3)))


def _write_mass(f, mass):
    """Write the mass block as SwiftComp writes it.

    Parameters
    ----------
    f : file
        Open text file.
    mass : dict
        Result of sg_constitutive.mass_law: beam and plate mass (6, 6), mass_center, inertias, solid density.

    Returns
    -------
    None
    """
    if "density" in mass:
        f.write("\n Effective Density =%s\n" % knum(mass["density"]))
        return
    f.write("\n Effective Mass Matrix =\n --------------------------------------------\n")
    _write_rows(f, mass["mass"])
    if "mass_per_length" in mass:
        f.write("\n Mass Center Location\n --------------------------------------------\n")
        _write_rows(f, np.reshape(mass["mass_center"], (1, 2)))
        f.write("\n Mass per unit span%s\n" % knum(mass["mass_per_length"]))
        f.write(" Mass moment of inertia i11%s\n" % knum(mass["i11"]))
        f.write(" Mass moments of inertia  i22%s\n" % knum(mass["i22"]))
        f.write(" Mass moments of inertia  i33%s\n" % knum(mass["i33"]))
        if mass.get("principal_equal"):
            f.write(" The two principal inertias are equal: every pair of axes x2, x3 is principal\n")
        elif min(mass["angle"], 180.0 - mass["angle"]) < AXES_TOL_DEG:
            f.write(" The user axes x2, x3 are the principal inertial axes\n")
        else:
            f.write(" The principal inertial axes rotated from the user coordinate system by%s degrees\n"
                    % knum(mass["angle"]))
        f.write(" Mass-Weighted Radius of Gyration%s\n" % knum(mass["gyration_radius"]))
    else:
        f.write("\n Mass Center Location%s\n" % knum(mass["mass_center"]))
        f.write(" Mass per unit area%s\n" % knum(mass["mass_per_area"]))
        f.write(" Mass moments of inertia i11=i22%s\n" % knum(mass["i11"]))


def _write_values(f, title, pairs):
    """Write a titled block of named values, one per line.

    Parameters
    ----------
    f : file
        Open text file.
    title : str
        Block title.
    pairs : sequence of (str, float)
        Label and value.

    Returns
    -------
    None
    """
    f.write("\n %s\n" % title + RULE)
    for lbl, v in pairs:
        f.write("  %-7s=%s\n" % (lbl, knum(v)))


def _axes_line(what, angle):
    """Line on the principal axes of a beam: the user axes or the turn about x1.

    Parameters
    ----------
    what : str
        "bending" or "shear".
    angle : float
        Turn in degrees, 0 when the user axes are principal.

    Returns
    -------
    str
        The line.
    """
    if angle == 0.0:
        return "  The user axes x2, x3 are the principal %s axes\n" % what
    return "  The principal %s axes are turned about x1 from the user axes by%s degrees\n" % (what, knum(angle))


def _write_beam_section(f, C):
    """Write the beam blocks derived from the law: the classical law of a Timoshenko law, the centres and the
    principal stiffnesses.

    Parameters
    ----------
    f : file
        Open text file.
    C : ndarray, (4, 4) or (6, 6)
        Euler-Bernoulli or Timoshenko law.

    Returns
    -------
    None
    """
    p = beam_section_properties(C)
    if C.shape[0] == 6:
        f.write("\n The Euler-Bernoulli Beam Stiffness Matrix, condensed from the Timoshenko law\n" + RULE)
        _write_rows(f, p["classical_hh"])
        f.write("\n The Euler-Bernoulli Beam Compliance Matrix, condensed from the Timoshenko law\n" + RULE)
        _write_rows(f, np.linalg.inv(p["classical_hh"]))
    _write_values(f, "Tension Centre and Principal Bending Stiffness",
                  [("x2", p["tension_center"][0]), ("x3", p["tension_center"][1]), ("EA", p["EA"]), ("GJ", p["GJ"]),
                   ("EI22", p["EI22"]), ("EI33", p["EI33"])])
    f.write(_axes_line("bending", p["bending_angle"]))
    if C.shape[0] == 6:
        _write_values(f, "Shear Centre and Principal Shear Stiffness",
                      [("x2", p["shear_center"][0]), ("x3", p["shear_center"][1]), ("GA22", p["GA22"]),
                       ("GA33", p["GA33"])])
        f.write(_axes_line("shear", p["shear_angle"]))


def _write_plate_constants(f, C, thickness):
    """Write the in-plane and flexural engineering constants of a plate law.

    Parameters
    ----------
    f : file
        Open text file.
    C : ndarray, (6, 6) or (8, 8)
        Plate law.
    thickness : float
        Plate thickness.

    Returns
    -------
    None
    """
    p = plate_engineering_constants(C, thickness)
    for key, title in (("in_plane", "Plate In-Plane Engineering Constants"),
                       ("flexural", "Plate Flexural Engineering Constants")):
        _write_values(f, title, [(k, p[key][k]) for k in ("E1", "E2", "G12", "nu12", "eta121", "eta122")])


def _run_lines(date, solver):
    """Lines under the banner, one per given value.

    Parameters
    ----------
    date : str or None
        Date of the run.
    solver : str or None
        Solver used.

    Returns
    -------
    str
        The lines, '' when both are None.
    """
    return "".join(" %-8s%s\n" % (k, v) for k, v in (("Date:", date), ("Solver:", solver)) if v is not None)


def write_sc_K(path, C, solve_time=None, model="", constants=True, name="",
               cte=None, thermal=None, conductivity=None, mass=None, date=None, solver=None, thickness=None):
    """Write the .out file of a homogenization in the SwiftComp .K layout.

    Parameters
    ----------
    path : str
        Output file.
    C : array_like, (H, H)
        Constitutive law.
    solve_time : float or None
        Run time.
    model : str
        Banner text.
    constants : bool
        Write the engineering constants, CTE and conductivity (3-D solid law), else the thermal blocks.
    name : str
        Law title, a title with "Beam" adds the beam centres and principal stiffnesses.
    cte : array_like or None, (6,)
        Effective CTE.
    thermal : dict or None
        Thermal coefficients of a plate or beam law.
    conductivity : array_like or None, (3, 3)
        Effective conductivity.
    mass : dict or None
        Mass of the SG.
    date, solver : str or None
        Lines under the banner.
    thickness : float or None
        Plate thickness, the plate engineering constants are written when given.

    Returns
    -------
    None

    Raises
    ------
    SystemExit
        When C has non-finite entries.
    """
    C = np.asarray(C, float)
    if not np.isfinite(C).all():
        raise SystemExit(
            "the computed %sstiffness contains NON-FINITE entries (nan/inf:"
            " %d of %d) -- refusing to write %s.\n"
            "Usual causes: the WRONG n_model for this SG (the classic: a"
            " plate-periodic SG run\nas n_model 1 beam -- check the yaml"
            " header, 1 = beam, 2 = plate, 3 = solid), a\ndisconnected or"
            " singular mesh, or an upstream solver failure."
            % ((name + " ") if name else "",
               int((~np.isfinite(C)).sum()), C.size, path))
    S = np.linalg.inv(C)
    infix = (name + " ") if name else ""
    with open(path, "w") as f:
        f.write(" OpenSG %s\n%s\n" % (model, _run_lines(date, solver)))
        f.write(" The Effective %sStiffness Matrix\n"
                " --------------------------------------------\n" % infix)
        _write_rows(f, C)
        f.write("\n The Effective %sCompliance Matrix\n"
                " --------------------------------------------\n" % infix)
        _write_rows(f, S)
        if not constants:
            if "Beam" in name:
                _write_beam_section(f, C)
            elif thickness is not None:
                _write_plate_constants(f, C, thickness)
            if thermal is not None:
                _write_thermal(f, thermal)
            if mass is not None:
                _write_mass(f, mass)
            if solve_time is not None:
                f.write("\n Time taken: %.2f sec\n" % solve_time)
            return
        f.write("\n The Engineering Constants (Approximated as Orthotropic)\n"
                " ----------------------------------------------------------\n")
        eng, _ = elastic_constants(C)
        for k in ("E1", "E2", "E3", "G12", "G13", "G23", "nu12", "nu13",
                  "nu23"):
            f.write("  %-4s=%s\n" % (k, knum(eng[k])))
        if cte is not None:
            f.write("\n The Effective Coefficients of Thermal Expansion\n"
                    " ----------------------------------------------------------\n")
            for lbl, v in zip(("alpha11", "alpha22", "alpha33", "2alpha23",
                               "2alpha13", "2alpha12"),
                              np.asarray(cte, float).ravel()):
                f.write("  %-8s=%s\n" % (lbl, knum(v)))
        if conductivity is not None:
            _write_conductivity(f, conductivity)
        if mass is not None:
            _write_mass(f, mass)
        if solve_time is not None:
            f.write("\n Time taken: %.2f sec\n" % solve_time)


def write_conductivity_out(path, conductivity, solve_time=None, model="", date=None, solver=None, mass=None):
    """Write the .out of a conduction-only run.

    Parameters
    ----------
    path : str
        Output file.
    conductivity : array_like, (3, 3)
        Effective conductivity.
    solve_time : float or None
        Run time.
    model : str
        Banner text.
    date, solver : str or None
        Lines under the banner.
    mass : dict or None
        Mass of the SG, its density is written.

    Returns
    -------
    None

    Raises
    ------
    SystemExit
        When the conductivity has non-finite entries.
    """
    k_ij = np.asarray(conductivity, float).reshape(3, 3)
    if not np.isfinite(k_ij).all():
        raise SystemExit(
            "the computed conductivity contains NON-FINITE entries --"
            " refusing to write %s (a disconnected or singular mesh?)"
            % path)
    with open(path, "w") as f:
        f.write(" OpenSG %s\n%s" % (model, _run_lines(date, solver)))
        _write_conductivity(f, k_ij)
        if mass is not None:
            _write_mass(f, mass)
        if solve_time is not None:
            f.write("\n Time taken: %.2f sec\n" % solve_time)


def _mesh_xyz(v, mesh_axes):
    """Place point coordinates in the yaml mesh axes.

    Parameters
    ----------
    v : sequence of float, (d,)
        Coordinates in the point columns.
    mesh_axes : sequence of int, (d,)
        Mesh axis of each column.

    Returns
    -------
    list of float
        [x1, x2, x3].
    """
    xyz = [0.0, 0.0, 0.0]
    for k, a in enumerate(mesh_axes):
        xyz[a] = v[k]
    return xyz


def write_ech(path, report, title=""):
    """Write the echo file: the decision of every macro direction and every adjusted or unmatched node.

    Parameters
    ----------
    path : str
        Output file.
    report : dict
        Periodicity report of detect_periodicity.
    title : str
        SG input name.

    Returns
    -------
    str
        path. Node ids are 1-based, coordinates in the yaml mesh axes.
    """
    with open(path, "w") as f:
        f.write(" OpenSG echo file%s\n\n" % ((": " + title) if title else ""))
        f.write(" Periodicity of the macro directions\n")
        f.write(" ===================================\n")
        f.write("  direction  decision    lo nodes  hi nodes   tolerance       max gap        max move/h"
                "  adjusted  unmatched\n")
        for rep in report.values():
            f.write("  %-9s  %-10s  %8d  %8d  %14.6E  %14.6E  %10.4f  %8d  %9d\n"
                    % (rep["name"], rep["decision"], rep["n_lo"], rep["n_hi"], rep["tol"], rep["max_gap"],
                       rep["max_move_h"], len(rep["adjusted"]), len(rep["unmatched"])))
        f.write("\n tolerance = %g x SG extent along the direction, h = shortest element edge at the node.\n"
                " adjusted = a face node off its partner's image by more than the tolerance and at most h, moved onto"
                " that image and tied,\n allowed for at most %g %% of the face nodes (pairs within %g h first, the"
                " rest matched one to one).\n unmatched = a node the direction could not tie (decision aperiodic),"
                " listed when such nodes are at most %g %% of the face nodes.\n"
                % (PERIODIC_RTOL, 100 * ADJUST_SHARE, ADJUST_H, 100 * ADJUST_SHARE))
        for rep in report.values():
            if rep["decision"] == "aperiodic":
                f.write("\n %s: aperiodic, %s\n" % (rep["name"], rep["reason"]))
            ax = rep["mesh_axes"]
            if rep["adjusted"]:
                f.write("\n %s adjusted nodes (%d)\n" % (rep["name"], len(rep["adjusted"])))
                f.write("        node         old x1         old x2         old x3         new x1         new x2"
                        "         new x3    partner            gap     move/h\n")
                for node in rep["adjusted"]:
                    f.write("  %10d %14.6E %14.6E %14.6E %14.6E %14.6E %14.6E %10d %14.6E %10.4f\n"
                            % tuple([node["node"] + 1] + _mesh_xyz(node["xyz"], ax) + _mesh_xyz(node["new"], ax)
                                    + [node["partner"] + 1, node["gap"], node["move_h"]]))
            if rep["unmatched"]:
                f.write("\n %s unmatched nodes (%d)\n" % (rep["name"], len(rep["unmatched"])))
                f.write("        node             x1             x2             x3    partner            gap"
                        "     gap/h\n")
                for node in rep["unmatched"]:
                    f.write("  %10d %14.6E %14.6E %14.6E %10s %14.6E %10.4f\n"
                            % tuple([node["node"] + 1] + _mesh_xyz(node["xyz"], ax)
                                    + [str(node["partner"] + 1) if node["partner"] >= 0 else "none", node["gap"],
                                       node["move_h"]]))
    return path


def _table(f, head, ints, floats):
    """Write a header line and one line per row, integers as they are, the other numbers in NUM.

    Parameters
    ----------
    f : file
        Open text file.
    head : list of str
        Column names.
    ints : ndarray, (P, a)
        Integer columns.
    floats : ndarray, (P, b)
        Float columns.

    Returns
    -------
    None
    """
    f.write(" ".join("%8s" % h for h in head[:ints.shape[1]]) + "".join("%25s" % h for h in head[ints.shape[1]:])
            + "\n")
    np.savetxt(f, np.concatenate([ints.astype(float), floats], axis=1),
               fmt=["%8d"] * ints.shape[1] + [" " + NUM] * floats.shape[1])


def _case_lines(f, case, macro_strain):
    """Write the # lines of one load case: number, given strains or forces, d1, d2 and the macro strain.

    Parameters
    ----------
    f : file
        Open text file.
    case : dict
        Load case.
    macro_strain : ndarray, (H,)
        Macro strain of the case.

    Returns
    -------
    None
    """
    f.write("\n# load case %s, macro %s %s\n" % (case["case"], {"strain": "strains", "force": "forces"}[case["kind"]],
                                                 " ".join("%.16E" % v for v in case["values"])))
    for k in ("d1", "d2"):
        if k in case:
            f.write("# %s %s\n" % (k, " ".join("%.16E" % v for v in case[k])))
    f.write("# macro strain %s\n" % " ".join("%.16E" % v for v in np.ravel(macro_strain)))


_E6, _S6 = ["e11", "e22", "e33", "2e23", "2e13", "2e12"], ["s11", "s22", "s33", "s23", "s13", "s12"]


def write_failure(path, cases, r, title=""):
    """Write the failure index and strength ratio of every load case of the failure block.

    Parameters
    ----------
    path : str
        Output file.
    cases : list of dict
        Load cases of the failure block (case, kind, values).
    r : dict
        sg_failure.msg_failure result.
    title : str
        SG input name.

    Returns
    -------
    str
        path. Per load case: one line per element (the stresses or strains averaged over the element, as SwiftComp
        reports them), the critical element, and the largest index and smallest ratio at the integration points.
    """
    with open(path, "w") as f:
        f.write("# OpenSG failure index (FI) and strength ratio (SR)%s\n" % ((": " + title) if title else ""))
        f.write("# criterion %s\n" % ", ".join("material %s %s" % (m, c) for m, c in sorted(r["criterion"].items())))
        f.write("# SR: the factor on the load that brings the FI to 1. Element values from the element means\n")
        for case, res in zip(cases, r["cases"]):
            f.write("\n# load case %s, macro %s %s\n" % (
                res["case"], {"strain": "strains", "force": "forces"}[res["kind"]],
                " ".join("%.16E" % v for v in case["values"])))
            e = res["element"]
            n = len(e["fi"])
            _table(f, ["element", "FI", "SR"], np.arange(1, n + 1)[:, None],
                   np.stack([np.asarray(e["fi"], float), np.asarray(e["sr"], float)], axis=1))
            modes = [str(m) for m in e["mode"] if m]
            if modes:
                f.write("# failure mode per element: %s\n" % " ".join(str(m) or "-" for m in e["mode"]))
            c, p = res["critical"], res["point"]
            f.write("# critical element %d, FI %.16E, SR %.16E%s\n" % (
                c["element"], c["fi"], c["sr"], (", mode %s" % c["mode"]) if c["mode"] else ""))
            f.write("# integration points: largest FI %.16E, smallest SR %.16E\n" % (
                float(np.max(p["fi"])), float(np.min(p["sr"]))))
    return path


def write_strength(path, r, kind, title=""):
    """Write the first-failure load along each macro direction, positive and negative.

    Parameters
    ----------
    path : str
        Output file.
    r : dict
        sg_failure.msg_failure result with strengths.
    kind : str
        "force" or "strain", the load kind of the strengths.
    title : str
        SG input name.

    Returns
    -------
    str
        path. Row h: the load along macro direction h (alone) at which the first element fails.
    """
    s = np.asarray(r["strengths"], float)
    with open(path, "w") as f:
        f.write("# OpenSG first-failure loads%s\n" % ((": " + title) if title else ""))
        f.write("# macro %s along one direction at a time, the load at which the first element fails, from the element"
                " means\n" % {"strain": "strains", "force": "forces"}[kind])
        _table(f, ["direction", "positive", "negative"], np.arange(1, len(s) + 1)[:, None], s)
        low = np.min(s[np.isfinite(s)]) if np.isfinite(s).any() else np.inf
        for h in np.flatnonzero(np.any(s > 1e10 * low, axis=1)):
            f.write("# direction %d: the element means carry almost no stress under this load, so no element fails "
                    "(a finer mesh across the section resolves it)\n" % (h + 1))
        modes = [m for row in r.get("strength_modes", []) for m in row if m]
        if modes:
            f.write("# failure mode (positive, negative) per direction: %s\n" % "  ".join(
                "%s,%s" % (a or "-", b or "-") for a, b in r["strength_modes"]))
    return path


def write_envelope(path, env, directions, kind, title=""):
    """Write the failure envelope in one plane of two macro loads.

    Parameters
    ----------
    path : str
        Output file.
    env : ndarray, (P, 2)
        Envelope points, sg_failure.msg_failure result "envelope".
    directions : list of int
        The two 1-based macro directions of the plane.
    kind : str
        "force" or "strain".
    title : str
        SG input name.

    Returns
    -------
    str
        path. One line per point of the envelope.
    """
    i, j = (int(d) for d in directions)
    env = np.asarray(env, float)
    with open(path, "w") as f:
        f.write("# OpenSG failure envelope%s\n" % ((": " + title) if title else ""))
        f.write("# macro %s %d and %d at first failure, the other loads zero, from the element means\n" % (
            {"strain": "strains", "force": "forces"}[kind], i, j))
        _table(f, ["point", "load%d" % i, "load%d" % j], np.arange(1, len(env) + 1)[:, None], env)
    return path


def write_dehom(path, cases, results, title=""):
    """Write the local fields of every load case as text tables.

    Parameters
    ----------
    path : str
        Output file.
    cases : list of dict
        Load cases.
    results : list of dict
        msg_dehom result, one per case.
    title : str
        SG input name.

    Returns
    -------
    str
        path. msg: solid one table per case in the SG axes, msg: shell a wall table and a through-thickness table.
    """
    with open(path, "w") as f:
        f.write("# OpenSG local fields%s\n" % ((": " + title) if title else ""))
        f.write("# strain with engineering shear, stress, at the integration points, numbers with 17 significant "
                "digits\n")
        for case, res in zip(cases, results):
            if "wall" not in res:
                _case_lines(f, case, res["macro_strain"])
                n_d = res["points"].shape[1]
                _table(f, ["point", "element", "weight"] + ["x%d" % (k + 1) for k in range(n_d)]
                       + _E6 + _S6,
                       np.stack([np.arange(1, len(res["weight"]) + 1), res["element"] + 1], axis=1),
                       np.concatenate([res["weight"][:, None], res["points"], res["strain"], res["stress"]], axis=1))
                continue
            wall = res["wall"]
            _case_lines(f, case, wall["macro_strain"])
            f.write("# wall: reference surface strains and resultants per unit length at the contour points\n")
            _table(f, ["point", "element", "weight", "x2", "x3", "e11", "e22", "2e12", "k11", "k22", "2k12", "2g13",
                       "2g23", "N11", "N22", "N12", "M11", "M22", "M12", "Q13", "Q23"],
                   np.stack([np.arange(1, len(wall["weight"]) + 1), wall["element"] + 1], axis=1),
                   np.concatenate([wall["weight"][:, None], wall["points"], wall["strain"], wall["resultant"]], axis=1))
            f.write("# through the thickness: strain and stress in the wall axes a1 a2 n, depth along n from the "
                    "reference surface\n")
            _table(f, ["point", "wall_pt", "ply", "weight", "depth", "x2", "x3"] + _E6 + _S6,
                   np.stack([np.arange(1, len(res["weight"]) + 1), res["wall_point"] + 1, res["ply"] + 1], axis=1),
                   np.concatenate([res["weight"][:, None], res["depth"][:, None], res["points"], res["strain"],
                                   res["stress"]], axis=1))
    return path


def write_nonlinear(path, r, title=""):
    """Write the nonlinear result: macro strain, F, C_T, the linear F and law, the load steps, the Newton history.

    Parameters
    ----------
    path : str
        Output file.
    r : dict
        msg_nonlinear result.
    title : str
        SG input name.

    Returns
    -------
    str
        path.
    """
    def rows(M):
        return "".join(" ".join(NUM % v for v in row) + "\n" for row in np.atleast_2d(np.asarray(M, float)))
    with open(path, "w") as f:
        f.write("# OpenSG nonlinear classical beam%s\n" % ((": " + title) if title else ""))
        f.write("# strains [eps11 k1 k2 k3], resultants [F1 M1 M2 M3], converged %s\n"
                % ("yes" if r["converged"] else "no"))
        for label, v in (("macro strain", r["eps_bar"]), ("stress resultants F", r["F"]),
                         ("tangent law C_T", r["C_T"]), ("linear F = C_lin eps", r["F_lin"]),
                         ("linear law C_lin", r["C_lin"])):
            f.write("\n# %s\n" % label)
            f.write(rows(v) if v is not None else "# none (no converged step)\n")
        f.write("\n# load steps\n%8s%s\n" % ("step", "".join("%25s" % h for h in
                                                ["eps11", "k1", "k2", "k3", "F1", "M1", "M2", "M3"])))
        for k, step in enumerate(r["steps"]):
            f.write("%8d %s\n" % (k + 1, " ".join(NUM % v for v in np.concatenate([step["eps_bar"], step["F"]]))))
        f.write("\n# Newton history\n%8s%10s%25s\n" % ("step", "iteration", "relative residual"))
        for step, it, rel in r["history"]:
            f.write("%8d%10d %s\n" % (step, it, NUM % rel))
    return path


# ---- VTU files of a dehomogenization for ParaView (VTK XML UnstructuredGrid, base64 binary, no compression)

_VTK_VERTEX = 1
_VTK_NAME = {"f8": "Float64", "i4": "Int32", "i8": "Int64", "u1": "UInt8"}


def _data_array(name, a, components=None, tuples=False):
    """One VTK DataArray: base64 of the UInt64 byte count and the little-endian bytes.

    Parameters
    ----------
    name : str
        Array name.
    a : ndarray, (n,) or (n, k)
        Values.
    components : list of str or None
        Names of the k components.
    tuples : bool
        Write NumberOfTuples (field data).

    Returns
    -------
    str
        The DataArray element.
    """
    arr = np.ascontiguousarray(a)
    arr = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
    raw = arr.tobytes()
    attr = ' type="%s" Name="%s" NumberOfComponents="%d" format="binary"' % (
        _VTK_NAME[arr.dtype.str[1:]], name, 1 if arr.ndim == 1 else arr.shape[1])
    if tuples:
        attr += ' NumberOfTuples="%d"' % arr.shape[0]
    for k, c in enumerate(components or ()):
        attr += ' ComponentName%d="%s"' % (k, c)
    return "<DataArray%s>%s</DataArray>\n" % (attr, base64.b64encode(np.array([len(raw)], "<u8").tobytes() + raw)
                                              .decode("ascii"))


def _write_grid(path, xyz, cells, types, point_data, cell_data, field_data):
    """Write one VTK XML UnstructuredGrid file.

    Parameters
    ----------
    path : str
        Output file.
    xyz : ndarray, (V, 3)
        Points.
    cells : list of ndarray
        Node arrays in VTK order.
    types : ndarray, (E,)
        VTK cell types.
    point_data, cell_data : dict
        {name: (array, component names or None)}.
    field_data : dict
        {name: array}.

    Returns
    -------
    str
        path.
    """
    sizes = np.array([len(c) for c in cells], np.int64)
    with open(path, "w") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian"'
                ' header_type="UInt64">\n<UnstructuredGrid>\n')
        if field_data:
            f.write("<FieldData>\n")
            for name, arr in field_data.items():
                f.write(_data_array(name, np.asarray(arr, np.float64).ravel(), tuples=True))
            f.write("</FieldData>\n")
        f.write('<Piece NumberOfPoints="%d" NumberOfCells="%d">\n' % (len(xyz), len(cells)))
        for tag, data in (("PointData", point_data), ("CellData", cell_data)):
            f.write("<%s>\n" % tag)
            for name, (arr, comp) in data.items():
                f.write(_data_array(name, arr, comp))
            f.write("</%s>\n" % tag)
        f.write("<Points>\n" + _data_array("Points", np.asarray(xyz, np.float64)) + "</Points>\n<Cells>\n")
        f.write(_data_array("connectivity", np.concatenate(cells).astype(np.int64)))
        f.write(_data_array("offsets", np.cumsum(sizes)))
        f.write(_data_array("types", np.asarray(types, np.uint8)))
        f.write("</Cells>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n")
    return path


def _vtk_cells(cells, dim):
    """Elements in VTK node order and their VTK types.

    Parameters
    ----------
    cells : list of list of int
        Element nodes, gmsh order.
    dim : int
        Element dimension.

    Returns
    -------
    cells_vtk : list of ndarray
        Element nodes in VTK order.
    types : ndarray, (E,)
        VTK cell types.

    Raises
    ------
    MeshError
        For an element with no VTK cell.
    """
    cells_vtk, types = [], []
    for c in cells:
        vtk_type, order = element(dim, len(c), "vtk")["vtk"]
        c = np.asarray(c, np.int64)
        cells_vtk.append(c if order is None else c[order])
        types.append(vtk_type)
    return cells_vtk, np.array(types)


def _tensor(v, half):
    """Symmetric tensor of Voigt values.

    Parameters
    ----------
    v : array_like, (P, 6)
        Order 11 22 33 23 13 12.
    half : float
        0.5 for engineering shear strain, 1 for stress.

    Returns
    -------
    ndarray, (P, 3, 3)
        Symmetric tensor.
    """
    v_pk = np.asarray(v, float)
    T_pij = np.empty(v_pk.shape[:-1] + (3, 3))
    for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))):
        T_pij[..., i, j] = T_pij[..., j, i] = v_pk[..., k] * (1.0 if k < 3 else half)
    return T_pij


def _voigt(T, half):
    """Voigt values of a symmetric tensor.

    Parameters
    ----------
    T : ndarray, (P, 3, 3)
        Symmetric tensor.
    half : float
        As in _tensor.

    Returns
    -------
    ndarray, (P, 6)
        Order 11 22 33 23 13 12.
    """
    return np.stack([T[..., 0, 0], T[..., 1, 1], T[..., 2, 2], T[..., 1, 2] / half, T[..., 0, 2] / half,
                     T[..., 0, 1] / half], -1)


def _to_axes(A, strain, stress):
    """Turn strain and stress into new axes, A^T T A.

    Parameters
    ----------
    A : ndarray, (P, 3, 3)
        Columns: the new axes in the old axes.
    strain, stress : array_like, (P, 6)
        In the old axes, engineering shear strain.

    Returns
    -------
    tuple of ndarray
        (strain, stress), (P, 6) each, in the new axes.
    """
    return tuple(_voigt(np.einsum("pki,pkl,plj->pij", A, _tensor(v, h), A), h)
                 for v, h in ((strain, 0.5), (stress, 1.0)))


def _ply_turn(t):
    """Rotation about axis 3 by ply angles, the stress rotation of sg_utilities.rotate_C in tensor form.

    Parameters
    ----------
    t : array_like, (n,)
        Ply angles in degrees.

    Returns
    -------
    ndarray, (n, 3, 3)
        Rotation matrices.
    """
    theta = np.deg2rad(np.asarray(t, float))
    c, s, z, o = np.cos(theta), np.sin(theta), np.zeros_like(theta), np.ones_like(theta)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def _gauss_to_nodes(phi_qn, g_eqc, x_eq, x_en):
    """Element Gauss values carried to the element nodes.

    Q >= N: least-squares fit in the element basis. Q < N (line elements): the polynomial of degree Q - 1 through the
    Gauss values.

    Parameters
    ----------
    phi_qn : ndarray, (Q, N)
        Basis at the Gauss points.
    g_eqc : ndarray, (E, Q, c)
        Gauss values.
    x_eq : ndarray, (E, Q, d)
        Gauss points.
    x_en : ndarray, (E, N, d)
        Element nodes.

    Returns
    -------
    ndarray, (E, N, c)
        Values at the element nodes.

    Raises
    ------
    MeshError
        When Q < N and the element is not a line element.
    """
    n_q, n_n = phi_qn.shape
    if n_q >= n_n:
        return np.einsum("nq,eqc->enc", np.linalg.pinv(phi_qn), g_eqc)
    if x_eq.shape[-1] != 1:
        raise MeshError("a %d-node element with %d Gauss points is not a line element" % (n_n, n_q))
    lo_e, hi_e = x_en[..., 0].min(axis=1), x_en[..., 0].max(axis=1)
    mid_e, half_e = 0.5 * (lo_e + hi_e), 0.5 * (hi_e - lo_e)
    t_eq, t_en = (x_eq[..., 0] - mid_e[:, None]) / half_e[:, None], (x_en[..., 0] - mid_e[:, None]) / half_e[:, None]
    k_p = np.arange(n_q)
    coef_eqc = np.linalg.solve(t_eq[..., None] ** k_p, g_eqc)
    return np.einsum("enk,ekc->enc", t_en[..., None] ** k_p, coef_eqc)


def _solid_files(main, gauss, sg, r):
    """Write the two VTU files of one msg: solid dehomogenization result.

    Parameters
    ----------
    main : str
        Mesh file: nodal averages, material id and material axes of each element.
    gauss : str
        Gauss file: one vertex per integration point, fields in the SG and material axes.
    sg : SG
        SG, msg: solid.
    r : dict
        One result of dehom_solid.

    Returns
    -------
    tuple of str
        (main, gauss).

    Raises
    ------
    InputError
        When the result points do not follow the element order of sg_mesh.build_batches.
    """
    from opensg.sg_mesh import build_batches
    from opensg.sg_utilities import elem_rotation_from_yaml, ply_angles_used
    n_sg = int(sg.dim)
    nodes = np.asarray(sg.nodes, float)[:, :n_sg]
    xyz = np.zeros((len(nodes), 3))
    xyz[:, 3 - n_sg:] = nodes
    mat_id = np.asarray(sg.mat_id, np.int64)
    n_e = len(mat_id)
    M_eij = (np.broadcast_to(np.eye(3), (n_e, 3, 3)) if sg.orientation is None
             else elem_rotation_from_yaml(sg.orientation).reshape(n_e, 3, 3))
    ang = ply_angles_used(sg)[0]
    A_eij = np.einsum("eki,ekj->eij", M_eij, _ply_turn([ang[int(m)] for m in mat_id]))
    # nodal averages: Gauss values fitted to the element nodes, then averaged with the element measures as weights
    elem_p = np.asarray(r["element"], np.int64)
    g_pc = np.concatenate([r["strain"], r["stress"]], axis=1)
    w_p = np.asarray(r["weight"], float)
    x_pd = np.asarray(r["points"], float)
    acc_nc, wsum_n, off = np.zeros((len(nodes), 12)), np.zeros(len(nodes)), 0
    for b in build_batches(sg.cells, nodes, n_sg):
        phi = np.asarray(b["phi_qn"])
        n_b, n_q = len(b["idx"]), phi.shape[0]
        sl = slice(off, off + n_b * n_q)
        off += n_b * n_q
        if not np.array_equal(elem_p[sl], np.repeat(b["idx"], n_q)):
            raise InputError("the dehomogenization points are not in the element order of sg_mesh.build_batches")
        cells_b = np.asarray(b["cells"]).astype(np.int64)
        nodal = _gauss_to_nodes(phi, g_pc[sl].reshape(n_b, n_q, 12), x_pd[sl].reshape(n_b, n_q, n_sg),
                                nodes[cells_b])
        vol_b = w_p[sl].reshape(n_b, n_q).sum(axis=1)
        np.add.at(acc_nc, cells_b, vol_b[:, None, None] * nodal)
        np.add.at(wsum_n, cells_b, np.broadcast_to(vol_b[:, None], cells_b.shape))
    if off != len(elem_p):
        raise InputError("the dehomogenization result has %d points, the SG mesh %d" % (len(elem_p), off))
    acc_nc = np.divide(acc_nc, wsum_n[:, None], out=np.zeros_like(acc_nc), where=wsum_n[:, None] > 0)
    point_data = {"strain": (acc_nc[:, :6], _E6), "stress": (acc_nc[:, 6:], _S6)}
    if r.get("displacement") is not None:
        point_data = {"displacement": (np.asarray(r["displacement"], float).reshape(len(nodes), 3), None),
                      **point_data}
    cells, types = _vtk_cells(sg.cells, n_sg)
    cell_data = {"material": (mat_id.astype(np.int32), None)}
    for k in range(3):
        cell_data["e%d" % (k + 1)] = (A_eij[:, :, k], None)
    field = {"macro_strain": r["macro_strain"]}
    _write_grid(main, xyz, cells, types, point_data, cell_data, field)
    pts = np.zeros((len(elem_p), 3))
    pts[:, 3 - n_sg:] = np.asarray(r["points"], float)
    e_m, s_m = _to_axes(A_eij[elem_p], r["strain"], r["stress"])
    gauss_data = {"element": ((elem_p + 1).astype(np.int64), None),
                  "material": (mat_id[elem_p].astype(np.int32), None),
                  "weight": (w_p, None), "strain": (np.asarray(r["strain"], float), _E6),
                  "stress": (np.asarray(r["stress"], float), _S6), "strain_material": (e_m, _E6),
                  "stress_material": (s_m, _S6)}
    _write_grid(gauss, pts, list(np.arange(len(elem_p))[:, None]), np.full(len(elem_p), _VTK_VERTEX), gauss_data, {},
                field)
    return main, gauss


_WALL_E8 = ["e11", "e22", "2e12", "k11", "k22", "2k12", "2g13", "2g23"]
_WALL_N8 = ["N11", "N22", "N12", "M11", "M22", "M12", "Q13", "Q23"]


def _wall_nodes(cells, wall, n_node):
    """Wall strain, resultant and points at the contour nodes, averaged over the elements with arc-length weights.

    Parameters
    ----------
    cells : array_like, (E, nl)
        Line elements, gmsh order.
    wall : dict
        Step-1 dict of dehom_shell, nl contour Gauss points per element, element by element.
    n_node : int
        Number of nodes.

    Returns
    -------
    ndarray, (n_node, 18)
        Wall strain (8), resultant (8), points (2).
    """
    from opensg.sg_mesh import line_order
    c_en = line_order(cells)
    n_e, nl = c_en.shape
    g_q = np.polynomial.legendre.leggauss(nl)[0]
    k_p = np.arange(nl)
    I_nq = np.linalg.solve((g_q[:, None] ** k_p).T, (np.linspace(-1.0, 1.0, nl)[:, None] ** k_p).T).T
    v_eqc = np.concatenate([wall["strain"], wall["resultant"], wall["points"]], axis=1).reshape(n_e, nl, 18)
    length_e = np.asarray(wall["weight"], float).reshape(n_e, nl).sum(axis=1)
    acc_nc, wsum_n = np.zeros((n_node, 18)), np.zeros(n_node)
    np.add.at(acc_nc, c_en, length_e[:, None, None] * np.einsum("nq,eqc->enc", I_nq, v_eqc))
    np.add.at(wsum_n, c_en, np.broadcast_to(length_e[:, None], c_en.shape))
    return np.divide(acc_nc, wsum_n[:, None], out=np.zeros_like(acc_nc), where=wsum_n[:, None] > 0)


def _shell_files(main, gauss, sg, r):
    """Write the two VTU files of one msg: shell (line elements) dehomogenization result.

    Parameters
    ----------
    main : str
        Mesh file: contour nodes with the wall strain and resultant.
    gauss : str
        Through-thickness points with strain and stress in the mesh, wall and material axes.
    sg : SG
        SG, msg: shell.
    r : dict
        One result of dehom_shell.

    Returns
    -------
    tuple of str
        (main, gauss).
    """
    from opensg.sg_utilities import element_sections
    nodes = np.asarray(sg.nodes, float)[:, :3]
    ax = int(np.argmin(np.ptp(nodes, axis=0)))
    perm = [ax] + [k for k in range(3) if k != ax]
    P_ij = np.zeros((3, 3))
    P_ij[perm, np.arange(3)] = 1.0                    # columns: the axes (beam axis, section 1, section 2) in mesh axes
    sec_e = element_sections(sg)
    frame_eij = np.asarray(sg.orientation, float).reshape(-1, 3, 3)
    cells, types = _vtk_cells(sg.cells, 1)
    cell_data = {"section": ((sec_e + 1).astype(np.int32), None)}
    for k in range(3):
        cell_data["e%d" % (k + 1)] = (frame_eij[:, k], None)
    wall = r["wall"]
    wall_nc = _wall_nodes(sg.cells, wall, len(nodes))
    point_data = {"wall_strain": (wall_nc[:, :8], _WALL_E8), "wall_resultant": (wall_nc[:, 8:16], _WALL_N8)}
    if r.get("displacement") is not None:
        point_data["displacement"] = (np.asarray(r["displacement"], float).reshape(len(nodes), -1)[:, :3], None)
    field = {"macro_strain": wall["macro_strain"]}
    _write_grid(main, nodes, cells, types, point_data, cell_data, field)
    wp_r = np.asarray(r["wall_point"], np.int64)
    ply_r = np.asarray(r["ply"], np.int64)
    sec_r = sec_e[np.asarray(wall["element"], np.int64)[wp_r]]
    t_r = [float(sg.sections[s]["layup"][p][2]) for s, p in zip(sec_r, ply_r)]
    pts = np.zeros((len(wp_r), 3))
    pts[:, ax] = nodes[:, ax].mean()
    pts[:, perm[1:]] = np.asarray(r["points"], float)
    A_rij = np.einsum("ij,pkj->pik", P_ij, np.asarray(wall["frame"], float)[wp_r])   # wall axes in mesh axes, P F^T
    e_g, s_g = _to_axes(np.transpose(A_rij, (0, 2, 1)), r["strain"], r["stress"])
    e_m, s_m = _to_axes(_ply_turn(t_r), r["strain"], r["stress"])
    gauss_data = {"wall_point": ((wp_r + 1).astype(np.int64), None), "section": ((sec_r + 1).astype(np.int32), None),
                  "ply": ((ply_r + 1).astype(np.int32), None), "depth": (np.asarray(r["depth"], float), None),
                  "weight": (np.asarray(r["weight"], float), None), "strain": (e_g, _E6), "stress": (s_g, _S6),
                  "strain_wall": (np.asarray(r["strain"], float), _E6),
                  "stress_wall": (np.asarray(r["stress"], float), _S6),
                  "strain_material": (e_m, _E6), "stress_material": (s_m, _S6)}
    _write_grid(gauss, pts, list(np.arange(len(wp_r))[:, None]), np.full(len(wp_r), _VTK_VERTEX), gauss_data, {},
                field)
    return main, gauss


def write_vtu(path, sg, fields, cases=None):
    """Write the ParaView files of a dehomogenization, one pair per load case.

    Parameters
    ----------
    path : str
        <base>.vtu.
    sg : SG
        SG the dehomogenization ran on.
    fields : list of dict or dict
        msg_dehom result, one dict writes <base>.vtu and <base>_gauss.vtu.
    cases : list of dict or None
        Load cases of fields, their ids name the files.

    Returns
    -------
    list of tuple of str
        (main, gauss) paths per load case: <base>_<case>.vtu (mesh, element ids and axes, nodal averages,
        displacement when the result has one) and <base>_<case>_gauss.vtu (one vertex per integration point).
    """
    base = path[:-4] if path.endswith(".vtu") else path
    if isinstance(fields, dict):
        runs = [(base, fields)]
    else:
        ids = [str(c["case"]) for c in cases] if cases is not None else [str(k + 1) for k in range(len(fields))]
        ids = ["".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in s) for s in ids]
        runs = [("%s_%s" % (base, s), res) for s, res in zip(ids, fields)]
    write = _shell_files if "wall" in runs[0][1] else _solid_files
    return [write(b + ".vtu", b + "_gauss.vtu", sg, res) for b, res in runs]
