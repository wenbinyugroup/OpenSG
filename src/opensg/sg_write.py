"""sg_write.py -- the files of an opensg run: the .out of a homogenization in the SwiftComp .K layout, the .ech echo
file of its periodicity, the local fields of a dehomogenization and the result of a nonlinear run as text tables,
and the VTU files of a dehomogenization for ParaView.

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
r:             sg_nonlinear.msg_nonlinear result (dict)
sg:            SG dict of sg_utilities.read_sg, the one the dehomogenization ran on (dict)
fields:        sg_dehom.msg_dehom result: a list with one dict per load case, or one dict (list | dict)
"""
import base64

import numpy as np

from opensg.sg_constraints import ADJUST_H, ADJUST_SHARE, PERIODIC_RTOL
from opensg.sg_utilities import elastic_constants


NUM = "%24.16E"         # number format of the text tables: 17 significant digits, every double reads back bit for bit


def knum(v):
    """In:  v float.  Out: str of 19 chars, '%.7E' with a 3-digit exponent."""
    m, e = ("%.7E" % v).split("E")
    return "%19s" % ("%sE%s%03d" % (m, e[0], abs(int(e))))


def _write_rows(f, M):
    for row in np.asarray(M, float):
        f.write("".join(knum(v) for v in row) + "\n")


def _write_thermal(f, thermal):
    """In:  f open file, thermal.  Out: the thermal stress resultant and thermal strain blocks."""
    for title, labels, vals in (
            ("Thermal Stress Resultants", thermal["resultant_labels"],
             thermal["resultants"]),
            ("Thermal Strains", thermal["strain_labels"],
             thermal["strains"])):
        f.write("\n The Effective %s per Unit Temperature Change\n"
                " ----------------------------------------------------------\n"
                % title)
        for lbl, v in zip(labels, np.asarray(vals, float).ravel()):
            f.write("  %-9s=%s\n" % (lbl, knum(v)))


def _write_conductivity(f, conductivity):
    """In:  f open file, conductivity.  Out: the conductivity block."""
    f.write("\n The Effective Thermal Conductivity\n"
            " ----------------------------------------------------------\n")
    _write_rows(f, np.asarray(conductivity, float).reshape(3, 3))


def _write_mass(f, mass):
    """In:  f open file, mass.  Out: the mass block as SwiftComp writes it: beam and plate the 6 x 6 mass matrix, the
    mass center and the inertia about it, solid the density."""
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
        f.write(" The principal inertial axes rotated from the user coordinate system by%s degrees\n"
                % knum(mass["angle"]))
        f.write(" Mass-Weighted Radius of Gyration%s\n" % knum(mass["gyration_radius"]))
    else:
        f.write("\n Mass Center Location%s\n" % knum(mass["mass_center"]))
        f.write(" Mass per unit area%s\n" % knum(mass["mass_per_area"]))
        f.write(" Mass moments of inertia i11=i22%s\n" % knum(mass["i11"]))


def _run_lines(date, solver):
    """In:  date, solver.  Out: str, the lines under the banner, one per given value ('' when both are None)."""
    return "".join(" %-8s%s\n" % (k, v) for k, v in (("Date:", date), ("Solver:", solver)) if v is not None)


def write_sc_K(path, C, solve_time=None, model="", constants=True, name="",
               cte=None, thermal=None, conductivity=None, mass=None, date=None, solver=None):
    """In:  path, C, solve_time, model, constants, name, cte, thermal, conductivity, mass, date, solver.
    Out: the .out file: banner, date and solver, stiffness, compliance, then thermal (plate, beam) or constants,
    CTE, conductivity (solid), then the mass, then the run time."""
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
            if thermal is not None:
                _write_thermal(f, thermal)
            if mass is not None:
                _write_mass(f, mass)
            if solve_time is not None:
                f.write("\n Time taken: %.2f sec\n" % solve_time)
            return
        f.write("\n The Engineering Constants (Approximated as Orthotropic)\n"
                " ----------------------------------------------------------\n")
        ec, _ = elastic_constants(C)
        for k in ("E1", "E2", "E3", "G12", "G13", "G23", "nu12", "nu13",
                  "nu23"):
            f.write("  %-4s=%s\n" % (k, knum(ec[k])))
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


def write_conductivity_out(path, conductivity, solve_time=None, model="", date=None, solver=None):
    """In:  path, conductivity, solve_time, model, date, solver.
    Out: the .out of a conduction-only run (banner, date and solver, conductivity, run time)."""
    Kc = np.asarray(conductivity, float).reshape(3, 3)
    if not np.isfinite(Kc).all():
        raise SystemExit(
            "the computed conductivity contains NON-FINITE entries --"
            " refusing to write %s (a disconnected or singular mesh?)"
            % path)
    with open(path, "w") as f:
        f.write(" OpenSG %s\n%s" % (model, _run_lines(date, solver)))
        _write_conductivity(f, Kc)
        if solve_time is not None:
            f.write("\n Time taken: %.2f sec\n" % solve_time)


def _mesh_xyz(v, mesh_axes):
    """In: v (d,) coordinates in point columns, mesh_axes (d,).  Out: [x1, x2, x3] in the yaml mesh axes."""
    out = [0.0, 0.0, 0.0]
    for k, a in enumerate(mesh_axes):
        out[a] = v[k]
    return out


def write_ech(path, report, title=""):
    """In:  path, report, title.  Out: path, the echo file with the decision of every macro direction and every
    adjusted or unmatched node (1-based ids, coordinates in the yaml mesh axes)."""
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
                for r in rep["adjusted"]:
                    f.write("  %10d %14.6E %14.6E %14.6E %14.6E %14.6E %14.6E %10d %14.6E %10.4f\n"
                            % tuple([r["node"] + 1] + _mesh_xyz(r["xyz"], ax) + _mesh_xyz(r["new"], ax)
                                    + [r["partner"] + 1, r["gap"], r["move_h"]]))
            if rep["unmatched"]:
                f.write("\n %s unmatched nodes (%d)\n" % (rep["name"], len(rep["unmatched"])))
                f.write("        node             x1             x2             x3    partner            gap"
                        "     gap/h\n")
                for r in rep["unmatched"]:
                    f.write("  %10d %14.6E %14.6E %14.6E %10s %14.6E %10.4f\n"
                            % tuple([r["node"] + 1] + _mesh_xyz(r["xyz"], ax)
                                    + [str(r["partner"] + 1) if r["partner"] >= 0 else "none", r["gap"],
                                       r["move_h"]]))
    return path


def _table(f, head, ints, floats):
    """In:  f open file, head column names, ints (P, a) integer columns, floats (P, b).  Out: the header line and one
    line per row, integers as they are, the other numbers in NUM."""
    f.write(" ".join("%8s" % h for h in head[:ints.shape[1]]) + "".join("%25s" % h for h in head[ints.shape[1]:])
            + "\n")
    np.savetxt(f, np.concatenate([ints.astype(float), floats], axis=1),
               fmt=["%8d"] * ints.shape[1] + [" " + NUM] * floats.shape[1])


def _case_lines(f, case, macro_strain):
    f.write("\n# case %s  kind %s  values %s\n" % (case["case"], case["kind"],
                                                  " ".join("%.16E" % v for v in case["values"])))
    for k in ("d1", "d2"):
        if k in case:
            f.write("# %s %s\n" % (k, " ".join("%.16E" % v for v in case[k])))
    f.write("# macro strain %s\n" % " ".join("%.16E" % v for v in np.ravel(macro_strain)))


_E6, _S6 = ["e11", "e22", "e33", "2e23", "2e13", "2e12"], ["s11", "s22", "s33", "s23", "s13", "s12"]


def write_dehom(path, cases, results, title=""):
    """In:  path, cases, results, title.  Out: path, the local fields of every load case as text tables: a # line with
    the load and the macro strain, then a header line and one line per point (1-based ids). msg: solid one table
    in the SG axes. msg: shell two tables: the wall (reference surface strains and resultants per unit length at
    the contour points) and the through-thickness points (strain and stress in the wall axes a1 a2 n)."""
    with open(path, "w") as f:
        f.write("# OpenSG local fields%s\n" % ((": " + title) if title else ""))
        f.write("# strain with engineering shear, stress, at the integration points, numbers with 17 significant "
                "digits\n")
        for case, r in zip(cases, results):
            if "wall" not in r:
                _case_lines(f, case, r["macro_strain"])
                d = r["points"].shape[1]
                _table(f, ["point", "element", "weight"] + ["x%d" % (k + 1) for k in range(d)]
                       + _E6 + _S6,
                       np.stack([np.arange(1, len(r["weight"]) + 1), r["element"] + 1], axis=1),
                       np.concatenate([r["weight"][:, None], r["points"], r["strain"], r["stress"]], axis=1))
                continue
            w = r["wall"]
            _case_lines(f, case, w["macro_strain"])
            f.write("# wall: reference surface strains and resultants per unit length at the contour points\n")
            _table(f, ["point", "element", "weight", "x2", "x3", "e11", "e22", "2e12", "k11", "k22", "2k12", "2g13",
                       "2g23", "N11", "N22", "N12", "M11", "M22", "M12", "Q13", "Q23"],
                   np.stack([np.arange(1, len(w["weight"]) + 1), w["element"] + 1], axis=1),
                   np.concatenate([w["weight"][:, None], w["points"], w["strain"], w["resultant"]], axis=1))
            f.write("# through the thickness: strain and stress in the wall axes a1 a2 n, depth along n from the "
                    "reference surface\n")
            _table(f, ["point", "wall_pt", "ply", "weight", "depth", "x2", "x3"] + _E6 + _S6,
                   np.stack([np.arange(1, len(r["weight"]) + 1), r["wall_point"] + 1, r["ply"] + 1], axis=1),
                   np.concatenate([r["weight"][:, None], r["depth"][:, None], r["points"], r["strain"],
                                   r["stress"]], axis=1))
    return path


def write_nonlinear(path, r, title=""):
    """In:  path, r, title.  Out: path, the nonlinear result: the macro strain, the stress resultants F, the tangent law
    C_T at the last converged state, the linear F and law for comparison, each load step, the Newton history."""
    def rows(M):
        return "".join(" ".join(NUM % v for v in row) + "\n" for row in np.atleast_2d(np.asarray(M, float)))
    with open(path, "w") as f:
        f.write("# OpenSG nonlinear classical beam%s\n" % ((": " + title) if title else ""))
        f.write("# strains [eps11 k1 k2 k3], resultants [F1 M1 M2 M3], converged %s\n"
                % ("yes" if r["converged"] else "no"))
        for name, v in (("macro strain", r["eps_bar"]), ("stress resultants F", r["F"]),
                        ("tangent law C_T", r["C_T"]), ("linear F = C_lin eps", r["F_lin"]),
                        ("linear law C_lin", r["C_lin"])):
            f.write("\n# %s\n" % name)
            f.write(rows(v) if v is not None else "# none (no converged step)\n")
        f.write("\n# load steps\n%8s%s\n" % ("step", "".join("%25s" % h for h in
                                                ["eps11", "k1", "k2", "k3", "F1", "M1", "M2", "M3"])))
        for k, s in enumerate(r["steps"]):
            f.write("%8d %s\n" % (k + 1, " ".join(NUM % v for v in np.concatenate([s["eps_bar"], s["F"]]))))
        f.write("\n# Newton history\n%8s%10s%25s\n" % ("step", "iteration", "relative residual"))
        for step, it, rel in r["history"]:
            f.write("%8d%10d %s\n" % (step, it, NUM % rel))
    return path


# ---- VTU files of a dehomogenization for ParaView (VTK XML UnstructuredGrid, base64 binary, no compression)

# VTK cell type and the gmsh -> VTK node order (None = the same order) of each element, keyed (element dimension,
# nodes). The 4- and 5-node lines are VTK_CUBIC_LINE and VTK_LAGRANGE_CURVE: two ends, then the inner nodes.
_VTK_CELL = {(1, 2): (3, None), (1, 3): (21, None), (1, 4): (35, None), (1, 5): (68, None),
             (2, 3): (5, None), (2, 4): (9, None), (2, 6): (22, None), (2, 8): (23, None), (2, 9): (28, None),
             (3, 4): (10, None), (3, 8): (12, None), (3, 10): (24, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8])}
_VTK_VERTEX = 1
_VTK_NAME = {"f8": "Float64", "i4": "Int32", "i8": "Int64", "u1": "UInt8"}


def _data_array(name, a, components=None, tuples=False):
    """In:  name, a (n,) or (n, k) array, components names of the k components or None, tuples write
         NumberOfTuples (field data).  Out: str, one DataArray: base64 of the UInt64 byte count and the
         little-endian bytes."""
    a = np.ascontiguousarray(a)
    a = a.astype(a.dtype.newbyteorder("<"), copy=False)
    raw = a.tobytes()
    attr = ' type="%s" Name="%s" NumberOfComponents="%d" format="binary"' % (
        _VTK_NAME[a.dtype.str[1:]], name, 1 if a.ndim == 1 else a.shape[1])
    if tuples:
        attr += ' NumberOfTuples="%d"' % a.shape[0]
    for k, c in enumerate(components or ()):
        attr += ' ComponentName%d="%s"' % (k, c)
    return "<DataArray%s>%s</DataArray>\n" % (attr, base64.b64encode(np.array([len(raw)], "<u8").tobytes() + raw)
                                              .decode("ascii"))


def _write_grid(path, xyz, cells, types, point_data, cell_data, field_data):
    """In:  path, xyz (V, 3), cells list of node arrays in VTK order, types (E,) VTK cell types, point_data and
         cell_data {name: (array, component names or None)}, field_data {name: array}.  Out: path."""
    sizes = np.array([len(c) for c in cells], np.int64)
    with open(path, "w") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian"'
                ' header_type="UInt64">\n<UnstructuredGrid>\n')
        if field_data:
            f.write("<FieldData>\n")
            for name, a in field_data.items():
                f.write(_data_array(name, np.asarray(a, np.float64).ravel(), tuples=True))
            f.write("</FieldData>\n")
        f.write('<Piece NumberOfPoints="%d" NumberOfCells="%d">\n' % (len(xyz), len(cells)))
        for tag, data in (("PointData", point_data), ("CellData", cell_data)):
            f.write("<%s>\n" % tag)
            for name, (a, comp) in data.items():
                f.write(_data_array(name, a, comp))
            f.write("</%s>\n" % tag)
        f.write("<Points>\n" + _data_array("Points", np.asarray(xyz, np.float64)) + "</Points>\n<Cells>\n")
        f.write(_data_array("connectivity", np.concatenate(cells).astype(np.int64)))
        f.write(_data_array("offsets", np.cumsum(sizes)))
        f.write(_data_array("types", np.asarray(types, np.uint8)))
        f.write("</Cells>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n")
    return path


def _vtk_cells(cells, dim):
    """In:  cells list of node lists (gmsh order), dim element dimension.  Out: (cells in VTK order, types (E,))."""
    out, types = [], []
    for c in cells:
        key = (dim, len(c))
        if key not in _VTK_CELL:
            raise ValueError("no VTK cell for a %d-D element with %d nodes" % key)
        t, order = _VTK_CELL[key]
        c = np.asarray(c, np.int64)
        out.append(c if order is None else c[order])
        types.append(t)
    return out, np.array(types)


def _tensor(v, half):
    """In:  v (P, 6) order 11 22 33 23 13 12, half 0.5 for engineering shear strain, 1 for stress.
    Out: (P, 3, 3) symmetric tensor."""
    v = np.asarray(v, float)
    T = np.empty(v.shape[:-1] + (3, 3))
    for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))):
        T[..., i, j] = T[..., j, i] = v[..., k] * (1.0 if k < 3 else half)
    return T


def _voigt(T, half):
    """In:  T (P, 3, 3), half as in _tensor.  Out: (P, 6) order 11 22 33 23 13 12."""
    return np.stack([T[..., 0, 0], T[..., 1, 1], T[..., 2, 2], T[..., 1, 2] / half, T[..., 0, 2] / half,
                     T[..., 0, 1] / half], -1)


def _to_axes(A, strain, stress):
    """In:  A (P, 3, 3) columns the new axes in the old axes, strain, stress (P, 6) in the old axes.
    Out: (strain, stress) (P, 6) in the new axes, A^T T A."""
    return tuple(_voigt(np.einsum("pki,pkl,plj->pij", A, _tensor(v, h), A), h)
                 for v, h in ((strain, 0.5), (stress, 1.0)))


def _ply_turn(t):
    """In:  t (n,) ply angles in degrees.  Out: (n, 3, 3) rotation about axis 3 by t, the stress rotation of
    sg_utilities.rotate_C in tensor form (sigma -> Q sigma Q^T)."""
    th = np.deg2rad(np.asarray(t, float))
    c, s, z, o = np.cos(th), np.sin(th), np.zeros_like(th), np.ones_like(th)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def _gauss_to_nodes(phi_qn, g_eqc, x_eq, x_en):
    """In:  phi_qn (Q, N) basis at the Gauss points, g_eqc (E, Q, c) Gauss values, x_eq (E, Q, d) Gauss points,
         x_en (E, N, d) element nodes.  Out: (E, N, c) values at the element nodes. Q >= N: the least-squares fit in
    the element basis. Q < N (the 5-node line, 4 Gauss points): the polynomial of degree Q - 1 through the Gauss
    values along the element, which holds the cubic strain of a quartic displacement exactly."""
    Q, N = phi_qn.shape
    if Q >= N:
        return np.einsum("nq,eqc->enc", np.linalg.pinv(phi_qn), g_eqc)
    if x_eq.shape[-1] != 1:
        raise ValueError("a %d-node element with %d Gauss points is not a line element" % (N, Q))
    lo, hi = x_en[..., 0].min(axis=1), x_en[..., 0].max(axis=1)
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    t_eq, t_en = (x_eq[..., 0] - mid[:, None]) / half[:, None], (x_en[..., 0] - mid[:, None]) / half[:, None]
    k_p = np.arange(Q)
    coef = np.linalg.solve(t_eq[..., None] ** k_p, g_eqc)               # (E, Q, c)
    return np.einsum("enk,ekc->enc", t_en[..., None] ** k_p, coef)


def _solid_files(main, gauss, sg, r):
    """In:  main, gauss paths, sg (msg: solid), r one msg_dehom result of dehom_solid.
    Out: (main, gauss). Coordinates in the SG axes x1 x2 x3 of the solver: a 2-D SG lies in the plane x1 = 0 (its
    node columns are x2 x3), a 1-D SG on the x3 axis. Material axes of an element: its yaml frame turned by the ply
    angle of its material, A = M^T Q(t), so that C_ess = T(A) C_m T(A)^T as sg_utilities builds it."""
    from opensg.sg_mesh import build_batches
    from opensg.sg_utilities import elem_rotation_from_yaml, ply_angles_used
    n_sg = int(sg["dim"])
    nodes = np.asarray(sg["nodes"], float)[:, :n_sg]
    xyz = np.zeros((len(nodes), 3))
    xyz[:, 3 - n_sg:] = nodes
    mat_id = np.asarray(sg["mat_id"], np.int64)
    E = len(mat_id)
    M = (np.broadcast_to(np.eye(3), (E, 3, 3)) if sg.get("orientation") is None
         else elem_rotation_from_yaml(sg["orientation"]).reshape(E, 3, 3))
    ang = ply_angles_used(sg)[0]
    A = np.einsum("eki,ekj->eij", M, _ply_turn([ang[int(m)] for m in mat_id]))
    # nodal averages: each element's Gauss values fitted to its nodes (_gauss_to_nodes), then the element values at a
    # node averaged with the element measures as weights
    el = np.asarray(r["element"], np.int64)
    g = np.concatenate([r["strain"], r["stress"]], axis=1)
    w = np.asarray(r["weight"], float)
    x_pd = np.asarray(r["points"], float)
    acc, wsum, off = np.zeros((len(nodes), 12)), np.zeros(len(nodes)), 0
    for b in build_batches(sg["cells"], nodes, n_sg):
        phi = np.asarray(b["phi_qn"])
        n_e, Q = len(b["idx"]), phi.shape[0]
        sl = slice(off, off + n_e * Q)
        off += n_e * Q
        if not np.array_equal(el[sl], np.repeat(b["idx"], Q)):
            raise ValueError("the dehomogenization points are not in the element order of sg_mesh.build_batches")
        cells_b = np.asarray(b["cells"]).astype(np.int64)
        nodal = _gauss_to_nodes(phi, g[sl].reshape(n_e, Q, 12), x_pd[sl].reshape(n_e, Q, n_sg), nodes[cells_b])
        vol = w[sl].reshape(n_e, Q).sum(axis=1)
        np.add.at(acc, cells_b, vol[:, None, None] * nodal)
        np.add.at(wsum, cells_b, np.broadcast_to(vol[:, None], cells_b.shape))
    if off != len(el):
        raise ValueError("the dehomogenization result has %d points, the SG mesh %d" % (len(el), off))
    acc = np.divide(acc, wsum[:, None], out=np.zeros_like(acc), where=wsum[:, None] > 0)
    point_data = {"strain": (acc[:, :6], _E6), "stress": (acc[:, 6:], _S6)}
    if r.get("displacement") is not None:
        point_data = {"displacement": (np.asarray(r["displacement"], float).reshape(len(nodes), 3), None),
                      **point_data}
    cells, types = _vtk_cells(sg["cells"], n_sg)
    cell_data = {"material": (mat_id.astype(np.int32), None)}
    for k in range(3):
        cell_data["e%d" % (k + 1)] = (A[:, :, k], None)
    field = {"macro_strain": r["macro_strain"]}
    _write_grid(main, xyz, cells, types, point_data, cell_data, field)
    pts = np.zeros((len(el), 3))
    pts[:, 3 - n_sg:] = np.asarray(r["points"], float)
    e_m, s_m = _to_axes(A[el], r["strain"], r["stress"])
    gauss_data = {"element": ((el + 1).astype(np.int64), None), "material": (mat_id[el].astype(np.int32), None),
                  "weight": (w, None), "strain": (np.asarray(r["strain"], float), _E6),
                  "stress": (np.asarray(r["stress"], float), _S6), "strain_material": (e_m, _E6),
                  "stress_material": (s_m, _S6)}
    _write_grid(gauss, pts, list(np.arange(len(el))[:, None]), np.full(len(el), _VTK_VERTEX), gauss_data, {}, field)
    return main, gauss


_WALL_E8 = ["e11", "e22", "2e12", "k11", "k22", "2k12", "2g13", "2g23"]
_WALL_N8 = ["N11", "N22", "N12", "M11", "M22", "M12", "Q13", "Q23"]


def _wall_nodes(cells, wall, n_node):
    """In:  cells (E, nl) line elements (gmsh order), wall the step-1 dict of dehom_shell (nl contour Gauss points
         per element, element by element), n_node.
    Out: (n_node, 18) at the contour nodes: wall strain (8), resultant (8), points (2), each element's Gauss values
    interpolated to its nodes (the polynomial of degree nl - 1 through them, nodes at r = -1 ... 1 equally spaced as
    in sg_mesh.strip_basis), then averaged over the elements of a node with the element arc lengths as weights."""
    from opensg.sg_mesh import line_order
    c_en = line_order(cells)
    E, nl = c_en.shape
    g_q = np.polynomial.legendre.leggauss(nl)[0]
    k_p = np.arange(nl)
    I_nq = np.linalg.solve((g_q[:, None] ** k_p).T, (np.linspace(-1.0, 1.0, nl)[:, None] ** k_p).T).T
    v = np.concatenate([wall["strain"], wall["resultant"], wall["points"]], axis=1).reshape(E, nl, 18)
    length = np.asarray(wall["weight"], float).reshape(E, nl).sum(axis=1)
    acc, wsum = np.zeros((n_node, 18)), np.zeros(n_node)
    np.add.at(acc, c_en, length[:, None, None] * np.einsum("nq,eqc->enc", I_nq, v))
    np.add.at(wsum, c_en, np.broadcast_to(length[:, None], c_en.shape))
    return np.divide(acc, wsum[:, None], out=np.zeros_like(acc), where=wsum[:, None] > 0)


def _shell_files(main, gauss, sg, r):
    """In:  main, gauss paths, sg (msg: shell, line elements), r one msg_dehom result of dehom_shell.
    Out: (main, gauss). Coordinates in the yaml mesh axes. The contour nodes carry the wall strain and resultant
    (_wall_nodes). The through-thickness points carry the strain and stress in the mesh axes, in the wall axes a1 a2 n
    of dehom_shell, and in the material axes (wall axes turned about n by the ply angle of the layup)."""
    from opensg.sg_utilities import element_sections
    nodes = np.asarray(sg["nodes"], float)[:, :3]
    ax = int(np.argmin(np.ptp(nodes, axis=0)))
    perm = [ax] + [k for k in range(3) if k != ax]
    P = np.zeros((3, 3))
    P[perm, np.arange(3)] = 1.0                       # columns: the axes (beam axis, section 1, section 2) in mesh axes
    sec = element_sections(sg)
    frame = np.asarray(sg["orientation"], float).reshape(-1, 3, 3)
    cells, types = _vtk_cells(sg["cells"], 1)
    cell_data = {"section": ((sec + 1).astype(np.int32), None)}
    for k in range(3):
        cell_data["e%d" % (k + 1)] = (frame[:, k], None)
    wall = r["wall"]
    wn = _wall_nodes(sg["cells"], wall, len(nodes))
    point_data = {"wall_strain": (wn[:, :8], _WALL_E8), "wall_resultant": (wn[:, 8:16], _WALL_N8)}
    if r.get("displacement") is not None:
        point_data["displacement"] = (np.asarray(r["displacement"], float).reshape(len(nodes), -1)[:, :3], None)
    field = {"macro_strain": wall["macro_strain"]}
    _write_grid(main, nodes, cells, types, point_data, cell_data, field)
    wp = np.asarray(r["wall_point"], np.int64)
    ply = np.asarray(r["ply"], np.int64)
    sec_p = sec[np.asarray(wall["element"], np.int64)[wp]]
    t = [float(sg["sections"][s]["layup"][p][2]) for s, p in zip(sec_p, ply)]
    pts = np.zeros((len(wp), 3))
    pts[:, ax] = nodes[:, ax].mean()
    pts[:, perm[1:]] = np.asarray(r["points"], float)
    A_g = np.einsum("ij,pkj->pik", P, np.asarray(wall["frame"], float)[wp])   # wall axes in mesh axes, P F^T
    e_g, s_g = _to_axes(np.transpose(A_g, (0, 2, 1)), r["strain"], r["stress"])
    e_m, s_m = _to_axes(_ply_turn(t), r["strain"], r["stress"])
    gauss_data = {"wall_point": ((wp + 1).astype(np.int64), None), "section": ((sec_p + 1).astype(np.int32), None),
                  "ply": ((ply + 1).astype(np.int32), None), "depth": (np.asarray(r["depth"], float), None),
                  "weight": (np.asarray(r["weight"], float), None), "strain": (e_g, _E6), "stress": (s_g, _S6),
                  "strain_wall": (np.asarray(r["strain"], float), _E6),
                  "stress_wall": (np.asarray(r["stress"], float), _S6),
                  "strain_material": (e_m, _E6), "stress_material": (s_m, _S6)}
    _write_grid(gauss, pts, list(np.arange(len(wp))[:, None]), np.full(len(wp), _VTK_VERTEX), gauss_data, {}, field)
    return main, gauss


def write_vtu(path, sg, fields, cases=None):
    """In:  path (<base>.vtu), sg, fields, cases (the load cases of fields, their ids name the files) or None.
    Out: list of (main, gauss) paths, one pair per load case: <base>_<case>.vtu with the SG mesh, material (solid)
    or section (shell) id and the material axes e1 e2 e3 of each element, the nodal averages of strain and stress
    (solid) or of the wall strain and resultant (shell), the displacement when the result carries one (key
    "displacement", (V, 3) or (V, 6) per node), and <base>_<case>_gauss.vtu with one vertex per
    integration point and its strain and stress in the SG axes and in the material axes. One dict for fields
    writes <base>.vtu and <base>_gauss.vtu. Strain with engineering shear, order 11 22 33 23 13 12."""
    base = path[:-4] if path.endswith(".vtu") else path
    if isinstance(fields, dict):
        runs = [(base, fields)]
    else:
        ids = [str(c["case"]) for c in cases] if cases is not None else [str(k + 1) for k in range(len(fields))]
        ids = ["".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in s) for s in ids]
        runs = [("%s_%s" % (base, s), r) for s, r in zip(ids, fields)]
    write = _shell_files if "wall" in runs[0][1] else _solid_files
    return [write(b + ".vtu", b + "_gauss.vtu", sg, r) for b, r in runs]
