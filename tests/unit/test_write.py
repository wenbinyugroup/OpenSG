"""sg_write against the .out files the old writer made from the same inputs (golden 089b805, byte for byte), and the
mass block, the dehomogenization tables and the nonlinear result written by the new code.

DATA:  tests/unit/data/write: old_*.out and their inputs (writer_inputs.pkl)
"""
import os
import pickle
import struct

assert struct.calcsize("P") == 8

from opensg import sg_write as W                  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "data", "write")


def _without_mass(text):
    """The old .out text without its 6X6 mass block (the writer has no mass since UPDATE 18): the block title line
    and every line after it up to and including the blank line that ends the matrix."""
    lines = text.split("\n")
    if " The 6X6 Mass Matrix" not in lines:
        return text
    i = lines.index(" The 6X6 Mass Matrix")
    j = i + 3                                          # title, ===== line, blank line, then the matrix rows
    while lines[j].strip():
        j += 1
    return "\n".join(lines[:i] + lines[j + 1:])


NEW_TITLES = (" The Effective Thermal Resistivity (inverse of the conductivity)",
              " The Euler-Bernoulli Beam Stiffness Matrix, condensed from the Timoshenko law",
              " The Euler-Bernoulli Beam Compliance Matrix, condensed from the Timoshenko law",
              " Tension Centre and Principal Bending Stiffness", " Shear Centre and Principal Shear Stiffness")


def _without_new(text):
    """The .out text without the blocks added after the old writer: each from its title up to the next blank line,
    with the blank line before it."""
    lines, keep, skip = text.split("\n"), [], False
    for line in lines:
        if line in NEW_TITLES:
            keep.pop()
            skip = True
        elif skip and not line.strip():
            skip = False
        if not skip:
            keep.append(line)
    return "\n".join(keep)


def test_writers(tmp_path):
    inputs = pickle.load(open(os.path.join(DATA, "writer_inputs.pkl"), "rb"))
    assert len(inputs) == 8
    for name, (C, kw) in inputs.items():
        p = tmp_path / name
        if kw is None:
            W.write_conductivity_out(str(p), C, 0.5, "y")
        else:
            kw = {k: v for k, v in kw.items() if k != "mass"}
            W.write_sc_K(str(p), C, **kw)
        _same_text(_without_new(p.read_text()), _without_mass(open(os.path.join(DATA, name)).read()), name)


def _numbers(line):
    """In: line of an .out file. Out: (words list, numbers list): every token that parses as a float is a number."""
    words, nums = [], []
    for tok in line.split():
        try:
            nums.append(float(tok))
        except ValueError:
            words.append(tok)
    return words, nums


def _same_text(new, old, name):
    """In: two .out texts and the file name. Out: None, the same lines and words, and every number of a block (lines
    between blank lines) within 1e-12 of the largest number of that block (roundoff zeros differ between machines)."""
    a, b = new.split("\n"), old.split("\n")
    assert len(a) == len(b), name
    block = []
    for i in range(len(b) + 1):
        if i == len(b) or not b[i].strip():
            scale = max([abs(v) for _, _, nb in block for v in nb] + [0.0])
            for j, na, nb in block:
                assert len(na) == len(nb) and all(abs(x - y) <= 1e-12 * scale for x, y in zip(na, nb)), (name, j)
            block = []
            if i < len(b):
                assert not a[i].strip(), (name, i)
            continue
        wa, na = _numbers(a[i])
        wb, nb = _numbers(b[i])
        assert wa == wb, (name, i, a[i], b[i])
        block.append((i, na, nb))


def test_knum():
    assert W.knum(-3.3e-7) == "    -3.3000000E-007"
    assert W.knum(0.0) == "     0.0000000E+000"


def test_write_ech_mesh_axes(tmp_path):
    """One adjusted node of an 8 x 8 x 8 hex8 box checked in solver columns (z, x, y): ids 1-based, the direction and
    the old and new coordinates in the yaml mesh axes."""
    import numpy as np
    from opensg.sg_constraints import detect_periodicity
    g = np.linspace(0.0, 1.0, 9)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    nid = np.arange(729).reshape(9, 9, 9)
    hexes = np.array([[nid[i, j, k], nid[i + 1, j, k], nid[i + 1, j + 1, k], nid[i, j + 1, k], nid[i, j, k + 1],
                       nid[i + 1, j, k + 1], nid[i + 1, j + 1, k + 1], nid[i, j + 1, k + 1]]
                      for i in range(8) for j in range(8) for k in range(8)])
    mesh = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    pts = mesh[:, [2, 0, 1]]                        # solver columns: mesh z first
    node = nid[4, 4, 8]                              # centre node of the face z = 1
    pts[node, 1] += 0.02
    rep = detect_periodicity(pts, hexes, (0,), mesh_axes=(2, 0, 1), verbose=False)
    assert rep[0]["decision"] == "periodic"          # 1 of 81 face nodes moved
    lines = open(W.write_ech(str(tmp_path / "b.ech"), rep, "box.yaml")).read().splitlines()
    assert lines[0] == " OpenSG echo file: box.yaml" and lines[5].split()[:2] == ["x3", "periodic"]
    row = [ln for ln in lines if ln.startswith("  %10d" % (node + 1))]
    assert len(row) == 1 and [float(v) for v in row[0].split()[1:7]] == [0.52, 0.5, 1.0, 0.5, 0.5, 1.0]


def test_mass_block(tmp_path):
    """The mass block in the SwiftComp .k layout: beam 6 x 6 mass matrix and mass center read back by the .k reader of
    the tests under SwiftComp's titles, the plate and solid lines as SwiftComp writes them."""
    import numpy as np
    from homo_check import parse_k
    M = np.diag([2.0, 2.0, 2.0, 0.8, 0.6, 0.2])
    M[0, 4] = M[4, 0] = 0.1
    beam = dict(mass=M, mass_center=np.array([0.05, -0.02]), mass_per_length=2.0, i11=0.8, i22=0.6, i33=0.2,
                angle=0.0, gyration_radius=0.6)
    W.write_sc_K(str(tmp_path / "b.out"), np.eye(4), 0.5, constants=False, name="Euler-Bernoulli Beam", mass=beam)
    K = parse_k(str(tmp_path / "b.out"))
    assert np.array_equal(K["Effective Mass Matrix ="], M)
    assert np.array_equal(K["Mass Center Location"], [[0.05, -0.02]])
    text = (tmp_path / "b.out").read_text()
    assert " Mass per unit span     2.0000000E+000\n" in text and text.endswith(" Time taken: 0.50 sec\n")
    plate = dict(mass=M, mass_center=-0.01, mass_per_area=2.0, i11=0.6)
    W.write_sc_K(str(tmp_path / "p.out"), np.eye(6), constants=False, name="Classical Plate", mass=plate)
    text = (tmp_path / "p.out").read_text()
    assert " Mass Center Location    -1.0000000E-002\n Mass per unit area     2.0000000E+000\n" in text
    W.write_sc_K(str(tmp_path / "s.out"), np.eye(6) * 1e9, mass={"density": 1500.0})
    assert " Effective Density =     1.5000000E+003\n" in (tmp_path / "s.out").read_text()


def _tables(path):
    """The text tables of a write_dehom file: [(header names, values (rows, columns))], # lines skipped."""
    out, head, rows = [], None, []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            if head is not None:
                out.append((head, rows))
            head, rows = None, []
        elif head is None:
            head = line.split()
        else:
            rows.append([float(v) for v in line.split()])
    if head is not None:
        out.append((head, rows))
    import numpy as np
    return [(h, np.array(r)) for h, r in out]


def test_write_dehom(tmp_path):
    """write_dehom: every number of a solid and a shell result reads back bit for bit, ids 1-based."""
    import numpy as np
    g = np.random.default_rng(3)
    solid = dict(points=g.standard_normal((5, 2)), element=np.array([0, 0, 1, 1, 2]), weight=g.random(5),
                 strain=g.standard_normal((5, 6)) * 1e-3, stress=g.standard_normal((5, 6)) * 1e8,
                 macro_strain=g.standard_normal(4))
    wall = dict(points=g.standard_normal((4, 2)), element=np.array([0, 0, 1, 1]), weight=g.random(4),
                strain=g.standard_normal((4, 8)), resultant=g.standard_normal((4, 8)), macro_strain=np.ones(6))
    shell = dict(wall=wall, points=g.standard_normal((8, 2)), wall_point=np.repeat(np.arange(4), 2),
                 depth=np.tile([-0.1, 0.1], 4), ply=np.tile([0, 1], 4), weight=g.random(8),
                 strain=g.standard_normal((8, 6)), stress=g.standard_normal((8, 6)))
    cases = [dict(case="1", kind="force", values=np.arange(4.0)), dict(case="F2", kind="strain", values=np.ones(6))]
    p = W.write_dehom(str(tmp_path / "a_dehom.txt"), cases, [solid, shell], "a.yaml")
    t = _tables(p)
    assert [len(h) for h, _ in t] == [17, 21, 19]
    h, v = t[0]
    assert h[:5] == ["point", "element", "weight", "x1", "x2"] and v[:, 1].tolist() == [1, 1, 2, 2, 3]
    for got, ref in ((v[:, 2], solid["weight"]), (v[:, 3:5], solid["points"]), (v[:, 5:11], solid["strain"]),
                     (v[:, 11:], solid["stress"]), (t[1][1][:, 13:], wall["resultant"]),
                     (t[2][1][:, 13:], shell["stress"]), (t[2][1][:, 4], shell["depth"])):
        assert np.array_equal(got, ref)
    assert t[2][1][:, 1].tolist() == [1, 1, 2, 2, 3, 3, 4, 4]


def test_write_nonlinear(tmp_path):
    """write_nonlinear: F, C_T and the Newton history of a result read back bit for bit."""
    import numpy as np
    g = np.random.default_rng(5)
    C = g.standard_normal((4, 4))
    r = dict(eps_bar=g.standard_normal(4), F=g.standard_normal(4), C_T=C, F_lin=g.standard_normal(4), C_lin=C + 1,
             steps=[dict(eps_bar=np.ones(4), F=np.full(4, 2.0))], history=[(1, 0, 1.0), (1, 1, 3.5e-13)],
             converged=True)
    lines = open(W.write_nonlinear(str(tmp_path / "a_nonlinear.txt"), r, "a.yaml")).read().splitlines()
    i = lines.index("# tangent law C_T")
    assert np.array_equal(np.array([[float(x) for x in ln.split()] for ln in lines[i + 1:i + 5]]), C)
    assert float(lines[-1].split()[-1]) == 3.5e-13 and "converged yes" in lines[1]


def test_out_header(tmp_path):
    """The .out lines under the banner: the date and the solver when given, nothing when not (test_writers holds the
    old bytes), the run time at the end."""
    import numpy as np
    W.write_sc_K(str(tmp_path / "a.out"), np.eye(6) * 1e9, 1.25, "msg-solid 3D solid model", name="Cauchy Continuum",
                 date="2026-12-13T16:40:05", solver="direct")
    lines = (tmp_path / "a.out").read_text().splitlines()
    assert lines[:4] == [" OpenSG msg-solid 3D solid model", " Date:   2026-12-13T16:40:05", " Solver: direct", ""]
    assert lines[-1] == " Time taken: 1.25 sec"
    W.write_conductivity_out(str(tmp_path / "c.out"), np.eye(3), 0.5, "y", date="2026-12-13T16:40:05",
                             solver="cg_amg")
    assert (tmp_path / "c.out").read_text().splitlines()[:3] == [" OpenSG y", " Date:   2026-12-13T16:40:05",
                                                                 " Solver: cg_amg"]


def _read_vtu(path):
    """In: path.  Out: {'n_points', 'n_cells', '<section>/<name>': array} of a write_vtu file."""
    import base64
    import xml.etree.ElementTree as ET
    import numpy as np
    kinds = {"Float64": "<f8", "Int32": "<i4", "Int64": "<i8", "UInt8": "u1"}
    root = ET.parse(path).getroot()
    piece = root.find("UnstructuredGrid/Piece")
    out = {"n_points": int(piece.get("NumberOfPoints")), "n_cells": int(piece.get("NumberOfCells"))}
    for sect in ("FieldData", "Piece/PointData", "Piece/CellData", "Piece/Points", "Piece/Cells"):
        for da in root.find("UnstructuredGrid/" + sect):
            raw = base64.b64decode(da.text)
            n = int(np.frombuffer(raw[:8], "<u8")[0])
            a = np.frombuffer(raw[8:8 + n], kinds[da.get("type")])
            k = int(da.get("NumberOfComponents", 1))
            out[sect.split("/")[-1] + "/" + da.get("Name")] = a.reshape(-1, k) if k > 1 else a
    return out


def _two_hex_sg():
    """Two hex8 elements in a row, one orthotropic material at 30 degrees, an element frame turned about two axes."""
    import numpy as np
    x = np.array([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1, 2)], float)
    n = lambda i, j, k: i + 3 * j + 6 * k                              # noqa: E731
    cells = [[n(a, 0, 0), n(a + 1, 0, 0), n(a + 1, 1, 0), n(a, 1, 0), n(a, 0, 1), n(a + 1, 0, 1), n(a + 1, 1, 1),
              n(a, 1, 1)] for a in (0, 1)]
    c, s = np.cos(0.4), np.sin(0.4)
    R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    o = R.T[:, [1, 2, 0]].ravel()                                      # yaml components (y2, y3, axial)
    mats = {1: {"type": 1, "engineering": [140e9, 10e9, 9e9, 5e9, 4.5e9, 3e9, 0.3, 0.28, 0.4], "angle": 30.0}}
    from opensg.sg_types import SG
    return SG(dim=3, nodes=x, cells=cells, mat_id=np.array([1, 1]), materials=mats, orientation=np.tile(o, (2, 1)))


def test_write_vtu(tmp_path):
    """write_vtu on two hex8 elements with an element frame and a ply angle, strain linear in x: both files parse
    back with the right counts, the Gauss stress reads back bit for bit, in the material axes the stress is C_m (the
    unrotated material law) times the strain, and the nodal strain equals the linear field at the nodes."""
    import numpy as np
    from opensg.sg_mesh import build_batches
    from opensg.sg_utilities import C_from_eng, material_arrays
    sg = _two_hex_sg()
    C_ess = np.asarray(material_arrays(sg, 3)[0])
    pts, el, w = [], [], []
    for b in build_batches(sg["cells"], sg["nodes"], 3):
        x_q = np.einsum("qn,end->eqd", np.asarray(b["phi_qn"]), np.asarray(b["x_end"]))
        pts.append(x_q.reshape(-1, 3))
        el.append(np.repeat(b["idx"], x_q.shape[1]))
        w.append(np.tile(np.asarray(b["W_q"]), len(b["idx"])))
    pts, el, w = np.concatenate(pts), np.concatenate(el), np.concatenate(w)
    a6, B63 = np.linspace(1, 6, 6) * 1e-4, np.arange(18.0).reshape(6, 3) * 1e-5
    strain = a6 + pts @ B63.T
    r = dict(points=pts, element=el, weight=w, strain=strain, stress=np.einsum("pij,pj->pi", C_ess[el], strain),
             macro_strain=a6)
    (main, gauss), = W.write_vtu(str(tmp_path / "two.vtu"), sg, [r], [dict(case="lc 1")])
    assert main.endswith("two_lc_1.vtu") and gauss.endswith("two_lc_1_gauss.vtu")
    m, g = _read_vtu(main), _read_vtu(gauss)
    assert (m["n_points"], m["n_cells"], g["n_points"], g["n_cells"]) == (12, 2, len(el), len(el))
    assert m["Cells/types"].tolist() == [12, 12] and m["Cells/offsets"].tolist() == [8, 16]
    assert np.array_equal(g["PointData/stress"], r["stress"]) and np.array_equal(g["Points/Points"], pts)
    assert np.array_equal(g["PointData/element"], el + 1) and np.array_equal(m["FieldData/macro_strain"], a6)
    C_m = C_from_eng(sg["materials"][1]["engineering"])
    s_m = np.einsum("ij,pj->pi", C_m, g["PointData/strain_material"])
    assert np.abs(s_m - g["PointData/stress_material"]).max() < 1e-12 * np.abs(r["stress"]).max()
    A = np.stack([m["CellData/e%d" % k] for k in (1, 2, 3)], axis=2)
    assert np.abs(np.einsum("eki,ekj->eij", A, A) - np.eye(3)).max() < 1e-15
    assert np.abs(m["PointData/strain"] - (a6 + sg["nodes"] @ B63.T)).max() < 1e-13 * np.abs(strain).max()


def test_gauss_to_nodes_line5():
    """The 5-node line with its 4 Gauss points: a cubic along the element comes back exactly at the 5 nodes."""
    import numpy as np
    from opensg.sg_mesh import fe_tables
    phi = np.asarray(fe_tables(1, 5)[0])
    x_en = np.array([[[0.2], [1.0], [0.4], [0.6], [0.8]]])          # ends first, then the inner nodes
    order = np.argsort(x_en[0, :, 0])
    x_eq = 0.2 + 0.8 * np.sort(np.polynomial.legendre.leggauss(4)[0] + 1.0)[None, :, None] / 2.0
    f = lambda x: 1.0 - 2.0 * x + 3.0 * x ** 2 - 4.0 * x ** 3           # noqa: E731
    out = W._gauss_to_nodes(phi, f(x_eq), x_eq, x_en)
    assert phi.shape == (4, 5) and np.abs(out[0, order, 0] - f(x_en[0, order, 0])).max() < 1e-13


def test_beam_section_blocks(tmp_path):
    """Centres and principal stiffnesses of a Timoshenko law with a known tension and shear centre: a diagonal law
    moved to (a, b) by the strain transformation, read back from the .out."""
    import numpy as np
    from opensg.sg_constitutive import beam_section_properties
    a, b = 0.03, -0.02
    D_hh = np.diag([5.0e9, 1.8e9, 1.6e9, 4.0e8, 1.7e9, 4.5e8])
    T_hh = np.eye(6)                                   # strains at the origin from strains at (a, b)
    T_hh[0, 4], T_hh[0, 5] = -b, a                     # eps11 + x3 kappa2 - x2 kappa3 at the origin
    T_hh[1, 3], T_hh[2, 3] = b, -a                     # gam12 - x3 kappa1, gam13 + x2 kappa1
    Ti_hh = np.linalg.inv(T_hh)
    C_hh = Ti_hh.T @ D_hh @ Ti_hh
    p = beam_section_properties(C_hh)
    assert np.allclose(p["tension_center"], [a, b], rtol=0, atol=1e-14)
    assert np.allclose(p["shear_center"], [a, b], rtol=0, atol=1e-14)
    assert np.allclose([p["EA"], p["GJ"], p["EI22"], p["EI33"], p["GA22"], p["GA33"]],
                       [5.0e9, 4.0e8, 1.7e9, 4.5e8, 1.8e9, 1.6e9], rtol=1e-12, atol=0)
    assert p["bending_angle"] == 0.0 and p["shear_angle"] == 0.0
    W.write_sc_K(str(tmp_path / "t.out"), C_hh, constants=False, name="Timoshenko Beam")
    text = (tmp_path / "t.out").read_text()
    assert "  EA     =     5.0000000E+009\n" in text and "  x2     =     3.0000000E-002\n" in text
    assert text.count("  The user axes x2, x3 are the principal") == 2
    R_aa = np.array([[np.cos(0.3), np.sin(0.3)], [-np.sin(0.3), np.cos(0.3)]])
    E4_hh = np.diag([5.0e9, 4.0e8, 1.7e9, 4.5e8])
    E4_hh[2:, 2:] = R_aa.T @ E4_hh[2:, 2:] @ R_aa       # bending law turned by 0.3 rad about x1
    q = beam_section_properties(E4_hh)
    assert abs(q["bending_angle"] - np.degrees(0.3)) < 1e-10 and abs(q["EI22"] / 1.7e9 - 1) < 1e-12


def test_plate_and_conduction_blocks(tmp_path):
    """Plate engineering constants of one isotropic layer (E, nu, h) and the resistivity and density of a conduction
    run."""
    import numpy as np
    E, nu, h = 7.0e10, 0.3, 0.002
    Q_ss = E / (1 - nu * nu) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    C_hh = np.zeros((6, 6))
    C_hh[:3, :3], C_hh[3:, 3:] = h * Q_ss, h ** 3 / 12 * Q_ss
    W.write_sc_K(str(tmp_path / "p.out"), C_hh, constants=False, name="Classical Plate", thickness=h)
    text = (tmp_path / "p.out").read_text()
    for title in (" Plate In-Plane Engineering Constants\n", " Plate Flexural Engineering Constants\n"):
        blk = text.split(title)[1].split("\n\n")[0].splitlines()[1:]
        got = {ln.split("=")[0].strip(): float(ln.split("=")[1]) for ln in blk}
        assert np.allclose([got["E1"], got["E2"], got["G12"], got["nu12"]], [E, E, E / 2.6, nu], rtol=1e-7)
        assert got["eta121"] == 0.0 and got["eta122"] == 0.0
    W.write_conductivity_out(str(tmp_path / "c.out"), np.diag([2.0, 4.0, 5.0]), mass={"density": 1500.0})
    text = (tmp_path / "c.out").read_text()
    assert "     5.0000000E-001     0.0000000E+000     0.0000000E+000\n" in text
    assert " Effective Density =     1.5000000E+003\n" in text


def test_mass_axes_lines(tmp_path):
    """The axes line of the beam mass block: equal inertias, principal user axes, a turn."""
    import numpy as np
    base = dict(mass=np.eye(6), mass_center=np.zeros(2), mass_per_length=1.0, i11=1.0, i22=0.5, i33=0.5,
                gyration_radius=1.0)
    for extra, line in ((dict(angle=0.0, principal_equal=True), " The two principal inertias are equal"),
                        (dict(angle=1e-12, principal_equal=False), " The user axes x2, x3 are the principal inertial"),
                        (dict(angle=30.0, principal_equal=False), " The principal inertial axes rotated")):
        W.write_sc_K(str(tmp_path / "m.out"), np.eye(4), constants=False, name="Euler-Bernoulli Beam",
                     mass=dict(base, **extra))
        assert line in (tmp_path / "m.out").read_text()
