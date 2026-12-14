"""test_dehom.py -- local strain and stress (sg_dehom.msg_dehom) from the dehom block of each yaml, msg: solid and msg: shell.

case:   one folder of tests/dehom: <case>.yaml with a dehom block, old_dehom.dat (old-code recovery at some Gauss points)
load:   one VABS unit beam load F1 F2 F3 M1 M2 M3 (tests/dehom/beam_isorect_quad9_r1/vabs_isorect.json)
shell:  tests/dehom/shell_tube_line3_r1: tube R 1, two isotropic plies of 0.025, 32 3-node line elements, centre reference,
        load file shell_tube_line3_r1_loads.txt (six beam forces), and the classical twin shell_tube_line3_r0.yaml
seed:   random seed of the load-file round trip
thermal: one folder tests/dehom/thermal_* (a tests/solid thermal or conduction yaml, a dehom block, <case>_loads.txt
         whose rows end with dT or are g1 g2 g3), thermal_cond_* the conduction cases
"""
import json
import os
import struct

import numpy as np
import pytest
import jax

assert struct.calcsize("P") == 8
jax.config.update("jax_enable_x64", True)

from scipy.spatial import cKDTree                 # noqa: E402
from opensg.sg_constraints import macro_axes     # noqa: E402
from opensg.sg_assembly import _shell_macro_rows    # noqa: E402
from opensg.sg_dehom import msg_dehom, read_dehom, read_load_table   # noqa: E402
from opensg.sg_errors import InputError           # noqa: E402
from opensg.sg_write import NUM                   # noqa: E402
from opensg.sg_homo import msg_homo               # noqa: E402
from opensg.sg_mesh import sg_measure             # noqa: E402
from opensg.sg_utilities import material_arrays, read_sg   # noqa: E402
from conftest import read_dat                     # noqa: E402

DEHOM = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dehom")
CASES = sorted(c for c in os.listdir(DEHOM) if os.path.exists(os.path.join(DEHOM, c, "old_dehom.dat")))
TOL = 1e-10
# the refined RHC plate law differs from the old code by 5.8e-9 (accepted by Akshat, S05), V1 carries it into the field
TOL_CASE = {"plate_rhc_tri3_r1": 5e-9}
_RUNS = {}


def _run(case, cases=None):
    path = os.path.join(DEHOM, case, case + ".yaml")
    if case not in _RUNS:
        _RUNS[case] = msg_homo(path)
    return path, _RUNS[case], msg_dehom(path, homo=_RUNS[case], cases=cases)[0]


@pytest.mark.parametrize("case", CASES)
def test_old_code(case):
    """In: case. Out: None, stress and strain equal the old code's at its Gauss points, relative to the largest."""
    ref = read_dat(os.path.join(DEHOM, case, "old_dehom.dat"))
    _, _, r = _run(case)
    dist, j = cKDTree(r["points"]).query(ref["points"])
    assert dist.max() <= 1e-12 * np.abs(ref["points"]).max()
    tol = TOL_CASE.get(case, TOL)
    assert np.abs(r["stress"][j] - ref["stress"]).max() <= tol * ref["stress_max"]
    assert np.abs(r["strain"][j] - ref["strain"]).max() <= tol * ref["strain_max"]


@pytest.mark.parametrize("case", ["beam_isorect_quad9_r1", "beam_prism_quad4_r0", "plate_rhc_tri3_r0",
                                  "solid_cube_bilayer_tet10", "solid_udcomp_frames_tri3"])
def test_resultants(case):
    """In: case. Out: None, the recovered stress integrates to the macro resultants const_law @ macro_strain:
    beam F1 F2 F3 M1 M2 M3 (Timoshenko, doubly symmetric section) or F1 M1 M2 M3, plate N and M, solid <stress>."""
    path, h, r = _run(case)
    sg = read_sg(path)
    n_model, n_sg = int(sg["header"]["n_model"]), int(sg["dim"])
    s, w, x = r["stress"], r["weight"], r["points"]
    nodes = np.asarray(sg["nodes"], float)[:, :n_sg]
    if n_model == 1:
        y2, y3 = x[:, 0], x[:, 1]
        F = np.array([w @ s[:, 0], w @ s[:, 5], w @ s[:, 4], w @ (y2 * s[:, 4] - y3 * s[:, 5]), w @ (y3 * s[:, 0]),
                      -(w @ (y2 * s[:, 0]))])
        load = read_dehom(path)[0]["values"]
        expect = load if len(load) == 6 else np.array([load[0], 0, 0, load[1], load[2], load[3]])
    elif n_model == 2:
        y3 = x[:, -1]
        F = np.concatenate([w @ s[:, [0, 1, 5]], w @ (y3[:, None] * s[:, [0, 1, 5]])]) / sg_measure(nodes, (0,))
        expect = np.asarray(h["const_law"])[:6, :6] @ r["macro_strain"]
    else:
        omega = sg_measure(nodes, macro_axes(3, n_sg)) if n_sg == 3 else w.sum()
        F = w @ s / omega
        expect = np.asarray(h["const_law"]) @ r["macro_strain"]
    assert np.abs(F - expect).max() <= 1e-9 * np.abs(expect).max()


def _biquadratic(xy, values, centre, half, at):
    """In: xy (n, 2), values (n, 3), centre, half, at (m, 2). Out: the least-squares biquadratic at `at`, residual."""
    def basis(p):
        u = (np.asarray(p, float) - centre) / half
        return np.stack([u[:, 0] ** i * u[:, 1] ** j for i in range(3) for j in range(3)], axis=1)
    coef = np.linalg.lstsq(basis(xy), values, rcond=None)[0]
    return basis(at) @ coef, np.abs(basis(xy) @ coef - values).max()


VABS = json.load(open(os.path.join(DEHOM, "beam_isorect_quad9_r1", "vabs_isorect.json")))


@pytest.mark.parametrize("load", list(VABS["loads"]))
def test_vabs_isorect(load):
    """In: load. Out: None, s11 s12 s13 under each VABS unit load equal VABS 4.1 (.ELE element averages and .S at its
    3 x 3 Gauss points, the biquadratic field through OpenSG's 4 x 4 points) within 1e-10 of the largest value."""
    path = os.path.join(DEHOM, "beam_isorect_quad9_r1", "beam_isorect_quad9_r1.yaml")
    case = dict(case=load, kind="force", values=np.asarray(VABS["loads"][load], float))
    _, _, r = _run("beam_isorect_quad9_r1", cases=[case])
    V_gp = np.asarray(VABS["stress_gauss"]["value"][load], float)
    V_el = np.asarray(VABS["stress_element"]["value"][load], float)
    scale = np.abs(V_gp).max()
    S = r["stress"][:, [0, 5, 4]]
    sg = read_sg(path)
    nodes = np.asarray(sg["nodes"], float)[:, :2]
    pts = np.asarray(VABS["gauss_points"]["x2x3"], float)
    for e, c in enumerate(sg["cells"]):
        k = r["element"] == e
        avg = r["weight"][k] @ S[k] / r["weight"][k].sum()
        assert np.abs(avg - V_el[e]).max() <= TOL * scale
        lo, hi = nodes[c].min(axis=0), nodes[c].max(axis=0)
        inside = np.all((pts >= lo) & (pts <= hi), axis=1)
        at, res = _biquadratic(r["points"][k], S[k], 0.5 * (lo + hi), 0.5 * (hi - lo), pts[inside])
        assert res <= 1e-12 * scale
        assert np.abs(at - V_gp[inside]).max() <= TOL * scale
    assert np.abs(r["stress"][:, [1, 2, 3]]).max() <= 1e-12 * scale


SHELL = os.path.join(DEHOM, "shell_tube_line3_r1")


def test_shell_through_thickness():
    """Out: None, for each load case of the load file the step-2 stress integrated through each wall gives the step-1
    wall resultants N11 N22 N12 M11 M22 M12 (classical layup recovery)."""
    path = os.path.join(SHELL, "shell_tube_line3_r1.yaml")
    rs = msg_dehom(path)
    assert [r["wall"]["macro_strain"].shape for r in rs] == [(4,)] * 6
    for r in rs:
        w, s, z, j = r["weight"] / r["wall"]["weight"][r["wall_point"]], r["stress"], r["depth"], r["wall_point"]
        P = len(r["wall"]["weight"])
        N = np.stack([np.bincount(j, w * s[:, k], P) for k in (0, 1, 5)] +
                     [np.bincount(j, w * z * s[:, k], P) for k in (0, 1, 5)], axis=1)
        ref = r["wall"]["resultant"][:, :6]
        assert np.abs(N - ref).max() <= 1e-12 * np.abs(ref).max()


@pytest.mark.parametrize("k", [0, 2, 3])
def test_shell_classical_resultants(k):
    """In: k, 0 F1, 2 M2, 3 M3. Out: None, the wall resultants integrate to the beam force, sum w Ge^T C s = F.
    M1 (k = 1) is left out: 0.29 % of the torque sits in the drilling multipliers (README of agent DS)."""
    path = os.path.join(SHELL, "shell_tube_line3_r0.yaml")
    F = np.eye(4)[k] * 1e3
    r = msg_dehom(path, cases=[dict(case="k", kind="force", values=F)])[0]["wall"]
    x = np.concatenate([np.zeros((len(r["weight"]), 1)), r["points"]], axis=1)
    fr = r["frame"]
    Ge = np.stack([np.asarray(_shell_macro_rows(1, fr[p, 0], fr[p, 1], fr[p, 2], x[p])) for p in range(len(x))])
    assert np.abs(np.einsum("p,pih,pi->h", r["weight"], Ge, r["resultant"]) - F).max() <= 1e-12 * 1e3


def test_load_file_round_trip(tmp_path, seed=7):
    """In: tmp_path, seed. Out: None, doubles over 600 decades written in sg_write.NUM (17 significant digits) read
    back bit for bit from a load file with comments and blank lines, numbers with few digits read as written, and
    e-notation without a dot (1e-3) in the yaml block reads as a number."""
    v = np.random.default_rng(seed).standard_normal((50, 6)) * 10.0 ** np.random.default_rng(seed + 1).integers(
        -300, 300, (50, 6))
    path = tmp_path / "loads.txt"
    with open(path, "w") as f:
        f.write("# six macro forces per case\n\n")
        for row in v:
            f.write("%s\n" % " ".join(NUM % x for x in row))
        f.write("1 2.5 -3e2 0.1 1E-3 7   # few digits\n")
    cases = read_load_table(path, "force", 3, 0)
    back = np.array([c["values"] for c in cases[:-1]])
    assert np.array_equal(back.view(np.int64), v.view(np.int64))
    assert [c["case"] for c in cases] == [str(i + 1) for i in range(51)] and {c["kind"] for c in cases} == {"force"}
    assert np.array_equal(cases[-1]["values"], np.array([1.0, 2.5, -300.0, 0.1, 1e-3, 7.0]))
    y = tmp_path / "block.yaml"
    y.write_text("n_model: 3\ndehom:\n  cases:\n  - {case: a, kind: strain, values: [1e-3, 2.5E+2, -3, 0.1]}\n")
    assert np.array_equal(read_dehom(str(y))[0]["values"], np.array([1e-3, 2.5e2, -3.0, 0.1]))


def test_load_file_named_and_default(tmp_path):
    """In: tmp_path. Out: None, the dehom block reads <yaml base>_loads.txt when it names no loads file, the file it
    names otherwise, with its kind, its inline cases first (their own kind, else the kind of the block). A load file
    without the kind of the block is refused."""
    (tmp_path / "sg_loads.txt").write_text("1 2 3 4 5 6\n")
    (tmp_path / "other.txt").write_text("# two cases\n7 8 9 10 11 12\n\n1 0 0 0 0 0\n")
    y = tmp_path / "sg.yaml"
    y.write_text("n_model: 3\ndehom:\n  kind: force\n")
    assert [(c["case"], c["kind"]) for c in read_dehom(str(y))] == [("1", "force")]
    y.write_text("n_model: 3\ndehom:\n  kind: strain\n  loads: other.txt\n  cases:\n"
                 "  - {case: C, kind: force, values: [3, 4, 5, 6, 7, 8]}\n  - {values: [1, 2, 3, 4, 5, 6]}\n")
    got = read_dehom(str(y))
    assert [(c["case"], c["kind"]) for c in got] == [("C", "force"), ("2", "strain"), ("1", "strain"), ("2", "strain")]
    assert np.array_equal(got[2]["values"], [7.0, 8.0, 9.0, 10.0, 11.0, 12.0])
    y.write_text("n_model: 3\ndehom:\n  vtu: true\n")
    with pytest.raises(InputError, match="kind"):
        read_dehom(str(y))


# ---- thermal stress and heat flux (tests/dehom/thermal_*: a tests/solid thermal or conduction yaml with a load file)

THERMAL = sorted(c for c in os.listdir(DEHOM) if c.startswith("thermal_") and not c.startswith("thermal_cond_"))
COND = sorted(c for c in os.listdir(DEHOM) if c.startswith("thermal_cond_"))
_I, _O = [0, 1, 5], [2, 3, 4]       # in-plane xx yy xy, out-of-plane zz yz xz, in the order xx yy zz yz xz xy


def _thermal_run(case):
    """In: case.  Out: path, homo, every load case of its load file, the load cases, sg, C_ess, temp_ess, k_ess."""
    path = os.path.join(DEHOM, case, case + ".yaml")
    if case not in _RUNS:
        _RUNS[case] = msg_homo(path)
    sg = read_sg(path)
    cases = read_dehom(path)
    return (path, _RUNS[case], msg_dehom(path, homo=_RUNS[case]), cases, sg) + \
        tuple(material_arrays(sg, int(sg["header"]["n_model"])))


@pytest.mark.parametrize("case", THERMAL)
def test_thermal_resultants(case):
    """In: case. Out: None, under every load case (dT with strain or force) the recovered stress integrates to the
    macro resultants const_law eps - beta dT (solid: the average stress, plate: N and M per unit width, beam: F1 M1
    M2 M3), equal to the given values for a force case, within 1e-10 of the largest term."""
    _, h, rs, cases, sg = _thermal_run(case)[:5]
    n_model = int(sg["header"]["n_model"])
    beta = np.asarray(h["beta_eff"] if n_model == 3 else h["thermal"]["resultants"])
    law = np.asarray(h["const_law"])
    for c, r in zip(cases, rs):
        s, w, x = r["stress"], r["weight"], r["points"]
        if n_model == 1:
            y2, y3 = x[:, 0], x[:, 1]
            F = np.array([w @ s[:, 0], w @ (y2 * s[:, 4] - y3 * s[:, 5]), w @ (y3 * s[:, 0]), -(w @ (y2 * s[:, 0]))])
        elif n_model == 2:
            y3 = x[:, -1]
            nodes = np.asarray(sg["nodes"], float)[:, :int(sg["dim"])]
            F = np.concatenate([w @ s[:, _I], w @ (y3[:, None] * s[:, _I])]) / (w.sum() / np.ptp(nodes[:, -1]))
        else:
            F = w @ s / w.sum()
        expect = law @ r["macro_strain"] - beta * c["dT"]
        scale = max(np.abs(law @ r["macro_strain"]).max(), np.abs(beta * c["dT"]).max())
        assert np.abs(F - expect).max() <= 1e-10 * scale, c["case"]
        if c["kind"] == "force":
            assert np.abs(F - c["values"]).max() <= 1e-10 * scale, c["case"]


def test_thermal_homogeneous():
    """Out: None, a homogeneous isotropic SG (thermal_homog_quad4): free expansion (force 0, dT) gives zero stress
    and the strain a dT, the clamped SG (strain 0, dT) the stress -C a dT at every point, within 1e-12 of C a dT."""
    _, _, rs, cases, _, C_ess, temp_ess, _ = _thermal_run("thermal_homog_quad4")
    by = {c["case"]: (c, r) for c, r in zip(cases, rs)}
    c, r = by["1"]                              # row 1 of the load file (kind force): free expansion
    Ca = np.einsum("eij,ej->ei", np.asarray(C_ess), np.asarray(temp_ess))[r["element"]] * c["dT"]
    a = np.asarray(temp_ess)[r["element"]] * c["dT"]
    assert np.abs(r["stress"]).max() <= 1e-12 * np.abs(Ca).max()
    assert np.abs(r["strain"] - a).max() <= 1e-12 * np.abs(a).max()
    c, r = by["clamped"]
    assert np.abs(r["stress"] + Ca).max() <= 1e-12 * np.abs(Ca).max()
    assert np.abs(r["strain"]).max() <= 1e-12 * np.abs(a).max()


def _laminate(C, a, eps_I, dT, f=None, eps_O=None):
    """In: C (m, 6, 6), a (m, 6) per layer, eps_I (m, 3) in-plane strain of each layer, dT, and for the solid model
    f (m,) layer fractions and eps_O (3,) the macro out-of-plane strain (None: plate, free faces, sigma_O = 0).
    Out: strain, stress (m, 6) of each layer: sigma_O the same in every layer (solid) or zero (plate), the in-plane
    strain given (lamination theory with the out-of-plane equilibrium of the layers, derived in the lines below)."""
    m = len(C)
    COI, COO = C[:, _O][:, :, _I], C[:, _O][:, :, _O]
    free = np.einsum("eij,ej->ei", COI, eps_I - a[:, _I] * dT)
    S = np.linalg.inv(COO)
    s_O = np.zeros(3)
    if eps_O is not None:
        s_O = np.linalg.solve(np.einsum("e,eij->ij", f, S),
                              eps_O - f @ (a[:, _O] * dT - np.einsum("eij,ej->ei", S, free)))
    e_O = a[:, _O] * dT + np.einsum("eij,ej->ei", S, s_O[None, :] - free)
    strain = np.zeros((m, 6))
    strain[:, _I], strain[:, _O] = eps_I, e_O
    return strain, np.einsum("eij,ej->ei", C, strain - a * dT)


@pytest.mark.parametrize("case", ["thermal_qi_laminate_line2", "thermal_plate_bimetal_line2"])
def test_thermal_laminate(case):
    """In: case. Out: None, the element means of strain and stress through a 1-D layered SG equal the closed-form
    layer solution of _laminate under every load case, within 1e-10 of the largest value. Solid model: each layer
    constant. Classical plate: linear in y3 inside a layer, so the element mean equals the closed form at the
    element's mean y3 (line2 elements give the exact element mean of the out-of-plane strain)."""
    _, _, rs, cases, sg, C_ess, temp_ess, _ = _thermal_run(case)
    n_model = int(sg["header"]["n_model"])
    C, a = np.asarray(C_ess), np.asarray(temp_ess)
    for c, r in zip(cases, rs):
        e, w = r["element"], r["weight"]
        E = int(e.max()) + 1
        mean = lambda v: np.stack([np.bincount(e, w * v[:, k], E) for k in range(v.shape[1])], 1) \
            / np.bincount(e, w, E)[:, None]                                        # noqa: E731
        y3 = mean(r["points"][:, -1:])[:, 0]
        eps = r["macro_strain"]
        if n_model == 3:
            f = np.bincount(e, w, E) / w.sum()
            strain, stress = _laminate(C, a, np.tile(eps[_I], (E, 1)), c["dT"], f, eps[_O])
        else:
            strain, stress = _laminate(C, a, eps[None, :3] + y3[:, None] * eps[None, 3:], c["dT"])
        assert np.abs(mean(r["stress"]) - stress).max() <= 1e-10 * np.abs(stress).max(), c["case"]
        scale = max(np.abs(strain).max(), np.abs(a * c["dT"]).max())
        assert np.abs(mean(r["strain"]) - strain).max() <= 1e-10 * scale, c["case"]


@pytest.mark.parametrize("case", COND)
def test_heat_flux_average(case):
    """In: case. Out: None, under every macro gradient g the local gradient averages to g and the heat flux to
    -k_eff g (the conductivity law of msg_homo), within 1e-10 of the largest value."""
    _, h, rs, cases = _thermal_run(case)[:4]
    for c, r in zip(cases, rs):
        w, g = r["weight"], c["grad"]
        q = -np.asarray(h["k_eff"]) @ g
        assert np.abs(w @ r["temperature_gradient"] / w.sum() - g).max() <= 1e-10 * np.abs(g).max()
        assert np.abs(w @ r["heat_flux"] / w.sum() - q).max() <= 1e-10 * np.abs(q).max()


def test_heat_flux_series_layers():
    """Out: None, two isotropic layers (thermal_cond_two_layer_line2, y3 across): the gradient along the layers is
    g1, g2 in both, across them dT/dy3 = g3 / (k sum f_j / k_j) so that the flux q3 = -g3 / sum f_j / k_j is the
    same in both layers (series conductors), q = -k gradient, at every point within 1e-12."""
    _, _, rs, cases, _, _, _, k_ess = _thermal_run("thermal_cond_two_layer_line2")
    k = np.asarray(k_ess)
    for c, r in zip(cases, rs):
        e, w, g = r["element"], r["weight"], c["grad"]
        f = np.bincount(e, w, len(k)) / w.sum()
        g3 = g[2] / (k[:, 2, 2] * (f @ (1.0 / k[:, 2, 2])))
        grad = np.column_stack([np.full(len(k), g[0]), np.full(len(k), g[1]), g3])[e]
        q = -np.einsum("pij,pj->pi", k[e], grad)
        assert np.abs(r["temperature_gradient"] - grad).max() <= 1e-12 * np.abs(grad).max(), c["case"]
        assert np.abs(r["heat_flux"] - q).max() <= 1e-12 * np.abs(q).max(), c["case"]


def test_load_file_thermal_columns(tmp_path):
    """In: tmp_path. Out: None, the optional columns of a load file after the values (d1 d2 of the refined plate,
    dT, g1 g2 g3) are found by the number of columns, a row of three numbers is the gradient alone, a row of another
    length is refused, and the keys dT and grad of the yaml block are read as the temperature change and the macro
    gradient."""
    (tmp_path / "t.txt").write_text("1 2 3 4 5 6 -3.5 0.1 0.2 0.3\n0 0 1\n1 2 3 4 5 6 7\n")
    c, g, t = read_load_table(str(tmp_path / "t.txt"), "force", 3, 0)
    assert np.array_equal(c["values"], np.arange(1.0, 7.0)) and c["dT"] == -3.5
    assert np.array_equal(c["grad"], [0.1, 0.2, 0.3])
    assert g["values"].size == 0 and np.array_equal(g["grad"], [0.0, 0.0, 1.0]) and "dT" not in g
    assert t["dT"] == 7.0 and "grad" not in t
    (tmp_path / "p.txt").write_text(" ".join(str(float(i)) for i in range(19)) + "\n")
    p = read_load_table(str(tmp_path / "p.txt"), "strain", 2, 1)[0]
    assert np.array_equal(p["d1"], np.arange(6.0, 12.0)) and np.array_equal(p["d2"], np.arange(12.0, 18.0))
    assert p["dT"] == 18.0 and np.array_equal(p["values"], np.arange(6.0))
    (tmp_path / "b.txt").write_text("1 2 3 4 5\n")
    with pytest.raises(InputError, match="has 5 numbers"):
        read_load_table(str(tmp_path / "b.txt"), "strain", 3, 0)
    y = tmp_path / "b.yaml"
    y.write_text("n_model: 3\ndehom:\n  cases:\n  - {case: a, kind: strain, grad: [0, 0, 1]}\n")
    c = read_dehom(str(y))[0]
    assert c["values"].size == 0 and np.array_equal(c["grad"], [0.0, 0.0, 1.0]) and "dT" not in c
