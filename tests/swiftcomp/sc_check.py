"""sc_check.py -- the SwiftComp comparison of OpenSG's local fields and the test markers of the SwiftComp and CI sets.

case:      one folder of tests/swiftcomp: <case>_loads.txt (strain rows lc01, lc02, ...), <case>_force_loads.txt (force
           rows, the lcNN after them) and lcNN/<deck>.sc.sg (SwiftComp local analysis, round 3)
yaml:      the SG yaml of the case in tests/solid (the same SG SwiftComp ran, the .sc.k of its homogenization test)
rows:      SwiftComp .sc.sg rows compared, None for all of them
c:         one case dict of a tests/solid or tests/shell manifest
"""
import struct
assert struct.calcsize("P") == 8

import os
import re
import sys

import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import pytest
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(HERE)
sys.path.insert(0, TESTS)
import homo_check  # noqa: E402

GATE = 1e-7         # SwiftComp prints 8 significant digits, the largest difference seen is 4.9e-8 (work/DC/README.md)
COMP = ["11", "22", "33", "23", "13", "12"]          # OpenSG xx yy zz yz xz xy = SwiftComp 11 22 33 23 13 12
FLOAT = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][-+]?\d+)?")

# The CI set (.github/workflows/tests.yml runs pytest -m ci): homogenization cases of tests/solid and tests/shell,
# one per capability, and the dehomogenization cases of tests/swiftcomp checked at three points.
CI_HOMO = {
    "beam_prism_quad4_r0",              # beam, classical (Euler-Bernoulli)
    "beam_isorect_quad9_r1",            # beam, Timoshenko
    "plate_layup_line5_r0",             # plate, classical, 1-D layup SG
    "plate_layup_line5_r1",             # plate, refined (Reissner-Mindlin), 1-D layup SG
    "plate_cube_tet10_r1",              # plate, refined, 3-D SG
    "solid_cube_bilayer_tet10",         # solid, 3-D SG
    "solid_udcomp_frames_tri3",         # solid, 2-D SG with element frames
    "thermal_solid_two_phase_hex8",     # thermal, solid: law and CTE
    "thermal_beam_two_material_eb",     # thermal, beam: thermal resultants
    "cond_two_phase_tet10",             # conduction
    "plate_void_quad4_2d",              # void (no material in part of the SG)
}
# The shell line case of the CI set, line_laminate_square (tests/shell, stored reference, SwiftComp has none), is run
# by its node id in .github/workflows/tests.yml: tests/shell carries no ci marker yet.
CI_DEHOM = ["beam_prism_quad4_r0", "plate_layup_line5_r0", "solid_udcomp_frames_tri3"]


def marks(c):
    """In: c. Out: the pytest marks of the case: slow (manifest), swiftcomp (a .sc.k benchmark), ci (in CI_HOMO)."""
    out = [pytest.mark.slow] if c["slow"] else []
    if any(b["kind"] == "swiftcomp" for b in c["benchmark"]):
        out.append(pytest.mark.swiftcomp)
    if c["case"] in CI_HOMO:
        out.append(pytest.mark.ci)
    return out


def solid_yaml(case):
    """In: case. Out: path of the case's yaml in tests/solid."""
    for c in homo_check.load_manifest(os.path.join(TESTS, "solid", "manifest.json")):
        if c["case"] == case:
            return os.path.join(c["root"], c["yaml"])
    raise KeyError("%s is not a case of tests/solid/manifest.json" % case)


def read_sc_sg(path):
    """In: .sc.sg path. Out: coordinates (P, n_sg), strain (P, 6), stress (P, 6). Lines starting with # are skipped.
    Columns: n_sg coordinates, e11 e22 e33 2e23 2e13 2e12, s11 s22 s33 s23 s13 s12 (n_sg from the column count)."""
    rows = [[float(t.replace("D", "E").replace("d", "e")) for t in FLOAT.findall(l)]
            for l in open(path) if l.strip() and not l.startswith("#")]
    n_col = len(rows[0])
    if any(len(r) != n_col for r in rows):
        raise ValueError("%s: rows with different column counts" % path)
    a_pc = np.array(rows)
    n_sg = n_col - 12
    return a_pc[:, :n_sg], a_pc[:, n_sg:n_sg + 6], a_pc[:, n_sg + 6:n_sg + 12]


def fit_at(x_od, f_ok, elem_o, x_sd, n_elem):
    """In: OpenSG points x_od, fields f_ok, element of each point elem_o, SwiftComp points x_sd (element by element,
    the same count per element), n_elem. Out: f_ok fitted per element and evaluated at x_sd, max fit residual / max |f|.
    Basis: 2-D SG Q2 (x^a y^b, a, b <= 2, exact on the quad9 rectangles), 3-D SG linear (exact in a straight tet10)."""
    d = x_od.shape[1]
    pw = [(a, b) for a in range(3) for b in range(3)] if d == 2 else [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    order = np.argsort(elem_o, kind="stable")
    x_eqd = x_od[order].reshape(n_elem, -1, d)
    f_eqk = f_ok[order].reshape(n_elem, x_eqd.shape[1], -1)
    x_esd = x_sd.reshape(n_elem, -1, d)
    out, res = np.zeros((n_elem, x_esd.shape[1], f_ok.shape[1])), 0.0
    for e in range(n_elem):
        c, h = x_eqd[e].mean(0), np.ptp(x_eqd[e], axis=0)
        basis = lambda x: np.stack([np.prod(((x - c) / h) ** np.array(p), axis=1) for p in pw], 1)  # noqa: E731
        A = basis(x_eqd[e])
        coef = np.linalg.lstsq(A, f_eqk[e], rcond=None)[0]
        res = max(res, float(np.abs(A @ coef - f_eqk[e]).max()))
        out[e] = basis(x_esd[e]) @ coef
    return out.reshape(-1, f_ok.shape[1]), res / float(np.abs(f_ok).max())


def rel(d_pc, scale):
    """In: differences, scale (max |SwiftComp| over the file). Out: max |d| / scale, its component."""
    i = np.unravel_index(np.argmax(np.abs(d_pc)), d_pc.shape)[1]
    return float(np.abs(d_pc).max() / scale), COMP[i]


def compare_case(case, rows=None):
    """In: case, rows. Out: {lcNN: numbers}. OpenSG: msg_homo once, msg_dehom with the case's load table. Same Gauss
    points on both sides (quad4, tri3, line5): matched by coordinates, compared point by point. Different Gauss
    points (quad9 9 vs 16, tet10 4 vs 24): OpenSG's field of each element is fitted exactly and evaluated at
    SwiftComp's points (work/DC/README.md). Error = max |OpenSG - SwiftComp| / max |SwiftComp| over the file, strain
    and stress separately."""
    from opensg.sg_dehom import _model, msg_dehom, read_load_table
    from opensg.sg_homo import msg_homo
    folder = os.path.join(HERE, case)
    yaml_path = solid_yaml(case)
    cases = [c for kind, name in (("strain", "_loads.txt"), ("force", "_force_loads.txt"))
             for c in read_load_table(os.path.join(folder, case + name), kind, *_model(yaml_path))]
    cases = [dict(c, case="lc%02d" % (i + 1)) for i, c in enumerate(cases)]
    homo = msg_homo(yaml_path)
    res = dict(zip([c["case"] for c in cases], msg_dehom(yaml_path, homo=homo, cases=cases)))
    out = {}
    for lc in sorted(d for d in os.listdir(folder) if d.startswith("lc")):
        sg_file = [f for f in os.listdir(os.path.join(folder, lc)) if f.endswith(".sc.sg")][0]
        x_sd, eps_s, sig_s = read_sc_sg(os.path.join(folder, lc, sg_file))
        r = res[lc]
        x_od = np.asarray(r["points"])[:, :x_sd.shape[1]]
        eps_o, sig_o = np.asarray(r["strain"]), np.asarray(r["stress"])
        elem_o = np.asarray(r["element"])
        n_elem = int(elem_o.max()) + 1
        size = float(np.ptp(x_od, axis=0).max())
        dist, j = cKDTree(x_od).query(x_sd)
        info = dict(points_swiftcomp=int(x_sd.shape[0]), points_opensg=int(x_od.shape[0]))
        if dist.max() <= 1e-6 * size and len(np.unique(j)) == len(j):
            info.update(match="point", point_distance=float(dist.max() / size))
            d_eps, d_sig = eps_o[j] - eps_s, sig_o[j] - sig_s
        else:
            assert x_sd.shape[0] % n_elem == 0, "%s %s: points do not match and the file is not whole" % (case, lc)
            fe, r1 = fit_at(x_od, eps_o, elem_o, x_sd, n_elem)
            fs, r2 = fit_at(x_od, sig_o, elem_o, x_sd, n_elem)
            info.update(match="fit", fit_residual=max(r1, r2))
            d_eps, d_sig = fe - eps_s, fs - sig_s
        pick = slice(None) if rows is None else np.asarray(rows)
        info["rows"] = "all" if rows is None else [int(i) for i in rows]
        info["strain_err"], info["strain_comp"] = rel(d_eps[pick], np.abs(eps_s).max())
        info["stress_err"], info["stress_comp"] = rel(d_sig[pick], np.abs(sig_s).max())
        out[lc] = info
    return out


def row_count(case):
    """In: case. Out: number of rows in the .sc.sg of its first load case."""
    lc = os.path.join(HERE, case, "lc01")
    sg_file = [f for f in os.listdir(lc) if f.endswith(".sc.sg")][0]
    return sum(1 for l in open(os.path.join(lc, sg_file)) if l.strip() and not l.startswith("#"))


def assert_gate(case, out):
    """In: case, compare_case result. Out: None, fails if a load case misses GATE."""
    bad = ["%s %s: strain %.2e (%s), stress %.2e (%s)" % (case, lc, v["strain_err"], v["strain_comp"],
                                                           v["stress_err"], v["stress_comp"])
           for lc, v in out.items() if not (v["strain_err"] <= GATE and v["stress_err"] <= GATE)]
    assert not bad, "above %.0e:\n%s" % (GATE, "\n".join(bad))
