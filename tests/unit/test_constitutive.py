"""sg_constitutive against saved numbers of benchmark.

DATA:  tests/unit/data/constitutive: block products, solutions and old outputs of the 2UC plate shear reduction,
       the 2UC classical law, the bimetal Timoshenko beam and the cross-ply thermal plate
"""
import os
import struct

import numpy as np
import pytest
import jax

assert struct.calcsize("P") == 8
jax.config.update("jax_enable_x64", True)

from opensg import sg_constitutive as K           # noqa: E402
from opensg.sg_types import SG                    # noqa: E402
from conftest import read_dat                 # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "data", "constitutive")


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    return float(np.max(np.abs(a - b))) / max(float(np.max(np.abs(b))), 1e-300)


@pytest.fixture(scope="module")
def lad():
    return read_dat(os.path.join(DATA, "plate2uc_ladder.dat"))


def test_classical():
    z = read_dat(os.path.join(DATA, "plate2uc_classical.dat"))
    C = K.classical(z["D_bar"], z["Dhe"], z["V0"], float(z["omega"]))
    assert rel(C, z["C_eff"]) <= 1e-14


def test_plate_ladder_from_products(lad):
    z = lad
    p = {k[2:]: v for k, v in z.items() if k.startswith("p_")}
    V0, V11, V12 = z["out_V0"], z["out_V11"], z["out_V12"]
    A6 = K.classical(z["D_ee"], z["D_he"], V0, 1.0)
    assert rel(A6, z["out_A6"]) <= 1e-12
    D1, D2 = K.rm_first_order_rhs(p["V0_h1"], p["V0_h1T"], z["D_l1e"],
                                  p["V0_h2"], p["V0_h2T"], z["D_l2e"])
    assert rel(np.concatenate([D1, D2], 1), z["rhs1"]) <= 1e-14
    Hb = K.rm_H_blocks(V0, p["V0_l11"], p["V0_l12"], p["V0_l22"], D1, D2,
                       V11, V12)
    for i, b in enumerate(Hb):
        assert rel(b, z["ls_arg%d" % (i + 1)]) <= 1e-14
    G, X, ev, Us, c1, c2 = K.rm_reduction(A6, *Hb)
    assert ev > 0
    assert rel(G, z["out_G_msg"]) <= 1e-12
    assert rel(X, z["out_X"]) <= 1e-12
    assert abs(Us - float(z["out_Ustar_rel"])) <= 1e-12
    V11b, V12b = K.rm_v1bar(V11, V12, c1, c2)
    assert rel(V11b, z["out_V11bar"]) <= 1e-12
    assert rel(V12b, z["out_V12bar"]) <= 1e-12


def test_rm_reduction_old_args(lad):
    G, X, ev, Us, c1, c2 = K.rm_reduction(*[lad["ls_arg%d" % i]
                                            for i in range(6)])
    assert rel(G, lad["out_G_msg"]) <= 1e-14
    assert rel(X, lad["out_X"]) <= 1e-14


def test_timoshenko_beam():
    z = read_dat(os.path.join(DATA, "bimetal_timoshenko.dat"))
    bb, DhlTV0Dle = K.timoshenko_rhs(z["DhlV0"], z["DhlTV0"], z["Dle"],
                                     z["Psi"], z["Dc"])
    assert rel(bb, z["bb"]) <= 1e-14
    assert rel(DhlTV0Dle, z["DhlTV0Dle"]) <= 1e-14
    V0DllV0 = z["V0"].T @ z["DllV0"]
    assert rel(V0DllV0, z["V0DllV0"]) <= 1e-14
    Deff, B, C, V1s = K.timoshenko(z["V1s_raw"], z["V0"], z["D_eff"],
                                   V0DllV0, z["DhlV0"], DhlTV0Dle,
                                   z["Psi"], z["Dc"])
    assert rel(Deff, z["Deff"]) <= 1e-14
    assert rel(B, z["B_tim"]) <= 1e-13  # B has roundoff zeros (3e-18) of either sign
    assert rel(C, z["C_tim"]) <= 1e-14
    assert rel(V1s, z["V1s"]) <= 1e-14
    D6 = K.timoshenko_from_blocks(z["D_eff"], B, C)
    assert float(np.max(np.abs(np.asarray(D6) - np.asarray(Deff)))) <= 1e-15 * float(np.max(np.abs(Deff)))


def test_thermal():
    z = read_dat(os.path.join(DATA, "plate_thermal.dat"))
    t = K.thermal_const_law("plate", z["C"], z["beta"], float(z["rec"]))
    assert rel(t["strains"], z["strains"]) <= 1e-14
    assert t["resultant_labels"] == K.THERMAL_LABELS["plate"][0]
    assert K.thermal_reciprocity([1.0, 2.0], [1.0, 2.0]) == 0.0
    rm = K.thermal_const_law("plate_rm", np.eye(8), np.arange(8.0), 0.0)
    assert len(rm["strain_labels"]) == 8



def test_mass_law():
    """Closed forms: a b x h rectangle (quad4, shifted origin) for the beam, the bimetal 1-D SG for the plate, the
    volume average for the solid, a straight laminated wall for the shell line element."""
    b, h, x0, y0 = 2.0, 0.5, 0.3, -0.2
    xs, ys = np.linspace(x0, x0 + b, 5), np.linspace(y0, y0 + h, 3)
    pts = np.array([[x, y] for y in ys for x in xs])
    cells = [[j * 5 + i, j * 5 + i + 1, (j + 1) * 5 + i + 1, (j + 1) * 5 + i] for j in range(2) for i in range(4)]
    sg = SG(materials={1: {"density": 3.0}, 2: {}}, mat_id=np.ones(8, int))
    r = K.mass_law(1, 1.0, sg, pts, cells)
    m, c2, c3 = 3.0 * b * h, x0 + b / 2, y0 + h / 2
    M = r["mass"]
    assert abs(M[0, 0] - m) <= 1e-14 * m
    assert rel(r["mass_center"], [c2, c3]) <= 1e-14
    assert abs(M[4, 4] - m * (h * h / 12 + c3 * c3)) <= 1e-13 * m
    assert abs(M[5, 5] - m * (b * b / 12 + c2 * c2)) <= 1e-13 * m
    assert abs(M[4, 5] + m * c2 * c3) <= 1e-13 * m and abs(M[0, 5] + m * c2) <= 1e-14 * m
    assert abs(r["i22"] - m * h * h / 12) <= 1e-13 * m and abs(r["i33"] - m * b * b / 12) <= 1e-13 * m
    assert abs(r["angle"]) <= 1e-12  # roundoff angle (3e-15 rad on some machines)
    sg2 = SG(materials={1: {"density": 2540.0}, 2: {"density": 1200.0}}, mat_id=np.array([1, 1, 2, 2]))
    z = np.linspace(-5e-4, 5e-4, 5)[:, None]
    p = K.mass_law(2, 1.0, sg2, z, [[0, 1], [1, 2], [2, 3], [3, 4]])
    assert abs(p["mass"][3, 3] - 3740.0 * 5e-4 ** 3 / 3) <= 1e-14 * p["mass"][3, 3]        # SwiftComp line2: 15/16
    assert abs(p["mass"][0, 4] - (1200.0 - 2540.0) * 5e-4 ** 2 / 2) <= 1e-14 * 1e-3
    assert abs(K.mass_law(3, b * h, sg, pts, cells)["density"] - 3.0) <= 1e-14
    t, L, ref = 0.01, 2.0, 0.0
    shell = SG(msg="shell", materials=[{"name": "a", "density": 1000.0}, {"name": "b"}],
               sections=[{"layup": [["a", t / 2, 0.0], ["b", t / 2, 0.0]]}])
    w = K.mass_law(1, 1.0, shell, np.array([[0.0, 0.0], [L / 2, 0.0], [L, 0.0]]), [[0, 1], [1, 2]],
                   np.array([[0.0, 1.0], [0.0, 1.0]]), np.array([0, 0]), ref)
    mw = 1000.0 * t / 2 * L
    assert abs(w["mass"][0, 0] - mw) <= 1e-14 * mw
    assert rel(w["mass_center"], [L / 2, t / 4]) <= 1e-14
    assert abs(w["mass"][4, 4] - 1000.0 * L * (t / 2) ** 3 / 3) <= 1e-14 * w["mass"][4, 4]


def _tube(nt, nn, R, Lz):
    """Shell surface tube, one element along x1: points (V, 3) beam axis first, cells (gmsh order), inward e3."""
    th = np.linspace(0.0, 2 * np.pi, 2 * nt + 1)[:-1]
    P = np.array([[z, R * np.cos(a), R * np.sin(a)] for z in (0.0, Lz / 2, Lz) for a in th])
    n = lambda i, j: j * 2 * nt + i % (2 * nt)                               # noqa: E731
    cells, e3 = [], []
    for i in range(0, 2 * nt, 2):
        c = [n(i, 0), n(i + 2, 0), n(i + 2, 2), n(i, 2)]
        m = [n(i + 1, 0), n(i + 2, 1), n(i + 1, 2), n(i, 1)]
        if nn == 6:
            cells += [c[:3] + [m[0], m[1], n(i + 1, 1)], [c[0], c[2], c[3], n(i + 1, 1), m[2], m[3]]]
        else:
            cells.append(c + m + ([n(i + 1, 1)] if nn == 9 else []))
        e3 += [[0.0, -np.cos(th[i + 1]), -np.sin(th[i + 1])]] * (2 if nn == 6 else 1)
    return P, cells, np.array(e3)


def test_mass_law_quadratic_surfaces():
    """8- and 9-node quads and 6-node triangles on a tube (n_theta = 32, OML reference) against the closed form of
    the wall integral m = rho t 2 pi R, M44 = rho 2 pi R (R^3 - (R - t)^3) / 3: measured 1.5e-6 and 4.7e-6
    (work/MS/gate_r3.txt), error of order h^4. Equal principal inertias flagged, angle 0."""
    rho, t, R, Lz = 1500.0, 0.05, 1.0, 0.5
    shell = SG(msg="shell", materials=[{"name": "a", "density": rho}], sections=[{"layup": [["a", t, 0.0]]}])
    m, polar = rho * t * 2 * np.pi * R, rho * 2 * np.pi * R * (R ** 3 - (R - t) ** 3) / 3
    for nn in (8, 9, 6):
        P, cells, e3 = _tube(32, nn, R, Lz)
        r = K.mass_law(1, Lz, shell, P, cells, e3, np.zeros(len(cells), int), 0.0)
        assert abs(r["mass"][0, 0] / m - 1) <= 2e-6 and abs(r["mass"][3, 3] / polar - 1) <= 6e-6
        assert r["principal_equal"] and r["angle"] == 0.0


def test_mass_law_principal_equal():
    """A square turned by 17 degrees: equal principal inertias, flag set, angle 0 (the pre-edit code gave 29.5
    degrees from round-off). A 2 x 1 rectangle turned by 30 degrees: no flag, angle 30."""
    for b, a, equal in ((1.0, 17.0, True), (2.0, 30.0, False)):
        xs, ys = np.linspace(-b / 2, b / 2, 5), np.linspace(-0.5, 0.5, 5)
        c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
        P = np.array([[x, y] for y in ys for x in xs]) @ np.array([[c, s], [-s, c]])
        cells = [[j * 5 + i, j * 5 + i + 1, (j + 1) * 5 + i + 1, (j + 1) * 5 + i] for j in range(4) for i in range(4)]
        r = K.mass_law(1, 1.0, SG(materials={1: {"density": 7.0}}, mat_id=np.ones(16, int)), P, cells)
        assert r["principal_equal"] is equal
        assert abs(r["angle"] - (0.0 if equal else a)) <= 1e-12
