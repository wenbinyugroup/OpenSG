"""The plate law and the thermal stress resultants of laminates against classical lamination theory.

Each laminate is a 1-D SG through the thickness. The test writes its yaml in tmp_path (canonical spelling, one
material block per lamina and ply angle), runs the plate model and compares the result with lamination theory
coded here with numpy alone. No OpenSG function enters the reference.

The laminates are the plate cases of the OpenSG-AI study cte_msg/benchmark_swiftcomp, where SwiftComp 2.1 printed
the same blocks. Their materials, thicknesses and CTEs are written below as literals:
- P1: [0/30/-30/90] of lamina L by ply angles, Kirchhoff-Love and Reissner-Mindlin
- R04: quasi-isotropic AS4/3501-6 [0/45/-45/90]s
- R05: unsymmetric cross-ply T300/914C [0/0/90/90], so B is not zero
- R06: sandwich, E-glass/LY556 [0/90] faces on a PVC foam core, Reissner-Mindlin
- R07: chip package, copper, silver-epoxy die attach and silicon
- P2: bimetal-like strip of two isotropic layers, two 2-node elements per layer

Lamination theory, per element in the SG axes:
- C is the 3-D stiffness in Voigt order [11 22 33 23 13 12] with engineering shear strains, turned by the ply angle
  about y3 (fibre from y1 toward y2). The CTE column turns as a strain.
- Plane stress with the three transverse stresses zero: Q = Cee - Cet inv(Ctt) Cte, e = (11, 22, 12), t = (33, 23, 13).
- A = sum Q (z1 - z0), B = sum Q (z1^2 - z0^2) / 2, D = sum Q (z1^3 - z0^3) / 3, with y3 as the nodes give it.
- Per unit temperature change: b = C a, Q alpha = b_e - Cet inv(Ctt) b_t, NT = sum Q alpha (z1 - z0) and
  MT = sum Q alpha (z1^2 - z0^2) / 2. This is the sign OpenSG prints.

Each entry is measured on its own scale, as in the benchmark's lamination theory check:
- entry (i, j) of [[A, B], [B, D]]: |OpenSG - CLT| / max(sqrt(|Kii Kjj|), 1e-6 max|block|), the floor taken within
  the entry's own block A, B or D, because the blocks carry different units
- entry k of NT or MT: |OpenSG - CLT| / max(|CLT value|, 1e-6 G), G the largest entry of the sum of the absolute ply
  contributions, so that a resultant that is zero by symmetry is measured against the terms that cancel

One 5-node element per ply (nodes in gmsh order: the two ends, then 1/4, 1/2 and 3/4) carries the quadratic bending
warping of each ply exactly, so A, B, D, NT and MT equal lamination theory. A 2-node element holds the transverse
strain constant over the element. A, B, NT and MT stay exact, and D comes out above lamination theory by
sum (Cee - Q) h^3 / 12 over the elements, h the element length. The 2-node test pins that effect.

The same laminates written in the laminate spelling (`sg: plate_1d` with per-ply `sections`, OpenSG's own
plate_sg_dict) give the same law and the same thermal resultants as the canonical spelling. OpenSG 2.2.0 dropped
`cte` on that spelling, so such a yaml gave no thermal result.
"""
import os
import struct

import numpy as np
import pytest

assert struct.calcsize("P") == 8

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

TOL = 1e-6          # per entry, on the scales above
TIGHT = 1e-8        # two OpenSG laws that must be the same numbers
FLOOR = 1e-6
IE, IT = [0, 1, 5], [2, 3, 4]

# ---------------------------------------------------------------- the materials of the benchmark yamls
# engineering = [E1 E2 E3 G12 G13 G23 nu12 nu13 nu23] in Pa, cte per kelvin in the material axes 1 2 3
MATERIALS = {
    # lamina L: book Example 3.2 constants, Example 3.6 CTEs with a3 = a2
    "L": {"type": 1, "engineering": [1.40e11, 1.0e10, 1.0e10, 7.0e9, 7.0e9, 3.36e9, 0.3, 0.3, 0.49],
          "density": 1.6e3, "cte": [-0.43e-6, 13.6e-6, 13.6e-6]},
    "AS4_3501_6": {"type": 1, "engineering": [1.26e11, 1.1e10, 1.1e10, 6.6e9, 6.6e9, 3.928571428571429e9,
                                              0.28, 0.28, 0.4],
                   "density": 1.58e3, "cte": [-1.0e-6, 26.0e-6, 26.0e-6]},
    "T300_914C": {"type": 1, "engineering": [1.38e11, 1.1e10, 1.1e10, 5.5e9, 5.5e9, 3.928571428571429e9,
                                             0.28, 0.28, 0.4],
                  "density": 1.58e3, "cte": [-1.0e-6, 26.0e-6, 26.0e-6]},
    "Eglass_LY556": {"type": 1, "engineering": [5.348e10, 1.77e10, 1.77e10, 5.83e9, 5.83e9, 6.321428571428572e9,
                                                0.278, 0.278, 0.4],
                     "density": 1.95e3, "cte": [8.6e-6, 26.4e-6, 26.4e-6]},
    "PVC_foam": {"type": 0, "E": 1.05e8, "nu": 0.32, "density": 1.0e2, "cte": 35.0e-6},
    "copper": {"type": 0, "E": 1.17e11, "nu": 0.34, "density": 8.96e3, "cte": 16.5e-6},
    "die_attach": {"type": 0, "E": 4.0e9, "nu": 0.35, "density": 3.5e3, "cte": 50.0e-6},
    "silicon": {"type": 0, "E": 1.30e11, "nu": 0.28, "density": 2.33e3, "cte": 2.6e-6},
    "I1": {"type": 0, "E": 73.0e9, "nu": 0.22, "density": 2.54e3, "cte": 5.0e-6},
    "I2": {"type": 0, "E": 3.5e9, "nu": 0.35, "density": 1.2e3, "cte": 60.0e-6},
}

# layers bottom to top: (material, ply angle in degrees, thickness in m), the stack centred on y3 = 0
LAMINATES = {
    "P1": [("L", 0.0, 0.125e-3), ("L", 30.0, 0.125e-3), ("L", -30.0, 0.125e-3), ("L", 90.0, 0.125e-3)],
    "R04": [("AS4_3501_6", t, 0.125e-3) for t in (0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0)],
    "R05": [("T300_914C", t, 0.125e-3) for t in (0.0, 0.0, 90.0, 90.0)],
    "R06": [("Eglass_LY556", 0.0, 0.25e-3), ("Eglass_LY556", 90.0, 0.25e-3), ("PVC_foam", 0.0, 10.0e-3),
            ("Eglass_LY556", 90.0, 0.25e-3), ("Eglass_LY556", 0.0, 0.25e-3)],
    "R07": [("copper", 0.0, 0.2e-3), ("die_attach", 0.0, 0.05e-3), ("silicon", 0.0, 0.5e-3)],
    "P2": [("I1", 0.0, 0.5e-3), ("I2", 0.0, 0.5e-3)],
}

# D11 of the P2 strip on two 2-node elements per layer over D11 of lamination theory. Measured with OpenSG
# (1.0063961527) and equal to the closed form of the module docstring to the printed digits.
P2_D11_FACTOR = 1.0063961527


# ---------------------------------------------------------------- lamination theory (numpy only)
def r_eps(t):
    """Voigt strain rotation for the ply angle t [deg] about y3, order [11 22 33 23 13 12], engineering shears."""
    th = np.deg2rad(t)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c * c, s * s, 0, 0, 0, -s * c],
                     [s * s, c * c, 0, 0, 0, s * c],
                     [0, 0, 1, 0, 0, 0],
                     [0, 0, 0, c, s, 0],
                     [0, 0, 0, -s, c, 0],
                     [2 * s * c, -2 * s * c, 0, 0, 0, c * c - s * s]])


def c_ortho(eng):
    """6x6 stiffness from E1 E2 E3 G12 G13 G23 nu12 nu13 nu23."""
    E1, E2, E3, G12, G13, G23, n12, n13, n23 = (float(v) for v in eng)
    S = np.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / E1, 1 / E2, 1 / E3
    S[0, 1] = S[1, 0] = -n12 / E1
    S[0, 2] = S[2, 0] = -n13 / E1
    S[1, 2] = S[2, 1] = -n23 / E2
    S[3, 3], S[4, 4], S[5, 5] = 1 / G23, 1 / G13, 1 / G12
    return np.linalg.inv(S)


def ply(name, angle):
    """3-D stiffness C and CTE column a of one ply in the SG axes."""
    m = MATERIALS[name]
    if m["type"] == 0:
        E, nu = m["E"], m["nu"]
        G = E / (2.0 * (1.0 + nu))
        C = c_ortho([E, E, E, G, G, G, nu, nu, nu])
        a = np.array([m["cte"]] * 3 + [0.0] * 3)
    else:
        C = c_ortho(m["engineering"])
        a = np.concatenate([np.asarray(m["cte"], float), np.zeros(3)])
    Re = r_eps(angle)
    Rs = np.linalg.inv(Re).T
    return Rs @ C @ Rs.T, Re @ a


def plane_stress(C, a):
    """Q (3x3) and Q alpha (3) of one ply, the three transverse stresses zero."""
    Cet, Ctt = C[np.ix_(IE, IT)], C[np.ix_(IT, IT)]
    Q = C[np.ix_(IE, IE)] - Cet @ np.linalg.solve(Ctt, C[np.ix_(IT, IE)])
    b = C @ a
    return Q, b[IE] - Cet @ np.linalg.solve(Ctt, b[IT])


def interfaces(layers):
    h = np.array([t for _, _, t in layers])
    return np.concatenate([[0.0], np.cumsum(h)]) - h.sum() / 2.0


def clt(layers):
    """[[A, B], [B, D]], [NT MT] and the sum of the absolute ply contributions to [NT MT]."""
    z = interfaces(layers)
    K, th, gross = np.zeros((6, 6)), np.zeros(6), np.zeros(6)
    for (name, angle, _), z0, z1 in zip(layers, z[:-1], z[1:]):
        Q, qa = plane_stress(*ply(name, angle))
        h1, h2, h3 = z1 - z0, (z1 ** 2 - z0 ** 2) / 2.0, (z1 ** 3 - z0 ** 3) / 3.0
        K[:3, :3] += Q * h1
        K[:3, 3:] += Q * h2
        K[3:, :3] += Q * h2
        K[3:, 3:] += Q * h3
        th[:3] += qa * h1
        th[3:] += qa * h2
        gross[:3] += np.abs(qa) * abs(h1)
        gross[3:] += np.abs(qa) * abs(h2)
    return K, th, gross


def linear_element_excess(layers, n_sub):
    """D of 2-node elements minus D of lamination theory: sum (Cee - Q) h^3 / 12, n_sub elements per layer."""
    dD = np.zeros((3, 3))
    for name, angle, t in layers:
        C, a = ply(name, angle)
        Q, _ = plane_stress(C, a)
        dD += n_sub * (C[np.ix_(IE, IE)] - Q) * (t / n_sub) ** 3 / 12.0
    return dD


# ---------------------------------------------------------------- the per-entry scales
def _masks():
    m = {k: np.zeros((6, 6), bool) for k in ("A", "B", "D")}
    m["A"][:3, :3] = True
    m["B"][:3, 3:] = True
    m["B"][3:, :3] = True
    m["D"][3:, 3:] = True
    return m


MASKS = _masks()


def matrix_errors(got, want):
    """Largest error of each block A, B and D of the plate 6x6, every entry on its own scale."""
    got, want = np.asarray(got, float), np.asarray(want, float)
    diag = np.abs(np.diag(want))
    scale = np.sqrt(np.outer(diag, diag))
    out = {}
    for k, m in MASKS.items():
        floor = max(FLOOR * np.abs(want[m]).max(), np.finfo(float).tiny)
        out[k] = float((np.abs(got[m] - want[m]) / np.maximum(scale[m], floor)).max())
    return out


def vector_errors(got, want, gross):
    """Largest error of NT and of MT, every entry on its own scale."""
    got, want = np.asarray(got, float), np.asarray(want, float)
    out = {}
    for k, sl in (("NT", slice(0, 3)), ("MT", slice(3, 6))):
        floor = max(FLOOR * max(np.abs(want[sl]).max(), gross[sl].max()), np.finfo(float).tiny)
        out[k] = float((np.abs(got[sl] - want[sl]) / np.maximum(np.abs(want[sl]), floor)).max())
    return out


def assert_within(errs, keys, tol, what):
    bad = {k: errs[k] for k in keys if not errs[k] <= tol}
    assert not bad, "%s: errors above %.0e: %s (all: %s)" % (what, tol, bad, errs)


# ---------------------------------------------------------------- the yaml (layout of the benchmark yamls)
def _y(v):
    if isinstance(v, dict):
        return "{" + ", ".join("%s: %s" % (k, _y(x)) for k, x in v.items()) + "}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_y(x) for x in v) + "]"
    if isinstance(v, int):
        return str(v)
    return "%.15e" % float(v)


def mesh(layers, nen, n_sub=1):
    """Nodes (y3 ascending) and connectivity of n_sub elements per layer, nen 5 in gmsh order or 2."""
    z = interfaces(layers)
    ends = np.concatenate([np.linspace(z0, z1, n_sub + 1)[:-1] for z0, z1 in zip(z[:-1], z[1:])] + [z[-1:]])
    if nen == 2:
        return list(ends), [[k, k + 1] for k in range(len(ends) - 1)]
    nodes, cells = [], []
    for k, (z0, z1) in enumerate(zip(ends[:-1], ends[1:])):
        nodes += [z0 + f * (z1 - z0) for f in (0.0, 0.25, 0.5, 0.75)]
        cells.append([4 * k, 4 * k + 4, 4 * k + 1, 4 * k + 2, 4 * k + 3])
    nodes.append(ends[-1])
    return nodes, cells


def write_laminate(tmp_path, name, layers, refined, nen=5, n_sub=1):
    """Canonical spelling: one material block per (material, ply angle), the angle key only when not zero."""
    keys, mat_id = [], []
    for mat, angle, _ in layers:
        if (mat, angle) not in keys:
            keys.append((mat, angle))
        mat_id += [keys.index((mat, angle)) + 1] * n_sub
    nodes, cells = mesh(layers, nen, n_sub)
    lines = ["msg: solid", "n_model: 2", "refined: %d" % refined, "nodes:"]
    lines += ["- [%.15e]" % z for z in nodes]
    lines += ["cells:"] + ["- " + _y(c) for c in cells]
    lines += ["mat_id: " + _y(mat_id), "materials:"]
    for k, (mat, angle) in enumerate(keys):
        block = {kk: v for kk, v in MATERIALS[mat].items() if kk not in ("density", "cte")}
        if angle:
            block["angle"] = angle
        block["density"] = MATERIALS[mat]["density"]
        block["cte"] = MATERIALS[mat]["cte"]
        lines.append("  %d: %s" % (k + 1, _y(block)))
    p = os.path.join(str(tmp_path), name + ".yaml")
    with open(p, "w") as f:
        f.write("\n".join(lines) + "\n")
    return p


def run(path, tmp_path, refined):
    from opensg_solid.sg_homo import plate_homo_2d
    return plate_homo_2d(path, n_model=2, refined=refined, plot=False, workdir=str(tmp_path), recovery=False,
                         solver="direct")


def compare(K, th, case):
    want_K, want_th, gross = clt(LAMINATES[case])
    errs = matrix_errors(K, want_K)
    errs.update(vector_errors(th, want_th, gross))
    return errs, want_K, want_th


# ---------------------------------------------------------------- Kirchhoff-Love, 5-node elements
@pytest.mark.parametrize("case", ["P1", "R04", "R05", "R07"])
def test_kirchhoff_love_equals_lamination_theory(tmp_path, case):
    r = run(write_laminate(tmp_path, case + "_KL", LAMINATES[case], refined=0), tmp_path, refined=0)
    th = r["thermal"]
    assert th["model"] == "plate"
    errs, want_K, _ = compare(r["C_eff"], th["resultants"], case)
    assert_within(errs, ("A", "B", "D", "NT", "MT"), TOL, case)
    if case == "R05":
        # the unsymmetric cross-ply: B is a real coupling, so the B check above measures something
        B, d = want_K[:3, 3:], np.abs(np.diag(want_K))
        assert np.abs(B).max() > 0.1 * np.sqrt(d[:3].max() * d[3:].max())


# ---------------------------------------------------------------- Reissner-Mindlin, 5-node elements
@pytest.mark.parametrize("case", ["P1", "R06"])
def test_reissner_mindlin_leading_block_is_the_classical_law(tmp_path, case):
    layers = LAMINATES[case]
    rm = run(write_laminate(tmp_path, case + "_RM", layers, refined=1), tmp_path, refined=1)
    kl = run(write_laminate(tmp_path, case + "_KL", layers, refined=0), tmp_path, refined=0)
    ABDG = np.asarray(rm["ABDG"], float)
    assert ABDG.shape == (8, 8)
    # the leading 6x6 is the Kirchhoff-Love law of the same laminate
    assert_within(matrix_errors(ABDG[:6, :6], kl["C_eff"]), ("A", "B", "D"), TIGHT, case + " RM against KL")
    th = rm["thermal"]
    assert th["model"] == "plate_rm" and len(th["resultants"]) == 8
    assert np.all(np.asarray(th["resultants"][6:]) == 0.0)
    errs, _, _ = compare(ABDG[:6, :6], th["resultants"][:6], case)
    assert_within(errs, ("A", "B", "D", "NT", "MT"), TOL, case + " RM")
    # the transverse shear 2x2: symmetric and positive definite
    G = ABDG[6:, 6:]
    assert np.abs(G - G.T).max() <= 1e-12 * np.abs(G).max()
    assert np.linalg.eigvalsh(0.5 * (G + G.T)).min() > 0.0
    # nothing couples the shear forces to the classical strains
    assert np.all(ABDG[:6, 6:] == 0.0) and np.all(ABDG[6:, :6] == 0.0)


# ---------------------------------------------------------------- 2-node elements
def test_two_node_elements_stiffen_only_d(tmp_path):
    layers = LAMINATES["P2"]
    r = run(write_laminate(tmp_path, "P2_KL", layers, refined=0, nen=2, n_sub=2), tmp_path, refined=0)
    K = np.asarray(r["C_eff"], float)
    errs, want_K, _ = compare(K, r["thermal"]["resultants"], "P2")
    assert_within(errs, ("A", "B", "NT", "MT"), TOL, "P2 on 2-node elements")
    dD = K[3:, 3:] - want_K[3:, 3:]
    D_clt = want_K[3:, 3:]
    # D above lamination theory: the difference is positive semidefinite and not zero
    assert np.linalg.eigvalsh(0.5 * (dD + dD.T)).min() >= -TOL * np.abs(D_clt).max()
    assert dD[0, 0] > 1e-4 * D_clt[0, 0]
    # by the transverse strain held constant over each element, and by the measured factor on D11
    excess = linear_element_excess(layers, n_sub=2)
    assert np.abs(dD - excess).max() <= TOL * np.abs(D_clt).max()
    assert abs(K[3, 3] / D_clt[0, 0] - P2_D11_FACTOR) <= TOL * P2_D11_FACTOR


# ---------------------------------------------------------------- the laminate spelling (sg: plate_1d, sections)
def write_laminate_spelling(tmp_path, name, layers, cte=True):
    """The laminate spelling, written by OpenSG's own plate_sg_dict: one 5-node element per ply, the reference at
    mid-thickness (the canonical yamls above are centred too), every material with its cte, or none with cte=False."""
    import yaml
    from opensg_solid.rm_plate_1D.segment_plate import plate_sg_dict
    db = {}
    for mat, _, _ in layers:
        m = MATERIALS[mat]
        if m["type"] == 1:
            e = m["engineering"]
            E, G, nu = e[0:3], e[3:6], e[6:9]
        else:
            E, nu = [m["E"]] * 3, [m["nu"]] * 3
            G = [m["E"] / (2.0 * (1.0 + m["nu"]))] * 3
        db[mat] = {"E": E, "G": G, "nu": nu, "rho": m["density"]}
        if cte:
            db[mat]["cte"] = m["cte"]
    layup = {"mat_names": [m for m, _, _ in layers], "thick": [t for _, _, t in layers],
             "angles": [a for _, a, _ in layers]}
    doc = plate_sg_dict(layup, db, n_per_layer=1, elem_order=4, fraction=0.5)
    p = os.path.join(str(tmp_path), name + ".yaml")
    with open(p, "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False, default_flow_style=None)
    return p


@pytest.mark.parametrize("case,refined", [("P1", 0), ("R05", 0), ("R07", 0), ("R06", 1)])
def test_laminate_spelling_carries_cte(tmp_path, case, refined):
    layers = LAMINATES[case]
    lam = run(write_laminate_spelling(tmp_path, case + "_lam", layers), tmp_path, refined)
    can = run(write_laminate(tmp_path, case + "_can", layers, refined=refined), tmp_path, refined)
    assert lam.get("thermal") is not None, case + ": the laminate spelling gave no thermal result"
    assert lam["thermal"]["model"] == can["thermal"]["model"]
    key = "ABDG" if refined else "C_eff"
    K_lam, K_can = np.asarray(lam[key], float), np.asarray(can[key], float)
    th_lam = np.asarray(lam["thermal"]["resultants"], float)
    th_can = np.asarray(can["thermal"]["resultants"], float)
    assert th_lam.shape == th_can.shape
    # the same numbers as the canonical spelling: the law entry by entry, and each resultant on its own size, one
    # that is zero by symmetry against 1e-4 of the ply terms that cancel in it (the two spellings rotate the plies
    # by two codes, so such a zero carries round-off: 7.6e-14 of those terms on the R06 sandwich)
    _, _, gross = clt(layers)
    assert_within(matrix_errors(K_lam[:6, :6], K_can[:6, :6]), ("A", "B", "D"), TIGHT,
                  case + " laminate spelling against the canonical")
    floor = 1e-4 * np.repeat([gross[:3].max(), gross[3:].max()], 3)
    dth = np.abs(th_lam[:6] - th_can[:6]) / np.maximum(np.abs(th_can[:6]), floor)
    assert dth.max() <= TIGHT, "%s laminate spelling: resultants against the canonical %s" % (case, dth)
    if refined:
        G_lam, G_can = K_lam[6:, 6:], K_can[6:, 6:]
        assert np.abs(G_lam - G_can).max() <= TIGHT * np.abs(G_can).max()
        assert np.all(th_lam[6:] == 0.0)
    # and lamination theory
    errs, _, _ = compare(K_lam[:6, :6], th_lam[:6], case)
    assert_within(errs, ("A", "B", "D", "NT", "MT"), TOL, case + " laminate spelling")


def test_laminate_spelling_without_cte_has_no_thermal_result(tmp_path):
    r = run(write_laminate_spelling(tmp_path, "R05_nocte", LAMINATES["R05"], cte=False), tmp_path, 0)
    assert r.get("thermal") is None
