"""test_failure.py -- every failure criterion of sg_failure against hand values: uniaxial, pure shear, combined.

ISO:     isotropic strengths Xt 100, Xc 150, S 60 (stresses) and limits Xt 0.01, Xc 0.015, S 0.06 (strains)
ANI:     orthotropic strengths Xt 1000, Yt 40, Zt 50, Xc 800, Yc 120, Zc 130, S23 30, S13 60, S12 70, the same
         numbers divided by 1e5 as strain limits
angle:   ply angle of the frame checks (deg)
"""
import struct

import numpy as np
import pytest
import jax

assert struct.calcsize("P") == 8
jax.config.update("jax_enable_x64", True)

from opensg.sg_failure import (CRITERIA, ISOTROPIC, _ply_rotation, _voigt_rotation, failure_index,  # noqa: E402
                               strength_ratio)
from opensg.sg_utilities import C_from_eng, rotate_C, rotate_C_with_matrix  # noqa: E402

ISO = {"Xt": 100.0, "Xc": 150.0, "S": 60.0}
ISO_E = {"Xt": 0.01, "Xc": 0.015, "S": 0.06}
ANI = {"Xt": 1000.0, "Yt": 40.0, "Zt": 50.0, "Xc": 800.0, "Yc": 120.0, "Zc": 130.0, "S23": 30.0, "S13": 60.0,
       "S12": 70.0}
ANI_E = {k: v / 1e5 for k, v in ANI.items()}


def v6(**kw):
    """A stress or strain (6,) from named components s11 s22 s33 s23 s13 s12."""
    out = np.zeros(6)
    for k, x in kw.items():
        out[["s11", "s22", "s33", "s23", "s13", "s12"].index(k)] = x
    return out


# (criterion, strength, values, FI, SR, mode): the FI and SR follow from the formulas by hand
CASES = [
    # max principal stress: largest tension over Xt or largest compression over Xc
    ("max_principal_stress", ISO, v6(s11=50.0), 0.5, 2.0, None),
    ("max_principal_stress", ISO, v6(s11=-75.0), 0.5, 2.0, None),
    ("max_principal_stress", ISO, v6(s12=40.0), 0.4, 2.5, None),                 # principal +-40
    ("max_principal_stress", ISO, v6(s11=30.0, s22=-60.0), 0.4, 2.5, None),     # max(30/100, 60/150)
    # max principal strain: the shear entries are engineering strains, the tensor takes half
    ("max_principal_strain", ISO_E, v6(s11=0.005), 0.5, 2.0, None),
    ("max_principal_strain", ISO_E, v6(s12=0.008), 0.4, 2.5, None),             # principal +-0.004
    ("max_principal_strain", ISO_E, v6(s11=0.002, s22=-0.009), 0.6, 1.0 / 0.6, None),
    # Tresca: (largest - smallest principal stress) / 2 over S
    ("max_shear_stress", ISO, v6(s11=60.0), 0.5, 2.0, None),
    ("max_shear_stress", ISO, v6(s12=30.0), 0.5, 2.0, None),
    ("max_shear_stress", ISO, v6(s11=50.0, s22=-30.0), 2.0 / 3.0, 1.5, None),
    # max shear strain: largest - smallest principal strain (engineering shear) over S
    ("max_shear_strain", ISO_E, v6(s11=0.03), 0.5, 2.0, None),
    ("max_shear_strain", ISO_E, v6(s12=0.03), 0.5, 2.0, None),
    ("max_shear_strain", ISO_E, v6(s11=0.02, s22=-0.01), 0.5, 2.0, None),
    # Mises
    ("mises", ISO, v6(s11=50.0), 0.5, 2.0, None),
    ("mises", ISO, v6(s12=50.0 / np.sqrt(3.0)), 0.5, 2.0, None),
    ("mises", ISO, v6(s11=60.0, s22=60.0), 0.6, 1.0 / 0.6, None),
    # max stress: each component over its own strength, tension or compression by sign
    ("max_stress", ANI, v6(s11=500.0), 0.5, 2.0, None),
    ("max_stress", ANI, v6(s22=-60.0), 0.5, 2.0, None),
    ("max_stress", ANI, v6(s33=25.0), 0.5, 2.0, None),
    ("max_stress", ANI, v6(s23=15.0), 0.5, 2.0, None),
    ("max_stress", ANI, v6(s13=-30.0), 0.5, 2.0, None),
    ("max_stress", ANI, v6(s12=35.0), 0.5, 2.0, None),
    ("max_stress", ANI, v6(s11=400.0, s22=30.0, s12=35.0), 0.75, 4.0 / 3.0, None),
    # max strain: the same with the strain limits
    ("max_strain", ANI_E, v6(s11=-4e-3), 0.5, 2.0, None),
    ("max_strain", ANI_E, v6(s12=3.5e-4), 0.5, 2.0, None),
    ("max_strain", ANI_E, v6(s11=4e-3, s22=3e-4, s12=3.5e-4), 0.75, 4.0 / 3.0, None),
    # Tsai-Hill: uniaxial (s/X)^2, shear (t/S)^2, the strength ratio 1/sqrt(FI)
    ("tsai_hill", ANI, v6(s11=500.0), 0.25, 2.0, None),
    ("tsai_hill", ANI, v6(s22=20.0), 0.25, 2.0, None),
    ("tsai_hill", ANI, v6(s12=35.0), 0.25, 2.0, None),
    ("tsai_hill", ANI, v6(s11=500.0, s12=35.0), 0.5, 1.0 / np.sqrt(0.5), None),
    # Tsai-Wu: FI = a + b, a R^2 + b R = 1; at s11 = 500: b = (1/1000 - 1/800) 500 = -0.125, a = 500^2/(1000 800)
    ("tsai_wu", ANI, v6(s11=500.0), 0.1875, 2.0, None),
    ("tsai_wu", ANI, v6(s11=1000.0), 1.0, 1.0, None),
    ("tsai_wu", ANI, v6(s11=-800.0), 1.0, 1.0, None),
    ("tsai_wu", ANI, v6(s12=35.0), 0.25, 2.0, None),
    # Hashin: fiber and matrix modes, tension and compression
    ("hashin", ANI, v6(s11=500.0), 0.25, 2.0, "tensile fiber"),
    ("hashin", ANI, v6(s11=-400.0), 0.5, 2.0, "compressive fiber"),
    ("hashin", ANI, v6(s22=20.0), 0.25, 2.0, "tensile matrix"),
    # compressive matrix at s22 = -Yc: a = (120/60)^2 = 4, b = ((120/60)^2 - 1)(-1) = -3, FI 1, R = (5 + 3)/8
    ("hashin", ANI, v6(s22=-120.0), 1.0, 1.0, "compressive matrix"),
    # pure shear s12: fiber 0.25 and matrix 0.25, equal ratios go to the matrix mode as in SwiftComp
    ("hashin", ANI, v6(s12=35.0), 0.25, 2.0, "tensile matrix"),
    ("hashin", ANI, v6(s11=500.0, s12=35.0), 0.5, 1.0 / np.sqrt(0.5), "tensile fiber"),
]


@pytest.mark.parametrize("crit, strength, values, fi, sr, mode", CASES)
def test_hand_values(crit, strength, values, fi, sr, mode):
    f, r, m = failure_index(values, strength, crit)
    assert abs(float(f) - fi) <= 1e-13 * max(1.0, fi)
    assert abs(float(r) - sr) <= 1e-13 * sr
    assert (m is None) if mode is None else (str(m) == mode)
    assert float(strength_ratio(values, strength, crit)) == float(r)


def test_tsai_wu_combined():
    """Tsai-Wu with the SwiftComp interaction terms F12 = F33 - F11 - F22 (Recovery.f03 904-947), by hand."""
    s1, s2, t12 = 500.0, 20.0, 35.0
    F1, F2 = 1 / 1000 - 1 / 800, 1 / 40 - 1 / 120
    F11, F22, F33 = 1 / (1000 * 800), 1 / (40 * 120), 1 / (50 * 130)
    a = F11 * s1 ** 2 + F22 * s2 ** 2 + (t12 / 70) ** 2 + (F33 - F11 - F22) * s1 * s2
    b = F1 * s1 + F2 * s2
    f, r, _ = failure_index(v6(s11=s1, s22=s2, s12=t12), ANI, "tsai_wu")
    assert abs(float(f) - (a + b)) <= 1e-14
    assert abs(a * float(r) ** 2 + b * float(r) - 1.0) <= 1e-13


def strengths_of(crit):
    """The strength set a criterion reads: isotropic or not, stresses or strains."""
    if crit in ISOTROPIC:
        return ISO_E if CRITERIA[crit] else ISO
    return ANI_E if CRITERIA[crit] else ANI


@pytest.mark.parametrize("crit", sorted(CRITERIA))
def test_ratio_scales_load_to_failure(crit):
    """Every criterion: the load times its strength ratio sits on the failure surface (FI = 1), random states.
    Loads that never fail the point (ratio inf, possible for Tsai-Wu and compressive Hashin) are left out."""
    scale = 1e-4 if CRITERIA[crit] else 10.0
    v = np.random.default_rng(7).normal(size=(50, 6)) * scale
    _, r, _ = failure_index(v, strengths_of(crit), crit)
    ok = np.isfinite(r)
    assert ok.sum() >= 40
    f1, _, _ = failure_index(v[ok] * r[ok, None], strengths_of(crit), crit)
    assert np.allclose(f1, 1.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("crit", sorted(CRITERIA))
def test_zero_load_never_fails(crit):
    f, r, _ = failure_index(np.zeros(6), strengths_of(crit), crit)
    assert float(f) == 0.0 and np.isinf(float(r))


def test_missing_strength_is_an_error():
    with pytest.raises(ValueError, match="needs the strengths"):
        failure_index(np.zeros(6), {"Xt": 1.0}, "tsai_wu")
    with pytest.raises(ValueError, match="unknown failure criterion"):
        failure_index(np.zeros(6), ISO, "puck")


@pytest.mark.parametrize("angle", [0.0, 30.0, 90.0, -45.0])
def test_frames_match_the_law_input(angle):
    """The material-axes rotation of sg_failure is the one sg_utilities applies to the stiffness: ply angle
    (rotate_C) and element frame (rotate_C_with_matrix)."""
    C_m = C_from_eng([140e9, 10e9, 9e9, 5e9, 4.5e9, 3e9, 0.3, 0.28, 0.45])
    K = _voigt_rotation(_ply_rotation([angle]))[0]
    assert np.abs(K @ C_m @ K.T - rotate_C(C_m, angle)).max() <= 1e-15 * np.abs(C_m).max()
    R_flat = np.linalg.qr(np.random.default_rng(int(angle) + 50).normal(size=(3, 3)))[0].ravel()
    K = _voigt_rotation(R_flat.reshape(3, 3).T)
    assert np.abs(K @ C_m @ K.T - np.asarray(rotate_C_with_matrix(C_m, R_flat))).max() <= 1e-14 * np.abs(C_m).max()


def test_failure_load_file(tmp_path):
    """In: tmp_path.  Out: None, a failure block with kind and a numbers-only load file gives one case per row, the
    inline cases first with the block kind and their position as id, and a load file without kind is refused."""
    import os as _os
    import pytest as _pytest
    from opensg import sg_failure as F
    from opensg.sg_errors import InputError as _InputError
    src = _os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "dehom", "beam_isorect_quad9_r1",
                        "beam_isorect_quad9_r1.yaml")
    p = tmp_path / "sg.yaml"
    p.write_text(open(src).read())
    (tmp_path / "f.txt").write_text("1.0 2.0 3.0 4.0 5.0 6.0\n-1.0 0.0 0.0 0.0 0.0 7.0\n")
    block = {"kind": "force", "loads": "f.txt", "cases": [{"values": [9.0, 0.0, 0.0, 0.0, 0.0, 0.0]}]}
    cases = F._cases(str(p), block)
    assert [c["case"] for c in cases] == ["1", "1", "2"] and {c["kind"] for c in cases} == {"force"}
    assert list(cases[2]["values"]) == [-1.0, 0.0, 0.0, 0.0, 0.0, 7.0]
    with _pytest.raises(_InputError):
        F._cases(str(p), {"loads": "f.txt"})


def test_msg_failure_load_file(tmp_path):
    """In: tmp_path.  Out: None, msg_failure on a failure block with kind and a numbers-only load file: the axial force
    case of the isotropic 1 x 2 rectangle gives sigma11 = F1 / A everywhere, so the von Mises FI is F1 / (A Xt)."""
    import os as _os
    from opensg import msg_failure
    src = _os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "dehom", "beam_isorect_quad9_r1",
                        "beam_isorect_quad9_r1.yaml")
    text = open(src).read()
    mat = "  1: {type: 0, E: 2600000000.0, nu: 0.3, density: 1.0}"
    assert mat in text
    text = text.replace(mat, mat[:-1] + ", strength: {Xt: 50000000.0, Xc: 70000000.0, S: 30000000.0}}")
    text += "failure:\n  criterion: mises\n  kind: force\n  loads: f.txt\n"
    (tmp_path / "sg.yaml").write_text(text)
    (tmp_path / "f.txt").write_text("1.0e6 0 0 0 0 0\n0 0 0 0 1.0e6 0\n")
    r = msg_failure(str(tmp_path / "sg.yaml"))
    assert [c["case"] for c in r["cases"]] == ["1", "2"]
    fi = 1.0e6 / (2.0 * 5.0e7)
    for part in ("element", "point"):
        assert np.allclose(r["cases"][0][part]["fi"], fi, rtol=1e-10)
        assert np.allclose(r["cases"][0][part]["sr"], 1.0 / fi, rtol=1e-10)


def test_failure_command(tmp_path):
    """In: tmp_path.  Out: None, opensg case.yaml F writes the failure index, first-failure and envelope files: the
    axial case and the axial first-failure load of the isotropic 1 x 2 rectangle follow from sigma11 = F1 / A, and a
    yaml without a failure block is refused."""
    import os as _os
    import pytest as _pytest
    from opensg.sg_main import main
    src = _os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "dehom", "beam_isorect_quad9_r1",
                        "beam_isorect_quad9_r1.yaml")
    text = open(src).read()
    mat = "  1: {type: 0, E: 2600000000.0, nu: 0.3, density: 1.0}"
    plain = tmp_path / "plain.yaml"
    plain.write_text(text)
    text = text.replace(mat, mat[:-1] + ", strength: {Xt: 50000000.0, Xc: 70000000.0, S: 30000000.0}}")
    text += ("failure:\n  criterion: mises\n  kind: force\n  loads: f.txt\n  strengths: force\n"
             "  envelope: {kind: force, directions: [1, 5]}\n")
    p = tmp_path / "sg.yaml"
    p.write_text(text)
    (tmp_path / "f.txt").write_text("1.0e6 0 0 0 0 0\n")
    assert main([str(p), "F"]) == 0
    rows = [ln.split() for ln in open(tmp_path / "sg_failure.txt") if ln[:1] != "#" and ln.strip()]
    assert rows[0] == ["element", "FI", "SR"]
    assert np.allclose([float(r[1]) for r in rows[1:]], 0.01, rtol=1e-10)
    strength = np.loadtxt(tmp_path / "sg_strength.txt", skiprows=3, max_rows=6)
    assert np.allclose(strength[0, 1:], 2.0 * 5.0e7, rtol=1e-10)
    envelope = np.loadtxt(tmp_path / "sg_envelope.txt", skiprows=3)
    assert np.allclose(envelope[0, 1:], [2.0 * 5.0e7, 0.0], rtol=1e-10, atol=1e-6)
    with _pytest.raises(SystemExit, match="no failure block"):
        main([str(plain), "F"])
