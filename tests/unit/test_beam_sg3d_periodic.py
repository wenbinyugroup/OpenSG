"""The periodic 3-D solid beam SG (n_model 1, a 3-D mesh, no `aperiodic`).

The axes are the solid segment route's (sg_segment THE CONTRACT): mesh z
is the beam axis x1, mesh x is x2, mesh y is x3, the frame rows in the
2-D beam SG spelling, the law about the mesh z axis per unit length of
the period.  Until v2.1.1 this route gave no law (NaN in 36 of 36 terms
at refined 1, a singular 4x4 at refined 0): the beam macro map sent a
3-D SG to the n_sg 1 branch, the periodic map tied the mesh-x faces and
the mass matrix integrated a hex8 as a quad.

    (1) a prismatic bar equals its 2-D section and the segment route
    (2) two materials across the section, an off-origin section
    (3) frame rows and the block-angle twin against the 2-D section
    (4) layers along the beam axis: EA, mass exact, EI converging
    (5) the bar's mass matrix in closed form
    (6) a taper is refused before any solve
    (7) SwiftComp 2.1 on the same periodic 3-D deck
    plus the element types and the refused recovery.
"""
import importlib.util
import os
import struct

import numpy as np
import pytest

assert struct.calcsize("P") == 8

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures")
_spec = importlib.util.spec_from_file_location(
    "make_segments", os.path.join(FIX, "solid_segment", "make_segments.py"))
MS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(MS)

PERIODIC = {"msg": "solid", "n_model": 1, "refined": 1}
SEGMENT = {"msg": "solid", "n_model": 1, "refined": 1, "aperiodic": 1}
# the bar of the knowledge base: aluminium, 0.10 m x 0.04 m, 0.2 m along z
AL = dict(name="al", E=[70e9] * 3, G=[70e9 / 2.6] * 3, nu=[0.3] * 3,
          density=2700.0)
BAR = dict(nx=4, ny=2, nz=3, W=0.10, H=0.04, L=0.2, x0=-0.05, y0=-0.02)
# measured on one CPU (see the prints): 3-D periodic against the 2-D
# section 1e-15 to 1e-14 of max|K| on the hex8 bars; the gate is the
# orchestrator's 1e-8
GATE = 1e-8


def _rel(A, B):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    return float(np.max(np.abs(A - B)) / np.max(np.abs(B)))


def _run(path, workdir, **kw):
    from opensg_solid.sg_homo import plate_homo_2d
    return plate_homo_2d(str(path), plot=False, workdir=str(workdir), **kw)


def _bar(folder, name, header=PERIODIC, mats=(AL,), mat_of=None,
         frame_of=None, cut=None, **geo):
    """A hex8 box (tet4 / tet10 with cut 'all' / 'tet10') along mesh z as
    a mesh-dialect yaml; mat_of(row, col, layer) and frame_of(...) pick
    the material name and frame row of every hex."""
    g = dict(BAR, **geo)
    nodes, hexes, rows, cols = MS.box(g["nx"], g["ny"], g["nz"], g["W"],
                                      g["H"], g["L"], g["x0"], g["y0"])
    per_layer = g["nx"] * g["ny"]
    layers = np.arange(len(hexes)) // per_layer
    mask = np.full(len(hexes), cut is not None)
    elems, src = MS.split(hexes, mask)
    if cut == "tet10":
        nodes, elems = MS.to_tet10(nodes, elems)
    names = [(mat_of or (lambda j, i, k: mats[0]["name"]))(
        rows[e], cols[e], layers[e]) for e in src]
    frames = [(frame_of or (lambda j, i, k: MS.IDENTITY))(
        rows[e], cols[e], layers[e]) for e in src]
    return MS.write_yaml(os.path.join(str(folder), name + ".yaml"), nodes,
                         elems, names, frames, list(mats), header=header)


def _section(folder, name, mats=(AL,), mat_of=None, frame_of=None, **geo):
    """The 2-D beam section (quad4, nodes [x y 0]) of the same rectangle and
    in-plane mesh as _bar: the z = 0 layer of its hexes."""
    g = dict(BAR, **geo)
    nodes, hexes, rows, cols = MS.box(g["nx"], g["ny"], 1, g["W"], g["H"],
                                      1.0, g["x0"], g["y0"])
    n2 = (g["nx"] + 1) * (g["ny"] + 1)
    quads = [h[:4] for h in hexes]
    names = [(mat_of or (lambda j, i, k: mats[0]["name"]))(rows[e],
                                                           cols[e], 0)
             for e in range(len(quads))]
    frames = [(frame_of or (lambda j, i, k: MS.IDENTITY))(rows[e], cols[e],
                                                         0)
              for e in range(len(quads))]
    hdr = {"msg": "solid", "n_model": 1, "refined": 1}
    return MS.write_yaml(os.path.join(str(folder), name + ".yaml"),
                         nodes[:n2], quads, names, frames, list(mats),
                         header=hdr)


def _assert_same_law(r3, r2, what, gate=GATE):
    lev = (_rel(r3["C_eff"], r2["C_eff"]), _rel(r3["C_eff_EB"],
                                                r2["C_eff_EB"]),
           _rel(r3["Mass"], r2["Mass"]))
    print("%s: Timoshenko %.2e, EB %.2e, mass %.2e of max" % ((what,) + lev))
    assert r3["n_sg"] == 3 and r2["n_sg"] == 2
    assert all(v < gate for v in lev), lev
    return lev


# ----------------------------------------------- (1) the prismatic identity
def test_prismatic_bar_equals_its_section_and_the_segment(tmp_path):
    r3 = _run(_bar(tmp_path, "bar"), tmp_path)
    r2 = _run(_section(tmp_path, "sec"), tmp_path)
    rs = _run(_bar(tmp_path, "seg", header=SEGMENT), tmp_path)
    assert abs(r3["omega"] - 0.2) < 1e-15 and r3["period"] == r3["omega"]
    assert np.all(np.isfinite(r3["C_eff"]))
    _assert_same_law(r3, r2, "periodic vs 2-D section")
    for key in ("C_eff", "C_eff_EB", "Mass"):
        assert _rel(r3[key], rs[key]) < GATE, key
    # refined 0: the Euler-Bernoulli 4x4 is the law of the .out
    r30 = _run(_bar(tmp_path, "bar_eb"), tmp_path, refined=0)
    r20 = _run(_section(tmp_path, "sec_eb"), tmp_path, refined=0)
    assert r30["law"].shape == (4, 4)
    assert _rel(r30["law"], r20["law"]) < GATE
    assert _rel(r30["law"], r3["C_eff_EB"]) < 1e-12
    K = np.asarray(r3["C_eff"])
    assert np.allclose(K, K.T, rtol=0, atol=1e-12 * np.abs(K).max())


# --------------------------------- (2) two materials, an off-origin section
def _halves(j, i, k):
    return "left" if i < 2 else "right"


LEFT = dict(AL, name="left")
RIGHT = dict(name="right", E=[210e9] * 3, G=[210e9 / 2.6] * 3,
             nu=[0.3] * 3, density=7850.0)


@pytest.mark.parametrize("shift", [(0.0, 0.0), (0.031, -0.017)])
def test_two_materials_and_an_off_origin_section(tmp_path, shift):
    geo = dict(x0=BAR["x0"] + shift[0], y0=BAR["y0"] + shift[1])
    mats = (LEFT, RIGHT)
    r3 = _run(_bar(tmp_path, "bar", mats=mats, mat_of=_halves, **geo),
              tmp_path)
    r2 = _run(_section(tmp_path, "sec", mats=mats, mat_of=_halves, **geo),
              tmp_path)
    _assert_same_law(r3, r2, "two materials, shift %s" % (shift,))
    # the law is about the mesh z axis: an off-origin section couples
    # extension and bending
    if shift != (0.0, 0.0):
        K = np.asarray(r3["C_eff"])
        assert abs(K[0, 4]) > 1e-3 * K[0, 0] * abs(shift[1])


# ------------------------------------------- (3) frame rows and block angle
ORTHO = dict(name="ortho", E=[140e9, 10e9, 10e9], G=[5e9, 5e9, 10e9 / 2.8],
             nu=[0.3, 0.3, 0.4], density=1600.0)


def test_frame_rows_and_the_block_angle_twin(tmp_path):
    row30 = MS.frame_row(30.0)
    r3 = _run(_bar(tmp_path, "bar", mats=(ORTHO,), mat_of=lambda *a: "ortho",
                   frame_of=lambda *a: row30), tmp_path)
    r2 = _run(_section(tmp_path, "sec", mats=(ORTHO,),
                       mat_of=lambda *a: "ortho",
                       frame_of=lambda *a: row30), tmp_path)
    twin = dict(ORTHO, angle=30.0)
    r3a = _run(_bar(tmp_path, "bar_angle", mats=(twin,),
                    mat_of=lambda *a: "ortho"), tmp_path)
    _assert_same_law(r3, r2, "frame rows 30 deg")
    assert _rel(r3a["C_eff"], r3["C_eff"]) < GATE
    # a 30-degree fiber couples extension to the other terms (the frame is
    # applied; a 0-degree fiber gives none of these couplings)
    K = np.asarray(r3["C_eff"])
    d = np.sqrt(np.diag(K))
    assert np.max(np.abs(K[0, 1:]) / (d[0] * d[1:])) > 1e-2


# ------------------------------------ (4) layers along the beam axis, nu = 0
E_A, E_B, RHO_A, RHO_B = 70e9, 210e9, 2700.0, 7850.0
LAY_A = dict(name="a", E=[E_A] * 3, G=[E_A / 2] * 3, nu=[0.0] * 3,
             density=RHO_A)
LAY_B = dict(name="b", E=[E_B] * 3, G=[E_B / 2] * 3, nu=[0.0] * 3,
             density=RHO_B)


def _layered(tmp_path, nz):
    half = nz // 2
    return _run(_bar(tmp_path, "layers_%d" % nz, mats=(LAY_A, LAY_B),
                     mat_of=lambda j, i, k: "a" if k < half else "b",
                     nz=nz), tmp_path)


def test_layers_along_the_beam_axis(tmp_path):
    W, H = BAR["W"], BAR["H"]
    A = W * H
    Eh = 2.0 / (1.0 / E_A + 1.0 / E_B)       # the harmonic mean, equal halves
    I22, I33 = W * H ** 3 / 12.0, H * W ** 3 / 12.0
    errs = []
    for nz in (2, 8):
        r = _layered(tmp_path, nz)
        EB = np.asarray(r["C_eff_EB"])
        assert abs(EB[0, 0] / (A * Eh) - 1.0) < 1e-10
        M = np.asarray(r["Mass"])
        assert abs(M[0, 0] / (A * 0.5 * (RHO_A + RHO_B)) - 1.0) < 1e-12
        e2 = EB[2, 2] / (Eh * I22) - 1.0
        e3 = EB[3, 3] / (Eh * I33) - 1.0
        print("nz %d: EA %.3e, EI2 %+.4e, EI3 %+.4e (relative error)"
              % (nz, EB[0, 0] / (A * Eh) - 1.0, e2, e3))
        assert e2 > 0 and e3 > 0           # the linear hex8 is stiff
        errs.append((e2, e3))
    assert errs[1][0] < errs[0][0] and errs[1][1] < errs[0][1]


# ---------------------------------------------------------- (5) the mass
def test_mass_of_the_bar_in_closed_form():
    from opensg_solid.sg_homo import periodic_beam_mass
    from opensg_solid.sg_mesh import load_sg_input
    sc = load_sg_input(os.path.join(FIX, "f1_prism_periodic.yaml"))
    M, info = periodic_beam_mass(sc)
    m, i22, i33 = 2700 * 0.1 * 0.04, 1.44e-3, 9.0e-3
    assert abs(info["mpus"] / m - 1) < 1e-12 and abs(m - 10.8) < 1e-12
    for got, want in ((M[0, 0], m), (M[1, 1], m), (M[2, 2], m),
                      (M[3, 3], i22 + i33), (M[4, 4], i22), (M[5, 5], i33)):
        assert abs(got / want - 1.0) < 1e-12, (got, want)
    off = M - np.diag(np.diag(M))
    assert np.abs(off).max() < 1e-12 * m
    assert abs(M[3, 3] - 1.044e-2) < 1e-14


def test_the_writer_measure_is_the_period(tmp_path):
    """io.sg_input.sg_omega mirrors the solver: a 3-D beam SG's omega is
    the mesh z span (0.2 m), not the mesh x width (0.1 m)."""
    from opensg_solid.io.sg_input import sg_omega
    from opensg_solid.sg_mesh import load_sg_input
    sc = load_sg_input(os.path.join(FIX, "f1_prism_periodic.yaml"))
    assert abs(sg_omega(sc["nodes"], 3, 1, sc["cells"]) - 0.2) < 1e-15


def test_mass_matrix_2d_refuses_a_3d_sg():
    from opensg_solid.sg_homo import mass_matrix_2d
    from opensg_solid.sg_mesh import load_sg_input
    sc = load_sg_input(os.path.join(FIX, "f1_prism_periodic.yaml"))
    with pytest.raises(ValueError, match="2-D section"):
        mass_matrix_2d(sc, [2700.0])


# ------------------------------------------------- (6) the taper is refused
def test_a_taper_is_refused_before_any_solve(tmp_path, monkeypatch):
    import shutil
    from opensg_solid import sg_homo

    def _never(*a, **k):
        raise AssertionError("the beam solve was reached")
    monkeypatch.setattr(sg_homo, "_beam_homo_kkt", _never)
    p = tmp_path / "taper.yaml"
    shutil.copy(os.path.join(FIX, "f1_taper_periodic.yaml"), p)
    with pytest.raises(ValueError) as e:
        _run(p, tmp_path)
    msg = str(e.value)
    assert "matching end faces" in msg and "aperiodic: 1" in msg
    assert "largest gap 0.01077" in msg
    assert not (tmp_path / "taper.out").exists()


def test_the_command_line_refuses_the_taper(tmp_path):
    import shutil
    from opensg.cli import main
    p = str(tmp_path / "taper.yaml")
    shutil.copy(os.path.join(FIX, "f1_taper_periodic.yaml"), p)
    with pytest.raises(SystemExit, match="aperiodic: 1"):
        main([p])


# --------------------------------------------- (7) SwiftComp 2.1, same deck
# prism_seg_periodic.sc.k (SwiftComp 2.1, 3-D SG of this bar, y1 = mesh z,
# periodic along y1): the Timoshenko 6x6 and the mass diagonal
SWIFTCOMP_TIMO = np.diag([2.8000000E+08, 9.4492419E+07, 9.2726331E+07,
                          4.6187909E+04, 3.8968818E+04, 2.3540863E+05])
SWIFTCOMP_MASS = [10.8, 10.8, 10.8, 1.044e-2, 1.44e-3, 9.0e-3]


def test_swiftcomp_periodic_bar(tmp_path):
    import shutil
    p = tmp_path / "bar.yaml"
    shutil.copy(os.path.join(FIX, "f1_prism_periodic.yaml"), p)
    r = _run(p, tmp_path)
    K = np.asarray(r["C_eff"])
    big = np.abs(SWIFTCOMP_TIMO) > np.abs(SWIFTCOMP_TIMO).max() / 1e3
    # every diagonal term (GJ and EI2 sit below max/1000) and every term
    # above max/1000 to 0.01 % (SwiftComp prints 8 digits)
    for i in range(6):
        assert abs(K[i, i] / SWIFTCOMP_TIMO[i, i] - 1.0) < 1e-4, i
    assert np.all(np.abs(K[big] / SWIFTCOMP_TIMO[big] - 1.0) < 1e-4)
    off = K - np.diag(np.diag(K))
    assert np.abs(off).max() < 1e-12 * np.abs(K).max()
    assert np.allclose(np.diag(r["Mass"]), SWIFTCOMP_MASS, rtol=1e-7)
    out = open(str(tmp_path / "bar.out")).read()
    assert "periodic 3-D SG along mesh z" in out and "6X6 Mass" in out


# ------------------------------------------------------- element types
@pytest.mark.parametrize("cut,gate", [(None, GATE), ("all", GATE),
                                      ("tet10", 1e-4)])
def test_element_types_against_the_end_section(tmp_path, cut, gate):
    """hex8, tet4 and tet10 periodic bars against the segment route's end
    section law (= the 2-D route on the end faces).  A tet10 bar differs
    from its tri6 section by the discretization: the 3-D quadratic space
    holds warping fields the tri6 section does not (measured on one CPU:
    3.0e-5 of max|K| Timoshenko, 7e-8 EB; hex8 and tet4 2e-16 to 4e-16)."""
    r3 = _run(_bar(tmp_path, "bar", cut=cut), tmp_path)
    rs = _run(_bar(tmp_path, "seg", cut=cut, header=SEGMENT), tmp_path)
    end = rs["ends"][0]
    lev = (_rel(r3["C_eff"], end["C_eff"]),
           _rel(r3["C_eff_EB"], end["C_eff_EB"]),
           _rel(r3["Mass"], end["Mass"]))
    print("%s: Timoshenko %.2e, EB %.2e, mass %.2e"
          % ((cut or "hex8",) + lev))
    assert lev[0] < gate and lev[1] < gate and lev[2] < 1e-12


def test_other_3d_elements_are_refused():
    from opensg_solid.sg_homo import check_periodic_beam_ends
    sc = {"nodes": np.zeros((6, 3)), "cells": [[0, 1, 2, 3, 4, 5]]}
    with pytest.raises(ValueError, match="hex8, tet4 or tet10"):
        check_periodic_beam_ends(sc)


# ------------------------------------------------------- the recovery
def test_dehomogenization_is_refused(tmp_path):
    import shutil
    from opensg.cli import main
    p = str(tmp_path / "bar.yaml")
    shutil.copy(os.path.join(FIX, "f1_prism_periodic.yaml"), p)
    with pytest.raises(SystemExit, match="periodic 3-D beam SG"):
        main([p, "D"])


def test_the_api_recovery_is_refused(tmp_path):
    import shutil
    from opensg_solid.sg_dehom import dehom_fields
    p = tmp_path / "bar.yaml"
    shutil.copy(os.path.join(FIX, "f1_prism_periodic.yaml"), p)
    r = _run(p, tmp_path)
    with pytest.raises(ValueError, match="no recovery yet"):
        dehom_fields(r, beam_force=[1.0, 0, 0, 0, 0, 0])
