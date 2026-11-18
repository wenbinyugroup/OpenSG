"""F7: frames of the end-ring yamls written by the shell segment route.

The segment route (sg_mesh.extract, write_yaml=True) writes each end
cross-section as a runnable 1-D shell ring with its nodes in ring axes
[cross1, cross2, axial].  Up to v2.1.1 the frame rows were copied unchanged
from the parent quad, i.e. left in SEGMENT axes, while the ring loader
(load_ring_ref, build_rm_bundle, mass_matrix_ring) reads them in ring axes:
on a beam-axis-x tube every written element had e1 . x1 = 0 and e2 / e3
rotated by up to 90 degrees, and the ring route ran the file with exit 0 and
a wrong law at the OML (cylinder below: GA2 = GA3 -1.6 %, GJ +9.1 %,
EI2 = EI3 +11.1 %, spurious K23 -7.1e8 N and K56 1.4e9 N m^2; mass I22 0.33 %
off I33 and I23 = -28 kg m).  The fix permutes every frame vector with the
node permutation.

Gates (each fails on v2.1.1):
  1. the written rings of a small isotropic cylinder segment, run through
     the ring CLI route (build_rm_bundle) at the OML and at center, give the
     segment's in-memory C6L / C6R within 1e-5 of max|K| (the CLI refits the
     wall shear G by MSG, the segment keeps its own G: 6.6e-6 here); through
     the plain ring loader (load_ring_ref + c6, the segment's own G) within
     1e-10; and through the CLI route equal to the CLI law of the same ring
     written from scratch in ring convention within 1e-10.  (The CLI-vs-
     segment difference is the shear-G refit, O(h^2): 1.49e-5 at 32 hoop
     elements, 6.6e-6 at the 48 used here; the frames are gated by the 1e-10
     comparisons.)
  2. every written element has e1 = [0, 0, 1], e2 = its unit tangent a -> b
     and e3 = e1 x e2 pointing into the section (signed-area rule);
  3. mass_matrix_ring of the written isotropic tube ring: I22 = I33 to 1e-10
     relative and I23 = 0, at the OML and at center;
  4. a [45/-45] elliptical tube and a tapered (conical) tube: the written
     rings through the loader equal the in-memory C6L / C6R within 1e-10 of
     max|K| at the OML; the ellipse's ring through the CLI route equals the
     CLI law of the same ring written from scratch in ring convention within
     1e-10; the cone's written e1 / e3 keep the parent quad's tilt out of
     the section plane (about 11 deg) exactly as the in-memory ring uses them.

Variables: R, T (radius, wall), NC, NL, L (hoop / axial quads, length),
ISO / ANI (material cards), build_segment (writes a segment yaml), _ring
(written ring arrays), _scratch_ring (ring-convention twin).
"""
import math
import os
import struct

import numpy as np
import pytest
import yaml

assert struct.calcsize("P") == 8
import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)

from opensg_shell.sg_homo import segment_timo_from_3dyaml, build_rm_bundle  # noqa: E402
from opensg_shell.sg_mesh import load_ring_ref, c6  # noqa: E402
from opensg_shell.pynumad.sg_props import mass_matrix_ring  # noqa: E402

R, T, NC, NL, L = 1.0, 0.1, 48, 2, 0.4
ISO = {"name": "iso", "density": 1800.0,
       "elastic": {"E": [70e9] * 3, "G": [26.923e9] * 3, "nu": [0.3] * 3}}
ANI = {"name": "ani", "density": 1800.0,
       "elastic": {"E": [37e9, 9e9, 9e9], "G": [4e9] * 3, "nu": [0.3] * 3}}
HDR = "n_model: 1\nrefined: 1\nmsg: shell\naperiodic: 1\n"


def _yz(kind, th, x):
    if kind == "ellipse":
        return R * math.cos(th), 0.6 * R * math.sin(th)
    r = R - 0.2 * x if kind == "cone" else R
    return r * math.cos(th), r * math.sin(th)


def build_segment(path, kind):
    """Closed quad segment along x; frame per quad: e1 = the mean axial edge
    direction, e2 = the hoop edge direction made normal to e1, e3 = e1 x e2
    (inward: the hoop runs counter-clockwise in (y, z))."""
    mat = ANI if kind == "ellipse" else ISO
    lay = ([["ani", T / 2, 45.0], ["ani", T / 2, -45.0]] if mat is ANI
           else [["iso", T, 0.0]])
    P = np.array([[j * L / NL, *_yz(kind, 2 * math.pi * k / NC, j * L / NL)]
                  for j in range(NL + 1) for k in range(NC)])
    els, ori = [], []
    for j in range(NL):
        for k in range(NC):
            q = [j * NC + k, j * NC + (k + 1) % NC, (j + 1) * NC + (k + 1) % NC, (j + 1) * NC + k]
            X = P[q]
            e1 = (X[3] - X[0]) + (X[2] - X[1]); e1 /= np.linalg.norm(e1)
            g2 = (X[1] - X[0]) + (X[2] - X[3])
            e2 = g2 - e1 * (g2 @ e1); e2 /= np.linalg.norm(e2)
            els.append([v + 1 for v in q])
            ori.append([float(v) for v in np.concatenate([e1, e2, np.cross(e1, e2)])])
    d = {"nodes": P.tolist(), "elements": els,
         "sections": [{"elementSet": "wall", "layup": lay}],
         "sets": {"element": [{"name": "wall", "labels": list(range(1, len(els) + 1))}]},
         "materials": [mat], "orientation": ori}
    with open(path, "w") as f:
        f.write(HDR)
        yaml.safe_dump(d, f, default_flow_style=None, sort_keys=False)
    return d


def _ring(path):
    d = yaml.safe_load(open(path))
    X = np.array(d["nodes"], float)
    C = np.array(d["elements"], int) - 1
    O = np.array(d["orientation"], float)
    return d, X, C, O


def _unit_tangent_and_inward(X, C):
    tv = X[C[:, 1]] - X[C[:, 0]]
    tu = tv / np.linalg.norm(tv, axis=1)[:, None]
    area = 0.5 * np.sum(X[C[:, 0], 0] * X[C[:, 1], 1] - X[C[:, 1], 0] * X[C[:, 0], 1])
    inward = np.sign(area) * np.stack([-tu[:, 1], tu[:, 0], np.zeros(len(tu))], 1)
    return tu, inward


def _scratch_ring(written, path):
    """The written ring's geometry, sections and materials with every frame
    rebuilt in ring convention: e1 = [0,0,1], e2 = unit tangent, e3 = e1 x e2."""
    d, X, C, _ = _ring(written)
    tu, _ = _unit_tangent_and_inward(X, C)
    e1 = np.tile([0.0, 0.0, 1.0], (len(C), 1))
    d["orientation"] = np.hstack([e1, tu, np.cross(e1, tu)]).tolist()
    with open(path, "w") as f:
        f.write("n_model: 1\nrefined: 1\nmsg: shell\n")
        yaml.safe_dump(d, f, default_flow_style=None, sort_keys=False)
    return path


def _segment(tmp_path, kind, ref):
    wd = tmp_path / ("%s_%s" % (kind, ref))
    wd.mkdir()
    seg = str(wd / ("seg_%s.yaml" % kind))
    build_segment(seg, kind)
    r = segment_timo_from_3dyaml(seg, workdir=str(wd), ref=ref)
    rings = {s: str(wd / ("boundary_seg_%s_boundaries_%s.yaml" % (kind, s))) for s in "LR"}
    return seg, r, rings


def test_written_cylinder_rings_reproduce_segment_c6(tmp_path):
    """Gate 1: the written rings give the segment's in-memory C6L / C6R at the
    OML and at center (one test: at center the isotropic wall, B = 0, hides
    the v2.1.1 frames in the 6x6, so the center half alone passes there)."""
    errs = {}
    for ref in ("oml", "center"):
        _, r, rings = _segment(tmp_path, "cyl", ref)
        for side, ry in rings.items():
            Cm = np.asarray(r["C6" + side])
            sc = np.abs(Cm).max()
            Kcli = np.asarray(build_rm_bundle(ry, ref=ref, abd_out=False)["Timo"])
            Kldr = np.asarray(c6(load_ring_ref(ry, ref)))
            twin = _scratch_ring(ry, ry.replace(".yaml", "_scratch.yaml"))
            Ktw = np.asarray(build_rm_bundle(twin, ref=ref, abd_out=False)["Timo"])
            errs[(ref, side)] = (np.abs(Kcli - Cm).max() / sc,
                                 np.abs(Kldr - Cm).max() / sc,
                                 np.abs(Kcli - Ktw).max() / np.abs(Ktw).max())
    for key, (err_cli, err_ldr, err_twin) in errs.items():
        assert err_cli <= 1e-5, (key, errs)
        assert err_ldr <= 1e-10, (key, errs)
        assert err_twin <= 1e-10, (key, errs)


def test_written_cylinder_ring_frames_follow_ring_convention(tmp_path):
    """Gate 2: e1 = x1, e2 = unit tangent a -> b, e3 = e1 x e2 inward."""
    _, _, rings = _segment(tmp_path, "cyl", "oml")
    for side, ry in rings.items():
        _, X, C, O = _ring(ry)
        e1, e2, e3 = O[:, 0:3], O[:, 3:6], O[:, 6:9]
        tu, inward = _unit_tangent_and_inward(X, C)
        assert np.abs(e1 - [0.0, 0.0, 1.0]).max() <= 1e-12, side
        assert np.abs(e2 - tu).max() <= 1e-12, side
        assert np.abs(e3 - np.cross(e1, e2)).max() <= 1e-12, side
        assert np.abs(np.sum(e3 * inward, 1) - 1.0).max() <= 1e-12, side


@pytest.mark.parametrize("ref", ["oml", "center"])
def test_written_tube_ring_mass_is_axisymmetric(tmp_path, ref):
    """Gate 3: mass_matrix_ring of the written isotropic tube ring."""
    _, _, rings = _segment(tmp_path, "cyl", ref)
    for side, ry in rings.items():
        M, _ = mass_matrix_ring(ry, ref=ref)
        M = np.asarray(M)
        I22, I33, I23 = M[4, 4], M[5, 5], -M[4, 5]
        assert abs(I22 - I33) <= 1e-10 * I33, (side, ref, I22, I33)
        assert abs(I23) <= 1e-10 * I33, (side, ref, I23)


@pytest.mark.parametrize("kind", ["ellipse", "cone"])
def test_written_rings_of_other_segments(tmp_path, kind):
    """Gate 4: a [45/-45] ellipse and a tapered tube at the OML."""
    seg, r, rings = _segment(tmp_path, kind, "oml")
    segd = yaml.safe_load(open(seg))
    for side, ry in rings.items():
        Cm = np.asarray(r["C6" + side])
        Kldr = np.asarray(c6(load_ring_ref(ry, "oml")))
        assert np.abs(Kldr - Cm).max() <= 1e-10 * np.abs(Cm).max(), (kind, side)
        _, X, C, O = _ring(ry)
        tu, inward = _unit_tangent_and_inward(X, C)
        assert np.abs(O[:, 3:6] - tu).max() <= 1e-12, (kind, side)   # hoop e2 = tangent
        if kind == "ellipse":
            assert np.abs(O[:, 0:3] - [0.0, 0.0, 1.0]).max() <= 1e-12, side
            assert np.abs(np.sum(O[:, 6:9] * inward, 1) - 1.0).max() <= 1e-12, side
            Kcli = np.asarray(build_rm_bundle(ry, ref="oml", abd_out=False)["Timo"])
            twin = _scratch_ring(ry, ry.replace(".yaml", "_scratch.yaml"))
            Ktw = np.asarray(build_rm_bundle(twin, ref="oml", abd_out=False)["Timo"])
            assert np.abs(Kcli - Ktw).max() <= 1e-10 * np.abs(Ktw).max(), side
        else:
            # tapered wall: the parent quad's frame, permuted into ring axes
            # (e1 axial component = the parent's e1_x, the same on every quad;
            # e3 . inward = the same cosine; the tilt itself out of the plane)
            par = np.array(segd["orientation"], float)
            c = par[0, 0]
            assert 0.97 < c < 0.99 and np.abs(par[:, 0] - c).max() <= 1e-12
            assert np.abs(O[:, 2] - c).max() <= 1e-12, side                     # e1 . x1
            assert np.abs(np.sum(O[:, 6:9] * inward, 1) - c).max() <= 1e-12, side
            assert np.abs(np.cross(O[:, 0:3], O[:, 3:6]) - O[:, 6:9]).max() <= 1e-12
