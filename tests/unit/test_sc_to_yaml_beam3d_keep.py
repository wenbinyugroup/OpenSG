"""The up-to-date sidecar rule of sc_to_yaml on a SwiftComp 3-D beam deck.

convert() (and `opensg sc_to_yaml`) keep an existing <base>.yaml that is
newer than the .sc (hand edits win).  OpenSG 2.1.1 wrote a 3-D beam deck's
yaml in the deck's own axes (y1 y2 y3 as mesh x y z, no orientation block)
and then failed on the .msh, leaving both files newer than the deck; kept,
that yaml ran periodic along mesh z = y3 with exit 0 (EA 1.4e9 N against
SwiftComp's 2.8e8 N, mass 54.0 against 10.8 kg/m).  A 3-D beam yaml is now
kept only when it is the deck's mesh on the 3-D beam SG axes; every other
deck keeps the rule as it was.

Fixtures: f1c_prism_seg_periodic.sc (a 3-D beam deck, submodel 1, a hex8
bar of section 0.1 x 0.04 m in y2 x y3, period 0.2 m along y1),
b1_stale_v211.yaml/.msh (what OpenSG 2.1.1's `opensg sc_to_yaml <deck>.sc --n_model 1` left: the
yaml, and the .msh cut off at "8 nodes unsupported for 3D"),
f1c_cube_plate.sc, f1c_cube_solid.sc, f1c_prism_sec.sc (other decks).

# ----------------------------------------------------------------------------
# ALL VARIABLES USED IN THIS MODULE
# ----------------------------------------------------------------------------
#   FX              the fixtures folder
#   BEAM3D          the 3-D beam deck
#   STALE_YAML, STALE_MSH   the OpenSG 2.1.1 sidecars of BEAM3D
#   SWIFTCOMP_EA, SWIFTCOMP_M   SwiftComp 2.1's EA (N) and mass per length
#                   (kg/m) of BEAM3D (its .sc.k)
#   T0              the deck's mtime; the sidecars are given T0 + 100 s
#   sc, yml, msh    the deck and its sidecars in tmp_path
#   before          the sidecars' bytes and mtimes before the call
#   rc, out         the driver's exit code and stdout
#   text, hand      the emitted yaml and its hand-edited copy
#   r, K, M         plate_homo_2d's result, its 6x6 and its mass matrix
# ----------------------------------------------------------------------------
"""
import os
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

assert struct.calcsize("P") == 8

FX = Path(__file__).parent / "fixtures"
BEAM3D = FX / "f1c_prism_seg_periodic.sc"
STALE_YAML = FX / "b1_stale_v211.yaml"
STALE_MSH = FX / "b1_stale_v211.msh"
SWIFTCOMP_EA = 2.8000000e08
SWIFTCOMP_M = 10.8
T0 = 1.7e9


def _cli(argv):
    from opensg.cli import sc_to_yaml
    return sc_to_yaml([str(a) for a in argv])


def _deck(tmp_path, src=BEAM3D, name="deck"):
    sc = tmp_path / (name + ".sc")
    shutil.copy(src, sc)
    os.utime(sc, (T0, T0))
    return sc, tmp_path / (name + ".yaml"), tmp_path / (name + ".msh")


def _newer(*paths):
    for p in paths:
        os.utime(p, (T0 + 100.0, T0 + 100.0))


def _state(*paths):
    return [(p.read_bytes(), os.path.getmtime(p)) for p in paths]


# ------------------------------------- (1) the 2.1.1 sidecars are refused
def test_stale_v211_yaml_refused_by_the_cli(tmp_path, capsys):
    sc, yml, msh = _deck(tmp_path)
    shutil.copy(STALE_YAML, yml)
    shutil.copy(STALE_MSH, msh)
    _newer(yml, msh)
    before = _state(yml, msh)
    rc = _cli([sc, "--n_model", "1"])
    out = capsys.readouterr().out
    assert rc != 0, out
    assert "FAILED" in out and "kept the existing" not in out, out
    assert "is not this deck's 3-D beam SG" in out, out
    assert "OpenSG 2.1.1's axes" in out, out
    assert "Delete %s and %s, then convert again" % (yml, msh) in out, out
    assert _state(yml, msh) == before                # both untouched
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "deck.msh", "deck.sc", "deck.yaml"]


@pytest.mark.parametrize("n_model", [1, None])
def test_stale_v211_yaml_refused_by_the_api(tmp_path, n_model):
    # n_model None = load_sg_input(<deck>.sc): the kept yaml says n_model 1
    from opensg_solid.io.sc_to_yaml import convert
    sc, yml, msh = _deck(tmp_path)
    shutil.copy(STALE_YAML, yml)
    shutil.copy(STALE_MSH, msh)
    _newer(yml, msh)
    before = _state(yml, msh)
    with pytest.raises(ValueError, match="OpenSG 2.1.1's axes"):
        convert(str(sc), n_model=n_model)
    assert _state(yml, msh) == before


def test_beam3d_yaml_without_frames_refused(tmp_path):
    # the contract nodes but the orientation block deleted by hand
    from opensg_solid.io.sc_to_yaml import convert
    sc, yml, msh = _deck(tmp_path)
    convert(str(sc), n_model=1)
    text = yml.read_text()
    head, rest = text.split("orientation:\n", 1)
    yml.write_text(head + rest[rest.index("materials:"):])
    _newer(yml, msh)
    with pytest.raises(ValueError, match="no orientation block"):
        convert(str(sc), n_model=1)


# ------------- (2) a contract yaml with hand-edited header keys stays kept
def test_contract_yaml_with_hand_edits_kept_and_right(tmp_path, capsys):
    from opensg_solid.sg_homo import plate_homo_2d
    sc, yml, msh = _deck(tmp_path)
    assert _cli([sc, "--n_model", "1"]) == 0
    text = yml.read_text()
    assert "orientation:" in text
    hand = text.replace("msg: solid", "# hand edit: the y1 period stated\n"
                        "omega: 0.2      # by hand\nmsg: solid", 1)
    yml.write_text(hand)
    _newer(yml, msh)
    capsys.readouterr()
    rc = _cli([sc, "--n_model", "1"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "kept the existing" in out, out
    assert yml.read_text() == hand                   # hand edits win
    work = tmp_path / "run"
    work.mkdir()
    r = plate_homo_2d(str(yml), plot=False, workdir=str(work))
    K = np.asarray(r["C_eff"])
    M = np.asarray(r["Mass"])
    assert abs(K[0, 0] / SWIFTCOMP_EA - 1.0) < 1e-4, K[0, 0]
    assert abs(M[0, 0] / SWIFTCOMP_M - 1.0) < 1e-7, M[0, 0]


# ------------------------- (3) every other deck: the keep rule unchanged
@pytest.mark.parametrize("stem, n_model", [
    ("f1c_cube_plate", 2),          # plate deck (3-D SG)
    ("f1c_prism_sec", 1),           # 2-D beam deck
    ("f1c_cube_solid", 3),          # solid deck
])
def test_other_decks_keep_a_hand_edited_yaml(tmp_path, capsys, stem,
                                             n_model):
    sc, yml, msh = _deck(tmp_path, FX / (stem + ".sc"))
    assert _cli([sc, "--n_model", n_model]) == 0
    hand = "# hand edit\n" + yml.read_text()
    yml.write_text(hand)
    _newer(yml, msh)
    capsys.readouterr()
    rc = _cli([sc, "--n_model", n_model])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "kept the existing" in out, out
    assert yml.read_text() == hand


# ---- (4) n_model 1 asked over a plate or solid deck's yaml: left alone
@pytest.mark.parametrize("stem, n_model", [
    ("f1c_cube_plate", 2),          # plate deck (3-D SG)
    ("f1c_cube_solid", 3),          # solid deck
])
def test_n_model_1_over_a_plate_or_solid_yaml(tmp_path, capsys, stem,
                                              n_model):
    sc, yml, msh = _deck(tmp_path, FX / (stem + ".sc"))
    assert _cli([sc, "--n_model", n_model]) == 0
    hand = "# hand edit\n" + yml.read_text()
    yml.write_text(hand)
    _newer(yml, msh)
    before = _state(yml, msh)
    capsys.readouterr()
    rc = _cli([sc, "--n_model", 1])
    out = capsys.readouterr().out
    assert rc != 0, out
    assert "not a SwiftComp beam deck" in out, out
    assert "convert without n_model 1" in out, out
    assert "Delete" not in out, out                  # hand edits are not lost
    assert _state(yml, msh) == before
