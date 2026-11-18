"""`opensg sc_to_yaml` (the CLI driver) on a SwiftComp 3-D beam deck.

Proposed with the cli.py change of the f1c review round (cli_refined.patch):
without --refine the driver hands refined=None to convert(), so a 3-D beam
deck takes its submodel line (Timoshenko 1 -> refined: 1) and every other
deck keeps v2.1.1's refined 0 to the byte.  Fixtures: tests/unit/fixtures/
f1c_* (see test_sc_to_yaml_beam3d.py).

# ----------------------------------------------------------------------------
# ALL VARIABLES USED IN THIS MODULE
# ----------------------------------------------------------------------------
#   FX              the fixtures folder
#   BEAM3D          the 3-D beam deck (submodel line 1)
#   rc, out, y      the driver's exit code, its stdout, the emitted yaml
# ----------------------------------------------------------------------------
"""
import shutil
import struct
from pathlib import Path

import pytest
import yaml

assert struct.calcsize("P") == 8

FX = Path(__file__).parent / "fixtures"
BEAM3D = FX / "f1c_prism_seg_periodic.sc"


def _run(argv):
    from opensg.cli import sc_to_yaml
    return sc_to_yaml([str(a) for a in argv])


def test_cli_beam3d_deck_takes_the_submodel_line(tmp_path, capsys):
    sc = tmp_path / "beam.sc"
    shutil.copy(BEAM3D, sc)
    rc = _run([sc, "--n_model", "1"])
    out = capsys.readouterr().out
    assert rc == 0, out
    y = yaml.safe_load(open(tmp_path / "beam.yaml"))
    assert y["n_model"] == 1 and y["refined"] == 1, out
    assert "as stated" not in out                 # the user stated nothing
    assert "aperiodic" not in y


def test_cli_beam3d_classical_deck_gives_refined_0(tmp_path):
    lines = BEAM3D.read_text().splitlines()
    sc = tmp_path / "eb.sc"
    sc.write_text("\n".join(["0", "", "0.0 0.0 0.0", "", "1.0 0.0", "",
                             "0 0 0 0"] + lines[7:]) + "\n")
    assert _run([sc, "--n_model", "1"]) == 0
    assert yaml.safe_load(open(tmp_path / "eb.yaml"))["refined"] == 0


@pytest.mark.parametrize("stem, n_model, flags, golden", [
    ("f1c_prism_sec", 1, [], "f1c_prism_sec_n1_r0_v211"),       # 2-D beam
    ("f1c_cube_solid", 3, [], "f1c_cube_solid_n3_r0_v211"),     # 3-D solid
    ("f1c_cube_plate", 2, ["--refine", "1"], "f1c_cube_plate_n2_r1_v211"),
])
def test_cli_other_decks_byte_identical_to_v211(tmp_path, stem, n_model,
                                                flags, golden):
    sc = tmp_path / "d.sc"
    shutil.copy(FX / (stem + ".sc"), sc)
    assert _run([sc, "--n_model", n_model] + flags) == 0
    for ext in (".yaml", ".msh"):
        assert ((tmp_path / ("d" + ext)).read_bytes()
                == (FX / (golden + ext)).read_bytes()), ext
