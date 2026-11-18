"""sc_to_yaml on a SwiftComp BEAM deck with a 3-D SG (nSG 3).

SwiftComp's beam model takes y1 as the beam axis (nodes `id y1 y2 y3`);
OpenSG's 3-D beam SG follows the solid segment route's axes (sg_segment.py,
THE CONTRACT): mesh z = x1, mesh x = x2, mesh y = x3, frame rows in the 2-D
beam SG spelling.  The fixture deck f1c_prism_seg_periodic.sc was written
from f1c_prism_seg_kb.yaml with y1 y2 y3 = mesh z, mesh x, mesh y, so the
converter must give that yaml's nodes back (the fixture is the knowledge-base
prism_seg.yaml with its frame block under the current key `orientation:`,
nothing else changed).  Plate / solid decks and 2-D
beam decks must convert byte-identically to the v2.1.1 converter (the
golden files f1c_*_v211.* were written by it).

# ----------------------------------------------------------------------------
# ALL VARIABLES USED IN THIS MODULE
# ----------------------------------------------------------------------------
#   FX              the fixtures folder
#   BEAM3D, KB      the 3-D beam deck and the mesh-dialect yaml it was written from
#   GLOBAL_ROW      the global frame row in the beam spelling
#   _HEX_CORNERS    hex8 natural corner coordinates in gmsh order
#   det             det J of each hex8 at its 8 corners and centre
# ----------------------------------------------------------------------------
"""
import os
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
import yaml

assert struct.calcsize("P") == 8

FX = Path(__file__).parent / "fixtures"
BEAM3D = FX / "f1c_prism_seg_periodic.sc"
KB = FX / "f1c_prism_seg_kb.yaml"
GLOBAL_ROW = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]

_HEX_CORNERS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                         [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
                        float)


def _hex8_dets(nodes, cells):
    """det J of every hex8 (gmsh order) at its 8 corners and its centre."""
    pts = np.vstack([_HEX_CORNERS, np.zeros((1, 3))])
    out = []
    for c in cells:
        X = nodes[np.asarray(c)]                       # (8, 3)
        for p in pts:
            dN = np.empty((8, 3))
            for a, (xa, ya, za) in enumerate(_HEX_CORNERS):
                f = (1 + p[0] * xa, 1 + p[1] * ya, 1 + p[2] * za)
                dN[a] = [xa * f[1] * f[2], ya * f[0] * f[2],
                         za * f[0] * f[1]]
            out.append(np.linalg.det(X.T @ dN / 8.0))
    return np.array(out)


def _kb():
    """nodes (n, 3), elements 1-based, frame rows of the kb yaml."""
    raw = yaml.safe_load(open(KB))
    nodes = np.array([[float(v) for v in r[0].split()] for r in raw["nodes"]])
    elems = [[int(v) for v in r[0].split()] for r in raw["elements"]]
    return nodes, elems, np.asarray(raw["orientation"], float)


def _header(path):
    """The yaml's top-level keys (header + blocks) and their values."""
    return yaml.safe_load(open(path))


def _copy(src, tmp_path, name=None, text=None):
    dst = tmp_path / (name or src.name)
    if text is None:
        shutil.copy(src, dst)
    else:
        dst.write_text(text)
    return str(dst)


def _with_header(head_lines):
    """The 3-D beam deck with its 4 header records replaced."""
    lines = BEAM3D.read_text().splitlines()
    body = lines[7:]                          # from the size line on
    assert body[1].split()[:2] == ["3", "60"]
    return "\n".join(head_lines + body) + "\n"


# ------------------------------------------------- (1) the 3-D beam deck
@pytest.mark.parametrize("refined", [None, 1], ids=["deck", "stated"])
def test_beam3d_deck_lands_in_the_segment_axes(tmp_path, refined):
    from opensg_solid.io.sc_to_yaml import convert
    sc = _copy(BEAM3D, tmp_path)
    kw = {} if refined is None else {"refined": refined}
    convert(sc, n_model=1, **kw)
    y = _header(sc[:-3] + ".yaml")
    kb_nodes, kb_elems, kb_ori = _kb()

    nodes = np.asarray(y["nodes"], float)
    # the deck prints %.17e: every node comes back to the last bit
    assert nodes.shape == kb_nodes.shape
    assert np.array_equal(nodes, kb_nodes), np.abs(nodes - kb_nodes).max()
    assert [[n + 1 for n in c] for c in y["cells"]] == kb_elems
    ori = np.asarray(y["orientation"], float)
    assert ori.shape == (len(kb_elems), 9)
    assert np.array_equal(ori, kb_ori)
    assert np.array_equal(ori, np.tile(GLOBAL_ROW, (len(kb_elems), 1)))

    assert y["n_model"] == 1
    assert y["refined"] == 1                  # the deck's submodel line: 1
    assert y["msg"] == "solid"
    assert "aperiodic" not in y               # periodic along y1
    assert "omega" not in y

    det = _hex8_dets(nodes, y["cells"])
    assert det.min() > 0.0, det.min()

    # the .msh sidecar carries the same permuted nodes and hex8 (type 5)
    msh = open(sc[:-3] + ".msh").read().split("$Nodes\n")[1]
    first = msh.splitlines()[1].split()
    assert np.allclose([float(v) for v in first[1:]], kb_nodes[0], atol=1e-8)
    assert "\n1 5 2 1 1 " in open(sc[:-3] + ".msh").read()


def test_beam3d_classical_submodel_gives_refined_0(tmp_path):
    from opensg_solid.io.sc_to_yaml import convert
    sc = _copy(BEAM3D, tmp_path, "eb.sc",
               _with_header(["0", "", "0.0 0.0 0.0", "", "1.0 0.0", "",
                             "0 0 0 0"]))
    convert(sc, n_model=1)
    y = _header(sc[:-3] + ".yaml")
    assert y["n_model"] == 1 and y["refined"] == 0
    assert np.array_equal(np.asarray(y["nodes"], float), _kb()[0])


@pytest.mark.parametrize("head, match", [
    (["0", "", "0 0", "", "0 0 0 0"], "BEAM deck header"),       # plate deck
    (["0", "", "0 0 0 0"], "BEAM deck header"),                  # solid deck
    (["2", "0.0 0.0 0.0", "1.0 0.0", "0 0 0 0"], "Vlasov"),
    (["3", "0.0 0.0 0.0", "1.0 0.0", "0 0 0 0"], "trapeze"),
    (["1", "0.0 0.1 0.0", "1.0 0.0", "0 0 0 0"], "initial curvatures"),
    (["1", "0.0 0.0 0.0", "0.8 0.6", "0 0 0 0"], "oblique"),
    (["1", "0.0 0.0 0.0", "1.0 0.0", "0 0 1 0"], "control line"),
    (["1", "0.0 0.0 0.0", "1.0 0.0", "1 0 0 0"], "control line"),
    (["1 !Timoshenko", "0.0 0.0 0.0", "1.0 0.0", "0 0 0 0"],
     "comments are not read"),
], ids=["plate_header", "solid_header", "vlasov", "trapeze", "curved",
        "oblique", "trans_flag", "thermal", "commented"])
def test_beam3d_header_refused_before_any_write(tmp_path, head, match):
    from opensg_solid.io.sc_to_yaml import convert
    sc = _copy(BEAM3D, tmp_path, "bad.sc", _with_header(head))
    with pytest.raises(ValueError, match=match):
        convert(sc, n_model=1, refined=1)
    assert not os.path.exists(sc[:-3] + ".yaml")
    assert not os.path.exists(sc[:-3] + ".msh")


@pytest.mark.parametrize("trailing, note", [
    (None, None),                    # the deck's 0.2 = its y1 period: silent
    ("0.3", "period along y1"),      # a disagreeing value: named as such
], ids=["period", "differs"])
def test_beam3d_trailing_value_is_the_y1_period(tmp_path, capsys, trailing,
                                                note):
    """SwiftComp's trailing value of a 3-D beam deck is the period length
    along y1 (0.2 m here), not a volume: no note when it equals the mesh's
    y1 span, and a note naming the period when it does not."""
    from opensg_solid.io.sc_to_yaml import convert
    text = BEAM3D.read_text()
    if trailing is not None:
        lines = text.rstrip("\n").splitlines()
        assert float(lines[-1]) == pytest.approx(0.2, rel=1e-12)
        text = "\n".join(lines[:-1] + [trailing]) + "\n"
    sc = _copy(BEAM3D, tmp_path, "t.sc", text)
    convert(sc, n_model=1)
    out = capsys.readouterr().out
    assert "measured SG measure" not in out
    if note is None:
        assert "trailing value" not in out
    else:
        assert note in out and "0.3" in out
    assert "omega" not in _header(sc[:-3] + ".yaml")


# --------------------------- (2), (3) other decks: v2.1.1's bytes, unchanged
@pytest.mark.parametrize("stem, n_model, refined", [
    ("f1c_cube_solid", 3, 0),         # 3-D solid deck (tet10)
    ("f1c_cube_plate", 2, 1),         # 3-D plate deck (tet10)
    ("f1c_prism_sec", 1, 1),          # 2-D beam deck
    ("f1c_prism_sec", 1, 0),
])
def test_other_decks_byte_identical_to_v211(tmp_path, stem, n_model,
                                            refined):
    from opensg_solid.io.sc_to_yaml import convert
    tag = "%s_n%d_r%d" % (stem, n_model, refined)
    sc = _copy(FX / (stem + ".sc"), tmp_path, tag + ".sc")
    convert(sc, n_model=n_model, refined=refined)
    for ext in (".yaml", ".msh"):
        got = open(sc[:-3] + ext, "rb").read()
        want = open(FX / (tag + "_v211" + ext), "rb").read()
        assert got == want, ext


def test_2d_beam_deck_default_refined_is_v211s(tmp_path):
    """refined left out: a 2-D beam deck still gets v2.1.1's 0."""
    from opensg_solid.io.sc_to_yaml import convert
    sc = _copy(FX / "f1c_prism_sec.sc", tmp_path, "sec.sc")
    convert(sc, n_model=1)
    for ext in (".yaml", ".msh"):
        assert (open(sc[:-3] + ext, "rb").read()
                == open(FX / ("f1c_prism_sec_n1_r0_v211" + ext), "rb").read())


def test_hex8_solid_deck_yaml_byte_identical_to_v211(tmp_path):
    """A hex8 3-D solid deck: the yaml is v2.1.1's to the byte; the .msh,
    which v2.1.1 refused (no hex8 in its gmsh table), is now written."""
    from opensg_solid.io.sc_to_yaml import convert
    tag = "f1c_prism_seg_solid_n3_r0"
    sc = _copy(FX / "f1c_prism_seg_solid.sc", tmp_path, tag + ".sc")
    convert(sc, n_model=3, refined=0)
    assert (open(sc[:-3] + ".yaml", "rb").read()
            == open(FX / (tag + "_v211.yaml"), "rb").read())
    assert "\n1 5 2 1 1 " in open(sc[:-3] + ".msh").read()
