"""Gate: OpenSG's effective thermal conductivity against SwiftComp 2.1, entry by entry.

Each folder of SwiftComp_conduction/ is one case and one test (16 cases). It holds `<case>.yaml` (the OpenSG input:
the mesh, `conductivity` and `density` per material, no elastic constants, so the solid model solves the conduction
problem alone), `<case>.sc` (the SwiftComp conduction deck of the same SG, analysis 2) and, once SwiftComp has run
the deck with `SwiftComp <case>.sc 3D H`, `<case>.sc.k`. The fixtures are described in SwiftComp_conduction/README.md.

The test runs `opensg <case>.yaml` in tmp_path (opensg.cli.main, the route users run) and reads OpenSG's 3x3 "The
Effective Thermal Conductivity" with opensg_solid.io.k_file.read_k_blocks. From the `.sc.k` it reads SwiftComp's
3x3 under "The Effective Stiffness Matrix" (the conductivity) and under "The Effective Compliance Matrix" (the
resistivity), swiftcomp_k_parse.conduction_k, whose docstring cites the SwiftComp source of that layout.

Compared: every entry of OpenSG's conductivity K with SwiftComp's, and every entry of inv(K) with SwiftComp's
resistivity, each on sqrt(|Kii Kjj|) of OpenSG's matrix (of inv(K) for the resistivity) against 1e-6, the metric of
the benchmark's sets 1 and 3. Both programs print 8 significant digits, so equal results differ by about 1e-7.
Not compared: nothing else. SwiftComp prints no engineering constants for a conduction run, and OpenSG's
conduction-only `.out` holds the conductivity block alone.

A folder whose `<case>.sc.k` is missing is skipped ("no SwiftComp result yet"). A `.sc.k` of 0 bytes fails with one
line ("<case>.sc.k is empty: SwiftComp failed on this deck, see <case>.sc.ech"): a failed SwiftComp run leaves exactly
such a file (decks B and C of SwiftComp_examples/tet10_gate). A `.sc.k` with bytes that holds no conduction 3x3 (blank
lines, a 6x6 of an elastic run, an error message) fails with one line.

test_deck_and_yaml_are_the_same_sg reads each deck back and compares it with its yaml: the node coordinates, the
element connectivity (tri6 and tet10 records mapped to the yaml's node order), the conductivity tensor of every
element in its material axes, the layer angle of every element whose yaml material gives `angle`, and omega against
the bounding box of the nodes. The element frames (and S5's layer angle, which its yaml carries in the frames) are
not compared here.

test_the_gate_reports_each_change builds a `.sc.k` text in SwiftComp's layout from an OpenSG run in tmp_path, reads
it back, changes one entry at a time by 1e-5 of its scale, and asserts that the comparison reports each change. When
a fixture `.sc.k` exists it also changes a copy of the first one.
"""
import os
import re
import struct
from pathlib import Path

import numpy as np
import pytest

assert struct.calcsize("P") == 8

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import swiftcomp_k_parse as K  # noqa: E402

DATA = Path(__file__).resolve().parent / "SwiftComp_conduction"
CASES = sorted(p.name for p in DATA.iterdir() if p.is_dir() and (p / (p.name + ".yaml")).is_file())
GATE_CASE = "A1_anisotropic_one_material_3d"     # one anisotropic material: all nine entries nonzero
_RUNS = {}


# ---------------------------------------------------------------- running OpenSG
def opensg_conductivity(case, root):
    """In: a case, a folder for runs.  Out: OpenSG's 3x3 effective conductivity of the fixture yaml, run once per
    pytest session in root/case with opensg.cli.main and read with read_k_blocks."""
    if case not in _RUNS:
        from opensg.cli import main
        from opensg_solid.io.k_file import read_k_blocks
        folder = root / case
        folder.mkdir(parents=True, exist_ok=True)
        (folder / (case + ".yaml")).write_bytes((DATA / case / (case + ".yaml")).read_bytes())
        here = os.getcwd()
        try:
            os.chdir(folder)
            rc = main([case + ".yaml"])
        finally:
            os.chdir(here)
        out = folder / (case + ".out")
        assert not rc, "opensg %s.yaml exited %s" % (case, rc)
        assert out.is_file(), "opensg wrote no %s.out" % case
        blocks = read_k_blocks(str(out))
        assert "conductivity" in blocks, "%s.out has no conductivity block: %s" % (case, blocks["titles"])
        _RUNS[case] = np.asarray(blocks["conductivity"], float)
    return _RUNS[case]


@pytest.fixture(scope="module")
def run_root(tmp_path_factory):
    return tmp_path_factory.mktemp("swiftcomp_conduction")


# ---------------------------------------------------------------- the gate, one test per case
def sck_state(sck):
    """In: the path of a case's `<case>.sc.k`.  Out: ("skip", line) when the file is missing (SwiftComp has not run
    the deck yet), ("fail", line) when it has 0 bytes (a failed SwiftComp run leaves exactly such a file), and
    ("read", "") when it holds bytes."""
    case = sck.name[:-len(".sc.k")]
    if not sck.is_file():
        return "skip", "no SwiftComp result yet: run SwiftComp %s.sc 3D H" % case
    if sck.stat().st_size == 0:
        return "fail", "%s.sc.k is empty: SwiftComp failed on this deck, see %s.sc.ech" % (case, case)
    return "read", ""


@pytest.mark.parametrize("case", CASES)
def test_opensg_matches_swiftcomp(case, run_root):
    sck = DATA / case / (case + ".sc.k")
    state, line = sck_state(sck)
    if state == "skip":
        pytest.skip(line)
    if state == "fail":
        pytest.fail(line, pytrace=False)
    try:
        k_sc, r_sc = K.conduction_k(sck.read_text(errors="replace"))
    except ValueError as e:
        pytest.fail("%s.sc.k: %s" % (case, e), pytrace=False)
    k_osg = opensg_conductivity(case, run_root)
    results = K.compare_conduction(k_osg, k_sc, r_sc)
    for name, v, worst in results:
        print("%-32s %-18s %.1e %s" % (case, name, worst, v))
    bad = [(n, v, w) for n, v, w in results if v != K.AGREE]
    assert not bad, "%s: differs from SwiftComp: %s" % (case, bad)


# ---------------------------------------------------------------- the deck and the yaml are one SG
def read_deck(path):
    """In: a SwiftComp conduction deck.  Out: dict: nsg, X (nodes, nsg columns), records [(prop, slots)], layers
    {layer: (material, angle)}, mats {id: 3x3 in the material axes}, omega."""
    recs = [t for t in (s.split("#")[0].split() for s in path.read_bytes().decode().splitlines()) if t]
    ctrl = [int(v) for v in recs[0]]
    nsg, nnode, nelem, nmate, nslave, nlayer = (int(v) for v in recs[1])
    i = 2
    X = np.array([[float(v) for v in r[1:1 + nsg]] for r in recs[i:i + nnode]])
    i += nnode
    E = [(int(r[1]), [int(v) for v in r[2:]]) for r in recs[i:i + nelem]]
    i += nelem + (nelem if ctrl[2] == 1 else 0) + nslave
    layers = {int(r[0]): (int(r[1]), float(r[2])) for r in recs[i:i + nlayer]}
    flat = [v for r in recs[i + nlayer:] for v in r]
    mats, j = {}, 0
    for _ in range(nmate):
        mid, iso = int(flat[j]), int(flat[j + 1])
        n = {0: 1, 1: 3, 2: 6}[iso]
        k = [float(v) for v in flat[j + 5:j + 5 + n]]
        j += 5 + n
        mats[mid] = (np.eye(3) * k[0] if iso == 0 else np.diag(k) if iso == 1 else      # iso 2: k11 k12 k13 k22 k23 k33
                     np.array([[k[0], k[1], k[2]], [k[1], k[3], k[4]], [k[2], k[4], k[5]]]))
    return {"nsg": nsg, "X": X, "records": E, "layers": layers, "mats": mats, "omega": float(flat[j])}


def yaml_order(slots, nsg):
    """In: one deck record's node slots (1-based, zeros kept).  Out: its 0-based nodes in the yaml's (gmsh) order:
    tri6 slot 4 empty, tet10 slot 5 empty and its last two midside nodes swapped (manual Figures 9 and 10)."""
    nz = [v for v in slots if v]
    if nsg == 2 and len(nz) == 6 and slots[3] == 0:
        return [v - 1 for v in slots[0:3] + slots[4:7]]
    if nsg == 3 and len(nz) == 10 and slots[4] == 0:
        m = slots[5:11]
        return [v - 1 for v in slots[0:4] + m[0:4] + [m[5], m[4]]]
    return [v - 1 for v in nz]


def read_yaml(path):
    """In: a fixture yaml (the dict spelling with cells and mat_id, or the list spelling with elements and sets).
    Out: nodes (n, 3), cells (0-based), per element (3x3 conductivity in the material axes, angle)."""
    import yaml
    Y = yaml.safe_load(path.read_text())

    def row(r, typ):                     # a row is a list, or one string of numbers separated by spaces
        return [typ(v) for v in (r[0].split() if len(r) == 1 and isinstance(r[0], str) else r)]

    def tensor(m):
        k = np.atleast_1d(np.array(m["conductivity"], float))
        return (np.eye(3) * k[0] if len(k) == 1 else np.diag(k) if len(k) == 3 else
                np.array([[k[0], k[5], k[4]], [k[5], k[1], k[3]], [k[4], k[3], k[2]]]))
    X = np.array([row(r, float) for r in Y["nodes"]])
    if "cells" in Y:
        cells = [row(c, int) for c in Y["cells"]]
        mats = [Y["materials"][m] for m in Y["mat_id"]]
    else:
        cells = [[v - 1 for v in row(c, int)] for c in Y["elements"]]
        by_name = {m["name"]: m for m in Y["materials"]}
        owner = {}
        for s in Y["sets"]["element"]:
            for lab in s["labels"]:
                owner[int(lab)] = by_name[s["name"]]
        mats = [owner[e + 1] for e in range(len(cells))]
    return X, cells, [(tensor(m), float(m["angle"]) if "angle" in m else None) for m in mats]


@pytest.mark.parametrize("case", CASES)
def test_deck_and_yaml_are_the_same_sg(case):
    d = read_deck(DATA / case / (case + ".sc"))
    X, cells, per_elem = read_yaml(DATA / case / (case + ".yaml"))
    nsg = d["nsg"]
    assert X.shape[0] == d["X"].shape[0], "node count"
    assert np.abs(d["X"] - X[:, :nsg]).max() <= 1e-13 * np.abs(X).max(), "node coordinates"
    assert np.abs(X[:, nsg:]).max(initial=0.0) == 0.0, "a yaml coordinate the deck does not carry"
    assert [yaml_order(s, nsg) for _, s in d["records"]] == cells, "connectivity"
    scale = max(np.abs(k).max() for k, _ in per_elem)
    for e, ((prop, _), (k, angle)) in enumerate(zip(d["records"], per_elem)):
        mid, deck_angle = d["layers"][prop] if d["layers"] else (prop, 0.0)
        assert np.abs(d["mats"][mid] - k).max() <= 1e-13 * scale, "element %d: conductivity" % (e + 1)
        if angle is not None:           # a yaml `angle` against the deck's layer table (S5's live in its frames)
            assert deck_angle == angle, "element %d: layer angle %g against %g" % (e + 1, deck_angle, angle)
    box = float(np.prod(np.ptp(X[:, :nsg], axis=0)))
    assert abs(d["omega"] / box - 1.0) <= 1e-13, "omega %.16g against the bounding box %.16g" % (d["omega"], box)


# ---------------------------------------------------------------- the gate can fail
def _change(text, title, i, j, delta):
    """In: a .sc.k text, a block title, a 0-based row and column, an amount.  Out: the text with that entry + delta,
    written in the entry's own width."""
    lines = text.split("\n")
    k0 = next(k for k, s in enumerate(lines) if s.strip() == title)
    k = [k for k in range(k0 + 2, len(lines)) if lines[k].strip()][i]
    t = list(re.finditer(K.NUM, lines[k]))[j]
    lines[k] = lines[k][:t.start()] + K.es20_7e3(K.fnum(t.group()) + delta).strip().rjust(len(t.group())) \
        + lines[k][t.end():]
    return "\n".join(lines)


def _assert_each_change_reported(k_osg, text, label):
    k_sc, r_sc = K.conduction_k(text)
    base = {n: v for n, v, _ in K.compare_conduction(k_osg, k_sc, r_sc)}
    assert set(base.values()) == {K.AGREE}, "%s: %s" % (label, base)
    for title, name, M in ((K.COND_K, "conductivity 3x3", k_sc), (K.COND_R, "resistivity 3x3", r_sc)):
        sc = K.scale_of(k_osg if name.startswith("conductivity") else np.linalg.inv(k_osg))
        for i in range(3):
            for j in range(3):
                changed = _change(text, title, i, j, 1e-5 * sc[i, j])
                assert changed != text
                got = {n: v for n, v, _ in K.compare_conduction(k_osg, *K.conduction_k(changed))}
                assert got[name].startswith("DIFFER"), "%s: %s (%d, %d) + 1e-5 not reported" % (label, name, i, j)
                assert {n: v for n, v in got.items() if n != name} == \
                    {n: v for n, v in base.items() if n != name}, "%s: the other block moved" % label


def test_the_gate_reports_each_change(run_root, tmp_path):
    k_osg = opensg_conductivity(GATE_CASE, run_root)
    assert np.all(np.abs(k_osg) > 0.1), "the gate case needs nine nonzero entries"
    path = tmp_path / (GATE_CASE + ".sc.k")
    path.write_bytes(K.conduction_k_text(k_osg, np.linalg.inv(k_osg)).encode())
    text = path.read_text()
    k_sc, r_sc = K.conduction_k(text)
    assert np.abs(k_sc - k_osg).max() <= 1e-7 * np.abs(k_osg).max()      # the parser reads what was written
    _assert_each_change_reported(k_osg, text, "written from OpenSG's run")

    # what fails with one line instead of a skip
    sixbysix = (Path(__file__).resolve().parent / "SwiftComp_thermal" / "S1_two_phase_2d" / "S1_two_phase_2d.sc.k")
    bad = {"blank": "\r\n\r\n", "error": " ***Error: the license is not valid\r\n"}
    if sixbysix.is_file():
        bad["6x6"] = sixbysix.read_text()
    for what, t in bad.items():
        with pytest.raises(ValueError) as e:
            K.conduction_k(t)
        assert "\n" not in str(e.value), what

    # a missing .sc.k skips, a .sc.k of 0 bytes (what a failed SwiftComp run leaves) fails with one line
    empty = tmp_path / "X1_case.sc.k"
    assert sck_state(empty)[0] == "skip"
    empty.write_bytes(b"")
    assert sck_state(empty) == ("fail", "X1_case.sc.k is empty: SwiftComp failed on this deck, see X1_case.sc.ech")
    assert sck_state(path) == ("read", "")

    real = [c for c in CASES if (DATA / c / (c + ".sc.k")).is_file() and (DATA / c / (c + ".sc.k")).stat().st_size]
    if real:                                    # a copy of the first real SwiftComp result, changed entry by entry
        c = real[0]
        copy = tmp_path / ("copy_" + c + ".sc.k")
        copy.write_bytes((DATA / c / (c + ".sc.k")).read_bytes())
        _assert_each_change_reported(opensg_conductivity(c, run_root), copy.read_text(), "the copy of %s.sc.k" % c)
