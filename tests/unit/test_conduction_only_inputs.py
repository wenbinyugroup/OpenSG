"""The inputs of the conduction-only run that the review of 1b8a3a7 found refused badly, each with its message.

Every case runs the `opensg` command (opensg.cli.main, in-process, in tmp_path) on a yaml written here: a 2-D SG of
4 x 4 quads on the unit square, the middle 2 x 2 block material 1 and the rest material 2, n_model 3. A refusal is
a SystemExit whose code is one line (the command then exits 1), never a traceback.

- E2b-1: in the mesh spelling (`elements`, a material list or materials by id), a material that gives neither
  elastic constants nor conductivity is refused with the line of the `mat_id` spelling: next to conductivity-only
  materials "material 2 gives no conductivity while another material does", with no material giving either
  "there is nothing to compute", and next to materials with elastic constants "material 2 gives no elastic
  constants while material 1 does".
- E2b-2: `opensg yaml_to_sc` on a conductivity-only yaml says that no material gives elastic constants and that the
  deck writer writes elastic decks only, returns 1 and writes no deck, in every spelling.
- E2b-3: `opensg <yaml> D` on a conductivity-only yaml is refused before any solve and before any file is written.
- E2b-4: the command header of a conductivity-only run gives the conduction unknowns (one per node) and "conduction
  only".
- E2a-2: an elastic key written as a yaml null (`E: null`, `E: ~`, `E:`, `engineering: null`, `elastic: {E: null}`)
  is refused with one line naming the material and the key, on the conductivity-only and the elastic path, in every
  spelling."""
import os
import shutil
import struct
import subprocess
import sys

import pytest

assert struct.calcsize("P") == 8

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

ENG = "[1.4e11, 1.0e10, 1.0e10, 7.0e9, 7.0e9, 3.36e9, 0.3, 0.3, 0.49]"
FLAT = {"E": "[1.4e11, 1.0e10, 1.0e10]", "G": "[7.0e9, 7.0e9, 3.36e9]", "nu": "[0.3, 0.3, 0.49]"}
NOT_A_VALUE = "leave the key out for a conductivity-only run, or give a value"


def write_sg(folder, name, materials, spelling="canonical"):
    """The SG yaml, materials in block style: {id: [(key, yaml text), ...]}.  spelling: canonical (cells, materials
    by id), mesh_dict (elements, materials by id), mesh_list (elements, a material list).  A yaml text of None
    writes the key with no value (`E:`)."""
    n = 4
    nodes = [[i / n, j / n, 0.0] for j in range(n + 1) for i in range(n + 1)]
    cells, mat = [], []
    for j in range(n):
        for i in range(n):
            k = j * (n + 1) + i
            cells.append([k, k + 1, k + n + 2, k + n + 1])
            mat.append(1 if (1 <= i <= 2 and 1 <= j <= 2) else 2)
    lines = ["msg: solid", "n_model: 3", "refined: 0", "nodes:"]
    lines += ["- [%r, %r, %r]" % tuple(nd) for nd in nodes]
    if spelling == "canonical":
        lines += ["cells:"] + ["- [%d, %d, %d, %d]" % tuple(c) for c in cells]
    else:
        lines += ["elements:"] + ["- [%d, %d, %d, %d]" % tuple(v + 1 for v in c) for c in cells]
    lines.append("mat_id: [%s]" % ", ".join(str(m) for m in mat))
    lines.append("materials:")
    for mid in sorted(materials):
        kv = materials[mid]
        if spelling == "mesh_list":
            pre = ["- "] + ["  "] * (len(kv) - 1)
        else:
            lines.append("  %d:" % mid)
            pre = ["    "] * len(kv)
        for p, (key, text) in zip(pre, kv):
            lines.append("%s%s:%s" % (p, key, "" if text is None else " " + text))
    path = os.path.join(str(folder), name + ".yaml")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


def opensg(args, folder):
    """The `opensg` command in-process in folder.  Out: (exit code, the refusal line or '')."""
    from opensg.cli import main
    here = os.getcwd()
    os.chdir(str(folder))
    try:
        rc = main(list(args))
    except SystemExit as e:
        if isinstance(e.code, str):
            return 1, e.code
        return int(e.code or 0), ""
    finally:
        os.chdir(here)
    return int(rc or 0), ""


def k_only(k, spelling, name):
    return ([("name", name)] if spelling == "mesh_list" else []) + [("conductivity", k)]


def elastic(k, spelling, name):
    if spelling == "mesh_list":
        kv = [("name", name)] + [(key, v) for key, v in FLAT.items()]
    else:
        kv = [("type", "1"), ("engineering", ENG)]
    return kv + ([("conductivity", k)] if k is not None else [])


def nothing(spelling, name):
    return ([("name", name)] if spelling == "mesh_list" else []) + [("density", "1.0")]


SPELLINGS = ["canonical", "mesh_dict", "mesh_list"]


def label(spelling, mid, name):
    return name if spelling == "mesh_list" else str(mid)


# ---------------------------------------------------------------- E2b-1, a material with neither key
@pytest.mark.parametrize("spelling", SPELLINGS)
def test_a_material_with_neither_key_next_to_conductivity_only_materials(tmp_path, spelling):
    p = write_sg(tmp_path, "kmiss", {1: k_only("2.0", spelling, "a"), 2: nothing(spelling, "b")}, spelling)
    rc, msg = opensg([os.path.basename(p)], tmp_path)
    assert rc == 1 and "\n" not in msg, msg
    assert msg == ("refused: kmiss.yaml: material %s gives no conductivity while another material does: give"
                   " conductivity for every material (a missing conductivity has no safe default)"
                   % label(spelling, 2, "b")), msg


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_no_material_gives_either_key(tmp_path, spelling):
    p = write_sg(tmp_path, "nothing", {1: nothing(spelling, "a"), 2: nothing(spelling, "b")}, spelling)
    rc, msg = opensg([os.path.basename(p)], tmp_path)
    assert rc == 1 and msg == ("refused: nothing.yaml: no material gives elastic constants or conductivity: there"
                               " is nothing to compute"), msg


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_a_material_without_elastic_constants_next_to_elastic_ones(tmp_path, spelling):
    p = write_sg(tmp_path, "bare", {1: elastic(None, spelling, "a"), 2: nothing(spelling, "b")}, spelling)
    rc, msg = opensg([os.path.basename(p)], tmp_path)
    assert rc == 1 and msg == ("refused: bare.yaml: material %s gives no elastic constants while material %s does:"
                               " give elastic constants for every material, or for none (the conduction-only run)"
                               % (label(spelling, 2, "b"), label(spelling, 1, "a"))), msg


# ---------------------------------------------------------------- E2b-2, yaml_to_sc
@pytest.mark.parametrize("spelling,typ", [("canonical", None), ("mesh_dict", None), ("mesh_list", None),
                                          ("canonical", "0"), ("canonical", "2")])
def test_yaml_to_sc_refuses_a_conductivity_only_yaml(tmp_path, capsys, spelling, typ):
    mats = {1: k_only("2.0", spelling, "a"), 2: k_only("0.5", spelling, "b")}
    if typ is not None:
        mats = {m: [("type", typ)] + kv for m, kv in mats.items()}
    p = write_sg(tmp_path, "konly", mats, spelling)
    rc, msg = opensg(["yaml_to_sc", os.path.basename(p)], tmp_path)
    out = capsys.readouterr().out
    assert rc == 1 and msg == "", (rc, msg)
    assert ("yaml_to_sc: konly.yaml FAILED: no material gives elastic constants: the SwiftComp deck writer writes"
            " elastic decks only") in out.splitlines(), out
    assert not (tmp_path / "konly.sc").exists()


def test_yaml_to_sc_names_the_material_without_elastic_constants(tmp_path, capsys):
    p = write_sg(tmp_path, "mixed", {1: elastic("2.0", "mesh_list", "a"), 2: k_only("0.5", "mesh_list", "b")},
                 "mesh_list")
    rc, _ = opensg(["yaml_to_sc", os.path.basename(p)], tmp_path)
    out = capsys.readouterr().out
    assert rc == 1 and ("yaml_to_sc: mixed.yaml FAILED: material b gives no elastic constants: the SwiftComp deck"
                        " writer writes elastic decks only") in out.splitlines(), out
    assert not (tmp_path / "mixed.sc").exists()


# ---------------------------------------------------------------- E2b-3 and E2b-4, the command
@pytest.mark.parametrize("flags", [[], ["--mesh"]])
def test_dehomogenization_is_refused_before_any_solve_and_any_file(tmp_path, capsys, flags):
    p = write_sg(tmp_path, "k", {1: k_only("2.0", "canonical", "a"), 2: k_only("0.5", "canonical", "b")})
    before = sorted(os.listdir(str(tmp_path)))
    rc, msg = opensg([os.path.basename(p), "D"] + flags, tmp_path)
    out = capsys.readouterr().out
    assert rc == 1 and msg == ("refused: k.yaml gives no elastic constants, and dehomogenization needs the elastic"
                               " law"), msg
    assert "effective conductivity in" not in out and "Effective thermal conductivity" not in out, out
    assert sorted(os.listdir(str(tmp_path))) == before            # no .out, no _mesh.png, no .msh


def test_the_header_of_a_conductivity_only_run(tmp_path, capsys):
    p = write_sg(tmp_path, "k", {1: k_only("2.0", "canonical", "a"), 2: k_only("0.5", "canonical", "b")})
    rc, msg = opensg([os.path.basename(p)], tmp_path)
    out = capsys.readouterr().out.splitlines()
    assert rc == 0, msg
    assert " dofs      : 25 (conduction: one per node)" in out, out
    assert " macro     : 3-D solid, conduction only" in out, out
    e = write_sg(tmp_path, "e", {1: elastic("2.0", "canonical", "a"), 2: elastic("0.5", "canonical", "b")})
    rc, msg = opensg([os.path.basename(e)], tmp_path)
    out = capsys.readouterr().out.splitlines()
    assert rc == 0, msg
    assert " dofs      : 75" in out and " macro     : 3-D solid, classical" in out, out


# ---------------------------------------------------------------- E2a-2, an elastic key written as null
NULLS = [
    # (spelling, material 1 as written, material 2, the material and the key the line names)
    # the conductivity-only path: material 2 gives conductivity only
    ("canonical", [("E", "null"), ("nu", "null"), ("conductivity", "1.0")], k_only, "1", "E"),
    ("canonical", [("E", "~"), ("conductivity", "1.0")], k_only, "1", "E"),
    ("canonical", [("E", None), ("conductivity", "1.0")], k_only, "1", "E"),
    ("canonical", [("type", "1"), ("engineering", "null"), ("conductivity", "1.0")], k_only, "1", "engineering"),
    ("mesh_dict", [("E", "null"), ("conductivity", "1.0")], k_only, "1", "E"),
    ("mesh_list", [("name", "a"), ("E", "~"), ("conductivity", "1.0")], k_only, "a", "E"),
    ("mesh_list", [("name", "a"), ("elastic", "{E: null, G: 1.0, nu: 0.3}"), ("conductivity", "1.0")], k_only,
     "a", "elastic.E"),
    # the elastic path: material 2 gives elastic constants
    ("canonical", [("type", "0"), ("E", "null"), ("nu", "0.3"), ("conductivity", "1.0")], elastic, "1", "E"),
    ("mesh_dict", [("type", "1"), ("engineering", None), ("conductivity", "1.0")], elastic, "1", "engineering"),
    ("mesh_list", [("name", "a"), ("E", "null"), ("G", "[7.0e9, 7.0e9, 3.36e9]"), ("nu", "[0.3, 0.3, 0.49]"),
                   ("conductivity", "1.0")], elastic, "a", "E"),
]


@pytest.mark.parametrize("spelling,m1,second,who,key", NULLS)
def test_an_elastic_key_written_as_null(tmp_path, spelling, m1, second, who, key):
    m2 = second("3.0", spelling, "b")
    p = write_sg(tmp_path, "n", {1: m1, 2: m2}, spelling)
    rc, msg = opensg([os.path.basename(p)], tmp_path)
    assert rc == 1 and msg == "refused: n.yaml: material %s: %s is null: %s" % (who, key, NOT_A_VALUE), msg


def test_a_null_elastic_key_through_the_installed_command(tmp_path):
    """The real process: exit 1, the one line on stderr, no traceback."""
    p = write_sg(tmp_path, "n", {1: [("E", "null"), ("conductivity", "1.0")], 2: k_only("3.0", "mesh_dict", "b")},
                 "mesh_dict")
    exe = shutil.which("opensg")
    pre = [exe] if exe else [sys.executable, "-c", "import sys; from opensg.cli import main; sys.exit(main())"]
    out = subprocess.run(pre + [os.path.basename(p)], cwd=str(tmp_path), capture_output=True, text=True,
                         timeout=600)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "Traceback" not in out.stderr, out.stderr
    assert out.stderr.strip().splitlines()[-1] == "refused: n.yaml: material 1: E is null: %s" % NOT_A_VALUE, \
        out.stderr
