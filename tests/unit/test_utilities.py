"""sg_utilities against saved numbers of the old code (golden 089b805, made by work/D/gate_old.py).

DATA:  tests/unit/data/utilities: small SG yamls (three msg: solid spellings), utilities_ref.dat
prism: tests/dehom/beam_prism_quad4_r0, the yaml of the opensg run with every step (homo, dehom, nonlinear)
"""
import os
import struct

import numpy as np
import pytest
import yaml
import jax

assert struct.calcsize("P") == 8
jax.config.update("jax_enable_x64", True)

from opensg import sg_utilities as U              # noqa: E402
from opensg import sg_main as M                    # noqa: E402
from conftest import read_dat                    # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "data", "utilities")
Z = read_dat(os.path.join(DATA, "utilities_ref.dat"))


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    return float(np.max(np.abs(a - b))) / max(float(np.max(np.abs(b))), 1e-300)


@pytest.mark.parametrize("key", ["beam_thermal", "plate1d", "plate_thermal",
                                 "prism", "s2_3d", "ud_cte", "cube_bilayer"])
def test_read_sg_and_materials(key):
    sg = U.read_sg(os.path.join(DATA, key + ".yaml"))
    assert sg["msg"] == "solid"
    assert np.array_equal(sg["nodes"], Z[key + "__nodes"])
    assert np.array_equal(sg["mat_id"], Z[key + "__mat_id"])
    assert np.array_equal([len(c) for c in sg["cells"]], Z[key + "__cells_len"])
    assert np.array_equal(np.concatenate(sg["cells"]), Z[key + "__cells_flat"])
    if key + "__orientation" in Z:
        assert np.array_equal(sg["orientation"], Z[key + "__orientation"])
    else:
        assert sg["orientation"] is None
    er = (None if sg["orientation"] is None
          else U.elem_rotation_from_yaml(sg["orientation"]))
    assert rel(U.build_material_C(sg), Z[key + "__C_m"]) <= 1e-14
    assert rel(U.build_material_C(sg, angles=Z[key + "__ang"]),
               Z[key + "__C_m_ang"]) <= 1e-14
    assert rel(U.build_material_C(sg, material_param=Z[key + "__mp"],
                                  angles=Z[key + "__ang"]),
               Z[key + "__C_m_mp"]) <= 1e-14
    Ca, _ = U.get_heterogeneous_C_matrix(sg, elem_rotation=er)
    assert rel(Ca, Z[key + "__C_asm"]) <= 1e-14
    cte = U.get_heterogeneous_cte(sg, elem_rotation=er)
    if key + "__cte" in Z:
        assert rel(cte, Z[key + "__cte"]) <= 1e-14
    else:
        assert cte is None


def test_periodic_beam_points():
    sg = U.read_sg(os.path.join(DATA, "prism.yaml"))
    assert np.array_equal(U.periodic_beam_points(sg), Z["prism__pts"])


def test_layup_sg():
    """layup_sg is the builder behind the plate_1d spelling: one 5-node element per ply, end nodes first, x3 from
    the reference plane."""
    with open(os.path.join(DATA, "plate1d.yaml")) as f:
        raw = yaml.safe_load(f)
    layup = [(s["material"], s["thickness"], s["angle"]) for s in raw["sections"]]
    ref = raw["sg"]["reference_fraction"]
    lam = U.layup_sg(layup, raw["materials"], ref)
    sg = U.read_sg(os.path.join(DATA, "plate1d.yaml"))
    assert np.array_equal(lam["nodes"], sg["nodes"]) and lam["cells"] == sg["cells"]
    assert np.array_equal(lam["mat_id"], sg["mat_id"])
    for k in sg["materials"]:
        assert np.array_equal(lam["materials"][k]["C"], sg["materials"][k]["C"])
    faces = np.concatenate([[0.0], np.cumsum([p[1] for p in layup])]) - ref * sum(p[1] for p in layup)
    assert np.allclose(lam["nodes"][::U.LAYUP_ELEMENT_ORDER, 0], faces, rtol=0, atol=1e-15)
    assert lam["cells"][1] == [4, 8, 5, 6, 7] and len(lam["cells"]) == len(layup)


def test_rotations_and_constants():
    Cp = Z["shell_Cp"]
    assert rel(U.rotate_C(Cp, -37.0), Z["shell_rot37"]) <= 1e-14
    assert rel(U.rotate_C_with_matrix(Cp, Z["shell_Q"].T.ravel()),
               Z["shell_vr"]) <= 1e-14
    ec, S = U.elastic_constants(Cp)
    assert rel(S, Z["shell_S"]) <= 1e-14
    assert rel([ec[k] for k in ("E1", "E2", "E3", "G12", "G13", "G23", "nu12",
                                "nu13", "nu23")], Z["shell_ec"]) <= 1e-14


def test_no_scale_key(tmp_path):
    """The key "scale" is gone: a yaml that still gives it reads the same, the key is in neither the header nor the
    SG dict."""
    p = tmp_path / "s2_3d.yaml"
    p.write_text("scale: 2.0\n" + open(os.path.join(DATA, "s2_3d.yaml")).read())
    sg = U.read_sg(str(p))
    assert "scale" not in sg and "scale" not in sg["header"]
    assert np.array_equal(sg["nodes"], Z["s2_3d__nodes"])


def _out_law(path, H):
    """The H x H stiffness rows of a .out file."""
    lines = open(path).read().splitlines()
    i = next(k for k, ln in enumerate(lines) if "Stiffness Matrix" in ln) + 2
    return np.array([[float(v) for v in ln.split()] for ln in lines[i:i + H]])


@pytest.mark.parametrize("key", ["plate_thermal", "s2_3d"])
def test_opensg_command(tmp_path, capsys, key):
    """opensg <case.yaml>: <base>.out holds the law of msg_homo (8 significant digits of the .K layout), <base>.ech
    the periodicity, exit code 0. opensg --profile prints the femx timing line and the function table."""
    from opensg.sg_homo import msg_homo
    p = tmp_path / (key + ".yaml")
    p.write_text(open(os.path.join(DATA, key + ".yaml")).read())
    assert M.main([str(p)]) == 0
    law = np.asarray(msg_homo(str(p))["const_law"])
    assert rel(_out_law(str(tmp_path / (key + ".out")), law.shape[0]), law) < 1e-7
    assert open(str(tmp_path / (key + ".ech"))).readline().startswith(" OpenSG echo file: " + key)
    assert M.main(["--profile", str(p)]) == 0
    out = capsys.readouterr().out
    assert 'Call to "msg_homo" JIT took' in out and "Peak host memory" in out and "sg_homo.py" in out
    assert M.main([]) == 2


def test_run_all_steps(tmp_path, capsys):
    """sg_main.run on the dehom test prism with a nonlinear block added: msg_homo, msg_dehom and msg_nonlinear run,
    the .out holds the law and the SwiftComp mass block, <base>_dehom.txt the fields of msg_dehom, <base>_nonlinear.txt
    the tangent law of msg_nonlinear, bit for bit."""
    from opensg.sg_dehom import msg_dehom
    src = os.path.join(os.path.dirname(os.path.dirname(__file__)), "dehom", "beam_prism_quad4_r0",
                       "beam_prism_quad4_r0.yaml")
    p = tmp_path / "prism.yaml"
    p.write_text(open(src).read() + "nonlinear:\n  strain: [1.0e-3, 0.0, 2.0e-2, 0.0]\n  steps: 2\n")
    out = M.run(str(p))
    out["dehom"] = M.run(str(p), mode="D")["dehom"]
    assert out["nonlinear"]["converged"] and len(out["dehom"]) == 1
    law = np.asarray(out["homo"]["const_law"])
    assert rel(_out_law(str(tmp_path / "prism.out"), 4), law) < 1e-7
    assert " Effective Mass Matrix =" in (tmp_path / "prism.out").read_text()
    ref = msg_dehom(str(p), homo=out["homo"])[0]
    rows = np.array([[float(v) for v in ln.split()] for ln in open(str(tmp_path / "prism_dehom.txt"))
                     if ln.strip() and not ln.startswith("#") and not ln.split()[0].isalpha()])
    assert np.array_equal(rows[:, 11:], ref["stress"]) and np.array_equal(rows[:, 5:11], ref["strain"])
    lines = open(str(tmp_path / "prism_nonlinear.txt")).read().splitlines()
    i = lines.index("# tangent law C_T")
    C_T = np.array([[float(x) for x in ln.split()] for ln in lines[i + 1:i + 5]])
    assert np.array_equal(C_T, out["nonlinear"]["C_T"])
    screen = capsys.readouterr().out
    assert "OpenSG: multiscale modeling code" in screen and " Homogenization computed" in screen and " Dehomogenization computed" in screen
    assert " Nonlinear analysis computed" in screen and screen.rstrip().splitlines()[-1].startswith(" Time taken:")
    assert screen.count(" Output:") == 2 and M.main([str(p), "D"]) == 0
    assert "stored in" not in screen and "saved in" not in screen


def test_profile():
    """profile: the result of f, first and steady times, peak host memory."""
    import jax.numpy as jnp
    out, s = U.profile(jnp.sum, jnp.arange(10.0), n_calls=2)
    assert float(out) == 45.0
    assert s["min"] <= s["mean"] <= s["max"] and s["first"] > 0.0 and s["peak_host"] > 0


SPELLINGS = {
    "rows": "nodes:\n- [0.0, 0.0, 0.0]\n- [1.0, 0.0, 0.0]\n- [1.0, 1.0, 0.0]\n- [0.0, 1.0, 0.0]\n- [0.5, 0.5, -1.5e-1]\n",
    "wrapped": "nodes:\n  - [0.0, 0.0,\n    0.0]\n  - [1.0, 0.0, 0.0]\n  - [1.0, 1.0,\n     0.0]\n  - [0.0, 1.0, 0.0]\n"
               "  - [0.5, 0.5, -1.5e-1]\n",
    "words": "nodes:\n- 0.0 0.0 0.0\n- 1.0, 0.0, 0.0\n- 1.0 1.0 0.0\n- 0.0 1.0 0.0\n- 0.5 0.5 -1.5e-1\n",
    "flow": "nodes: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, -1.5e-1]]\n",
}
MIXED = ("elements:\n- [1, 2, 5]\n- [2, 3,\n   5]\n- [3, 4, 5, 1]\nmat_id: [1,\n  1, 1]\n"
         "orientation:\n- [1, 0, 0, 0, 1, 0, 0, 0, 1]\n- [1, 0, 0, 0, 1, 0, 0, 0, 1]\n- [1, 0, 0,\n  0, 1, 0, 0, 0, 1]\n"
         "materials:\n  1: {type: 0, E: 1.0e9, nu: 0.3}\n")


@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
def test_read_sg_numpy_route(tmp_path, spelling):
    """The mesh blocks read in one numpy step each give the same SG dict, bit for bit, as the yaml parser route
    (forced by a comment line in every block): rows, rows wrapped over lines, rows as words, one flow list."""
    text = "n_model: 3\nmsg: solid\n" + SPELLINGS[spelling] + MIXED
    fast, slow = tmp_path / "fast.yaml", tmp_path / "slow.yaml"
    fast.write_text(text)
    slow.write_text(text.replace(":\n", ":\n# yaml route\n").replace("mat_id: [1,", "mat_id: [1,  # yaml route\n"))
    raw = U._load_sg_yaml(str(fast))
    assert all(isinstance(raw[k], U._MeshRows) for k in ("elements", "mat_id", "orientation"))
    assert isinstance(raw["nodes"], U._MeshRows) == (spelling != "flow")
    assert not any(isinstance(v, U._MeshRows) for v in U._load_sg_yaml(str(slow)).values())
    a, b = U.read_sg(str(fast)), U.read_sg(str(slow))
    assert a["cells"] == b["cells"] == [[0, 1, 4], [1, 2, 4], [2, 3, 4, 0]]
    for k in ("nodes", "mat_id", "orientation"):
        assert a[k].dtype == b[k].dtype and a[k].tobytes() == b[k].tobytes()
    assert a["nodes"][4, 2] == -0.15 and a["mat_id"].dtype == np.int64


LABELS = {
    "lines": "    labels:\n    - 2\n    - 3\n",
    "deeper": "    labels:\n      - 2\n      - +3\n",
    "flow": "    labels: [2,\n      3]\n",
    "floats": "    labels: [2.0, 3]\n",
}


@pytest.mark.parametrize("spelling", sorted(LABELS))
def test_read_sg_set_labels(tmp_path, monkeypatch, spelling):
    """The `labels:` lists of the element sets read in one numpy step give the same SG dict, bit for bit, as the yaml
    parser route (forced by a comment line): `- n` lines, deeper `- n` lines, one flow list wrapped over lines, and
    a list with a float, which stays on the yaml route. The placeholder word in a comment sends the block to yaml."""
    sets = ("sets:\n  element:\n  - name: a\n    labels: [1]\n  - name: b\n" + LABELS[spelling]
            + "  - name: c\n    labels: []\n")
    solid = ("n_model: 3\nmsg: solid\nnodes:\n- [0, 0, 0]\n- [1, 0, 0]\n- [1, 1, 0]\n- [0, 1, 0]\n"
             "elements:\n- [1, 2, 3]\n- [1, 3, 4]\n- [2, 3, 4]\nmaterials:\n"
             "- {name: a, E: 1.0, G: 0.4, nu: 0.25}\n- {name: b, E: 2.0, G: 0.8, nu: 0.25}\n"
             "- {name: c, E: 3.0, G: 1.2, nu: 0.25}\n" + sets)
    shell = ("n_model: 3\nmsg: shell\nnodes:\n- [0, 0, 0]\n- [1, 0, 0]\n- [1, 1, 0]\n- [0, 1, 0]\n"
             "elements:\n- [1, 2, 3]\n- [1, 3, 4]\n- [2, 3, 4]\norientation:\n" + "- [1, 0, 0, 0, 1, 0, 0, 0, 1]\n" * 3
             + "sections:\n- {elementSet: a, layup: [[m, 0.1, 0.0]]}\n- {elementSet: b, layup: [[m, 0.2, 0.0]]}\n"
             "materials:\n- {name: m, E: 1.0, G: 0.4, nu: 0.25}\n" + sets)
    monkeypatch.setattr(U, "_LABELS_MIN_BYTES", 0)              # these blocks are small
    for text, key in ((solid, "mat_id"), (shell, "sets")):
        fast, slow = tmp_path / "fast.yaml", tmp_path / "slow.yaml"
        fast.write_text(text)
        slow.write_text(text.replace("sets:\n", "sets:  # _opensg_labels_ yaml route\n"))
        lab = U._load_sg_yaml(str(fast))["sets"]["element"][1]["labels"]
        assert isinstance(lab, np.ndarray) == (spelling != "floats")
        assert not isinstance(U._load_sg_yaml(str(slow))["sets"]["element"][1]["labels"], np.ndarray)
        a, b = U.read_sg(str(fast)), U.read_sg(str(slow))
        assert repr(a[key]) == repr(b[key])
        if key == "mat_id":
            assert a[key].dtype == np.int64 and a[key].tolist() == [1, 2, 2]
        else:
            assert U.element_sections(a).tolist() == U.element_sections(b).tolist() == [0, 1, 1]
