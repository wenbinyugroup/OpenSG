"""test_npz.py -- the saved homogenization: run(yaml) writes <base>.npz (and <base>_layups.npz for msg: shell),
msg_dehom and msg_nonlinear read it instead of solving while the SG part of the yaml is unchanged.

case:   one folder of tests/dehom, copied to tmp_path with its load file
"""
import os
import shutil
import struct

import numpy as np
import pytest
import jax

assert struct.calcsize("P") == 8
jax.config.update("jax_enable_x64", True)

from opensg import sg_dehom, sg_main as M, sg_nonlinear      # noqa: E402
from opensg.sg_dehom import msg_dehom                       # noqa: E402
from opensg.sg_homo import msg_homo                         # noqa: E402

DEHOM = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dehom")
CASES = ["beam_isorect_quad9_r1", "plate_layup_line5_r1", "solid_cube_bilayer_tet10", "thermal_two_phase_quad4",
         "thermal_cond_two_layer_line2", "shell_tube_line3_r1"]


def _copy(tmp_path, case):
    """In: tmp_path, case.  Out: path of the copied yaml (the folder copied with its load file)."""
    shutil.copytree(os.path.join(DEHOM, case), str(tmp_path / case))
    return str(tmp_path / case / (case + ".yaml"))


def _same(a, b):
    """In: two results.  Out: True when they hold the same keys, types and bit-identical arrays."""
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if a is None or isinstance(a, (bool, int, float, str)) and not isinstance(a, np.generic):
        return type(a) is type(b) and (a == b or a != a and b != b)
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _forbid(monkeypatch):
    """Out: None, msg_homo and homo_solid raise when sg_dehom or sg_nonlinear call them."""
    def no(*a, **k):
        raise AssertionError("the saved homogenization was not used")
    for mod, f in ((sg_dehom, "msg_homo"), (sg_dehom, "homo_solid"), (sg_nonlinear, "homo_solid")):
        monkeypatch.setattr(mod, f, no)


def _edit(path, old, new):
    """In: path, old, new.  Out: None, the one occurrence of old in the file replaced by new."""
    s = open(path).read()
    assert s.count(old) == 1, old
    open(path, "w").write(s.replace(old, new))


@pytest.mark.parametrize("case", CASES)
def test_second_run_reads_npz(tmp_path, monkeypatch, case):
    """In: tmp_path, monkeypatch, case.  Out: None, <base>.npz holds the msg_homo result bit for bit, and msg_dehom
    without homo reads it (msg_homo and the layup solves are not called) and gives bit-identical fields."""
    path = _copy(tmp_path, case)
    if case.startswith("thermal_cond"):         # sg_write.write_dehom has no table for a conduction-only SG yet
        r = msg_homo(path)
        M.save_homo(path, r)
        out = dict(homo=r, dehom=msg_dehom(path, homo=r))
    else:
        out = dict(homo=M.run(path)["homo"], dehom=M.run(path, mode="D")["dehom"])
    base = os.path.splitext(path)[0]
    assert os.path.exists(base + ".npz") and os.path.exists(base + "_layups.npz") == case.startswith("shell")
    assert _same(M.load_homo(path), out["homo"])
    _forbid(monkeypatch)
    assert _same(msg_dehom(path), out["dehom"])


@pytest.mark.parametrize("case", ["beam_isorect_quad9_r1", "shell_tube_line3_r1"])
def test_loads_edit_keeps_npz(tmp_path, monkeypatch, case):
    """In: tmp_path, monkeypatch, case.  Out: None, new loads (yaml dehom block or load file) and a new comment line
    keep the npz valid, the fields equal a dehomogenization from the msg_homo result in memory."""
    path = _copy(tmp_path, case)
    out = dict(homo=M.run(path)["homo"], dehom=M.run(path, mode="D")["dehom"])
    if case.startswith("shell"):
        _edit(path[:-5] + "_loads.txt", "10000     0     0     0     0     0", "20000 0 300 0 0 7")
    else:
        _edit(path, "values: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]", "values: [-3.0, 2.5, 3.0, 40.0, 5.0, 0.6]")
    _edit(path, "n_model: 1\n", "# a comment line\nn_model: 1\n\n")
    assert M.load_homo(path) is not None
    with monkeypatch.context() as mp:
        _forbid(mp)
        again = msg_dehom(path)
    assert _same(again, msg_dehom(path, homo=out["homo"]))
    assert not _same(again, out["dehom"])


@pytest.mark.parametrize("case, old, new, layups_solved", [
    ("beam_isorect_quad9_r1", "- [-0.5, -1.0, 0.0]", "- [-0.5000001, -1.0, 0.0]", None),
    ("shell_tube_line3_r1", "- [1.0, 0.0, 0.0]", "- [1.0, 0.0, 1.0e-12]", 0),
    ("shell_tube_line3_r1", "- [stiff, 0.025, 0.0]", "- [stiff, 0.025, 30.0]", 1)])
def test_sg_edit_recomputes(tmp_path, monkeypatch, case, old, new, layups_solved):
    """In: tmp_path, monkeypatch, case, old, new (an edit of a node or a ply angle), layups_solved (layups the shell
    dehomogenization solves again).  Out: None, the edit makes <base>.npz stale: msg_dehom runs msg_homo once and
    equals a dehomogenization from a new msg_homo, a layup whose 1-D SG is unchanged is read from <base>_layups.npz."""
    path = _copy(tmp_path, case)
    M.run(path)
    _edit(path, old, new)
    assert M.load_homo(path) is None
    calls, solved = [], []
    homo, records = sg_dehom.msg_homo, sg_dehom.layup_records
    monkeypatch.setattr(sg_dehom, "msg_homo", lambda p: calls.append(p) or homo(p))
    monkeypatch.setattr(sg_dehom, "layup_records", lambda lams: solved.append(len(lams)) or records(lams))
    again = msg_dehom(path)
    assert len(calls) == 1
    if layups_solved is not None:
        assert solved == [layups_solved]
    monkeypatch.setattr(sg_dehom, "msg_homo", homo)
    assert _same(again, msg_dehom(path, homo=msg_homo(path)))


def test_nonlinear_reads_npz(tmp_path, monkeypatch):
    """In: tmp_path, monkeypatch.  Out: None, msg_nonlinear without homo reads <base>.npz (homo_solid is not called)
    and gives the run(yaml) result bit for bit."""
    path = _copy(tmp_path, "beam_prism_quad4_r0")
    with open(path, "a") as f:
        f.write("nonlinear:\n  strain: [1.0e-3, 0.0, 2.0e-2, 0.0]\n  steps: 2\n")
    out = M.run(path)
    _forbid(monkeypatch)
    assert _same(sg_nonlinear.msg_nonlinear(path), out["nonlinear"])


def test_vtu_and_header(tmp_path):
    """In: tmp_path.  Out: None, vtu: true in the dehom block writes one .vtu pair per load case, the .out carries
    the date and the solver under the banner."""
    path = _copy(tmp_path, "shell_tube_line3_r1")
    _edit(path, "dehom:\n", "dehom:\n  vtu: true\n")
    M.run(path)
    M.run(path, mode="D")
    base = os.path.splitext(path)[0]
    for c in ("1", "2", "3", "4", "5", "6"):
        assert os.path.exists("%s_%s.vtu" % (base, c)) and os.path.exists("%s_%s_gauss.vtu" % (base, c))
    head = open(base + ".out").read().splitlines()[1:3]
    assert head[0].startswith(" Date:") and head[1] == " Solver: direct"
