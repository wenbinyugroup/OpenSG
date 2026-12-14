"""Tests of the beam law of a 3-D shell surface segment on the aperiodic route (the two end cross-sections solved
first as periodic strips, their V0 and V1 imposed as Dirichlet values on the segment end nodes).

Checks: a prismatic segment gives the same Timoshenko 6x6 on the periodic route and on the aperiodic route forced
with aperiodic: 1 (isotropic tube of 9-node elements, +-45 laminate tube of 4-node elements), and both equal the end
cross-section law. The tapered BAR-URC segment 12 gives every diagonal term between those of its two end
cross-sections. The aperiodic route runs from the command line when detect_periodicity finds the x1 pair aperiodic.
"""
import struct
assert struct.calcsize("P") == 8

import os                                         # noqa: E402
import shutil                                     # noqa: E402
import subprocess                                 # noqa: E402
import sys                                        # noqa: E402
from dataclasses import replace                   # noqa: E402

import numpy as np                                # noqa: E402

import jax                                        # noqa: E402

from opensg import sg_homo as H                   # noqa: E402
from opensg.sg_utilities import read_sg           # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from test_segment_beam import segment, sg_dict, tube   # noqa: E402

jax.config.update("jax_enable_x64", True)

HERE = os.path.dirname(os.path.abspath(__file__))
SHELL_YAML = os.path.join(HERE, "..", "shell", "yaml", "get_beam_props_from_shell")
PM45 = os.path.join(SHELL_YAML, "surface_tube_pm45_aperiodic", "f4_seg_tube_pm45.yaml")
BAR12 = os.path.join(SHELL_YAML, "surface_bar_urc_segment12_aperiodic", "BAR_URC_numEl_52_segment_12.yaml")
GATE = 1e-4


def rel(A, B):
    """Largest relative difference over the terms of B above max|B|/1000."""
    k = np.abs(B) > np.abs(B).max() / 1000
    return float((np.abs(A - B)[k] / np.abs(B)[k]).max())


def two_routes(sg, monkeypatch):
    """6x6 of the periodic route, of the forced aperiodic route and of its two end cross-sections."""
    ends, orig = [], H.homo_shell

    def wrap(sg_in, *args):
        r = orig(sg_in, *args)
        ends.append(np.array(r["const_law"]))
        return r
    periodic = orig(replace(sg, header=dict(sg.header, aperiodic=0)), 1, 1, "direct")["const_law"]
    monkeypatch.setattr(H, "homo_shell", wrap)
    forced = np.array(H.homo_shell(replace(sg, header=dict(sg.header, aperiodic=1)), 1, 1, "direct")["const_law"])
    assert forced is not None and len(ends) == 3        # two end strips, then the segment
    return np.asarray(periodic), forced, ends[0], ends[1]


def test_prismatic_iso_tube_periodic_equals_boundary_route(monkeypatch):
    periodic, forced, lo, hi = two_routes(segment(16, n_ax=2), monkeypatch)
    assert rel(forced, periodic) < GATE
    assert rel(lo, periodic) < GATE and rel(hi, periodic) < GATE
    line = H.homo_shell(sg_dict(*tube(16)), 1, 1, "direct")["const_law"]    # the end cross-section as line elements
    assert rel(forced, line) < GATE


def test_prismatic_pm45_tube_periodic_equals_boundary_route(monkeypatch):
    periodic, forced, lo, hi = two_routes(read_sg(PM45), monkeypatch)
    assert abs(periodic[0, 3]) > 1e-3 * periodic[0, 0]       # extension-twist coupling of the +-45 wall
    assert rel(forced, periodic) < GATE
    assert rel(lo, periodic) < GATE and rel(hi, periodic) < GATE


def test_tapered_bar_urc_segment_between_its_ends(monkeypatch):
    ends, orig = [], H.homo_shell

    def wrap(sg_in, *args):
        r = orig(sg_in, *args)
        ends.append(np.diag(r["const_law"]).copy())
        return r
    monkeypatch.setattr(H, "homo_shell", wrap)
    res = H.msg_homo(BAR12)
    assert res["periodicity"][2]["decision"] == "aperiodic"
    seg, lo, hi = np.diag(res["const_law"]), ends[0], ends[1]
    assert np.all(seg >= np.minimum(lo, hi)) and np.all(seg <= np.maximum(lo, hi))


def test_cli_runs_the_aperiodic_route(tmp_path):
    case = tmp_path / "f4_seg_tube_pm45.yaml"
    shutil.copy(PM45, case)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(HERE, "..", "..", "src"),
                                                      os.environ.get("PYTHONPATH", "")]))
    run = subprocess.run([sys.executable, "-c", "import sys; from opensg.sg_main import main; main(sys.argv[1:])",
                          str(case)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
    out = (tmp_path / "f4_seg_tube_pm45.out").read_text()
    assert "Timoshenko" in out
