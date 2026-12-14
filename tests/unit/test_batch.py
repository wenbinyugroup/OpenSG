"""sg_utilities.msg_batch: a folder of SG yamls in one call, a failing station isolated, the law of every station
bit for bit the law of msg_homo on the same yaml, one process and a pool of processes alike.

DATA:  tests/unit/data/utilities: small SG yamls (cube_bilayer solid, plate_thermal plate, prism beam)
"""
import os
import shutil
import struct

import numpy as np
import pytest
import jax

assert struct.calcsize("P") == 8
jax.config.update("jax_enable_x64", True)

from opensg import sg_utilities as U              # noqa: E402
from opensg.sg_homo import msg_homo                # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "data", "utilities")
STATIONS = ["cube_bilayer", "plate_thermal", "prism"]


def _folder(tmp_path):
    """In: tmp_path. Out: str, a folder with the STATIONS yamls and zz_broken.yaml (no mesh, must fail)."""
    for s in STATIONS:
        shutil.copy(os.path.join(DATA, s + ".yaml"), tmp_path / (s + ".yaml"))
    (tmp_path / "zz_broken.yaml").write_text("msg: solid\nn_model: 1\nrefined: 0\n")
    return str(tmp_path)


def _check(rows, folder):
    """In: rows of msg_batch on _folder, folder. Out: None, asserts on order, status, laws and the summary file."""
    assert [r["station"] for r in rows] == STATIONS + ["zz_broken"]
    assert [r["status"] for r in rows] == ["ok"] * len(STATIONS) + ["failed"]
    assert rows[-1]["error"] and rows[-1]["result"] is None
    for r in rows[:-1]:
        law_ref = np.asarray(msg_homo(os.path.join(folder, r["station"] + ".yaml"))["const_law"])
        law = np.asarray(r["result"]["homo"]["const_law"])
        assert np.array_equal(law, law_ref), r["station"]
        assert np.array_equal(r["diag"], np.diag(law_ref))
        assert os.path.exists(os.path.join(folder, r["station"] + ".out"))
    with open(os.path.join(folder, "batch_summary.txt")) as f:
        lines = f.read().splitlines()
    body = [ln for ln in lines if not ln.startswith("#")]
    assert body[0].split()[:2] == ["station", "status"]
    assert [ln.split()[:2] for ln in body[1:]] == [[s, "ok"] for s in STATIONS] + [["zz_broken", "failed"]]
    assert any(ln.startswith("# failed zz_broken:") for ln in lines)


def test_batch_one_process(tmp_path):
    folder = _folder(tmp_path)
    _check(U.msg_batch(folder), folder)


@pytest.mark.slow
def test_batch_pool(tmp_path):
    folder = _folder(tmp_path)
    _check(U.msg_batch(folder, workers=2), folder)


def test_batch_one_yaml_and_bad_input(tmp_path):
    folder = _folder(tmp_path)
    rows = U.msg_batch(os.path.join(folder, "plate_thermal.yaml"))
    assert len(rows) == 1 and rows[0]["status"] == "ok"
    assert not os.path.exists(os.path.join(folder, "batch_summary.txt"))
    with pytest.raises(ValueError):
        U.msg_batch(folder, pattern="*.none")
    with pytest.raises(ValueError):
        U.msg_batch(folder, workers=0)
