"""test_yaml_check.py -- the yaml check of read_sg against the key table YAML_KEYS, and the input reference it generates.

ROOT:     the rebuild tree
SHIPPED:  every SG yaml of tests/ (the shipped inputs)
BASE:     a small 3-D solid SG yaml (s2_3d), the base of the bad inputs
BAD:      (old text, new text, words the message must hold), one bad value per check
"""
import glob
import os
import runpy
import struct
import warnings

import pytest
import jax

assert struct.calcsize("P") == 8
jax.config.update("jax_enable_x64", True)

from opensg import sg_main as M  # noqa: E402
from opensg import sg_utilities as U  # noqa: E402
from opensg.sg_errors import InputError  # noqa: E402
from opensg.sg_failure import CRITERIA  # noqa: E402
from opensg.sg_solvers import SOLVERS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHIPPED = sorted(p for p in glob.glob(os.path.join(ROOT, "tests", "**", "*.yaml"), recursive=True))
BASE = os.path.join(ROOT, "tests", "unit", "data", "utilities", "s2_3d.yaml")
MAT1 = "1: {type: 0, E: 7.300000000000000e+10,"
BAD = [
    ("n_model: 3", "n_model: 4", ["n_model", "4", "1|2|3"]),
    ("n_model: 3", "n_model: three", ["n_model", "three", "an integer"]),
    ("refined: 0", "refined: 2", ["refined", "2", "0|1"]),
    ("msg: solid", "msg: plate", ["msg", "plate", "solid|shell"]),
    ("refined: 0", "refined: 0\nsolver: lu", ["solver", "lu", "superlu"]),
    ("refined: 0", "refined: 0\naperiodic: 3", ["aperiodic", "3", "0|1"]),
    ("refined: 0", "refined: 0\nomega: -1.0", ["omega", "-1.0", "> 0"]),
    ("refined: 0", "refined: 0\nreference: 1.5", ["reference", "1.5", "0..1"]),
    ("refined: 0", "refined: 0\ndim: 4", ["dim", "4", "1|2|3"]),
    (MAT1, "1: {type: 3, E: 7.3e10,", ["materials[1].type", "3", "0|1|2"]),
    (MAT1, "1: {type: 0, E: -7.3e10,", ["materials[1].E", "-73000000000.0", "1|3 values > 0"]),
    (MAT1, "1: {type: 0, E: abc,", ["materials[1].E", "abc", "finite numbers"]),
    (MAT1, "1: {type: 0, rho: -1, E: 7.3e10,", ["materials[1].rho", "-1", ">= 0"]),
    ("cte: 5.000000000000000e-06}", "cte: [1e-6, 2e-6]}", ["materials[1].cte", "1|3|6 values"]),
    ("cte: 5.000000000000000e-06}", "cte: 5e-6, strength: {Xt: 0}}", ["materials[1].strength.Xt", "> 0"]),
    ("cte: 5.000000000000000e-06}", "cte: 5e-6, criterion: puck}", ["materials[1].criterion", "puck", "tsai_wu"]),
    ("refined: 0", "refined: 0\nsets: {element: [{name: a, labels: [x]}]}", ["sets.element[1].labels", "all"]),
    ("refined: 0", "refined: 0\ndehom:\n  vtu: maybe", ["dehom.vtu", "maybe", "true|false"]),
    ("refined: 0", "refined: 0\ndehom:\n  cases:\n  - {case: 1, kind: stress, values: [1, 0, 0, 0, 0, 0]}",
     ["dehom.cases[1].kind", "stress", "strain|force"]),
    ("refined: 0", "refined: 0\ndehom:\n  cases:\n  - {kind: strain, values: [1, 0, 0, 0, 0, 0]}",
     ["dehom.cases[1].case", "missing"]),
    ("refined: 0", "refined: 0\ndehom:\n  cases:\n  - {case: 1, kind: strain, grad: [0, 1]}",
     ["dehom.cases[1].grad", "3 values"]),
    ("refined: 0", "refined: 0\nfailure:\n  criterion: puck", ["failure.criterion", "puck"]),
    ("refined: 0", "refined: 0\nfailure:\n  criterion: tsai_wu\n  envelope: {directions: [0, 2]}",
     ["failure.envelope.directions", "2 values >= 1"]),
    ("refined: 0", "refined: 0\nnonlinear:\n  strain: [1e-3, 0, 0, 0]\n  steps: 0", ["nonlinear.steps", "0", ">= 1"]),
    ("refined: 0", "refined: 0\nnonlinear:\n  steps: 2", ["nonlinear.strain", "missing"]),
]


def _write(tmp_path, old, new):
    """In: tmp_path, old and new text. Out: str, BASE with the first old replaced by new, written to tmp_path."""
    text = open(BASE).read()
    assert old in text
    p = tmp_path / "bad.yaml"
    p.write_text(text.replace(old, new, 1))
    return str(p)


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: os.path.relpath(p, ROOT))
def test_shipped_yaml_passes(path):
    """Every shipped SG yaml passes the check with no error and no warning."""
    raw = U._load_sg_yaml(path)
    if not isinstance(raw, dict) or "nodes" not in raw:
        pytest.skip("not an SG yaml")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        U.check_yaml(raw, path)


@pytest.mark.parametrize("old, new, words", BAD)
def test_bad_value_refused(tmp_path, old, new, words):
    """One bad value per check: read_sg raises InputError naming the key, the value found and what is allowed."""
    path = _write(tmp_path, old, new)
    with pytest.raises(InputError) as err:
        U.read_sg(path)
    for w in words:
        assert w in str(err.value), (w, str(err.value))


def test_missing_nodes_and_mesh(tmp_path):
    """A yaml without nodes, or without cells and elements, is refused."""
    p = tmp_path / "no_mesh.yaml"
    p.write_text("msg: solid\nn_model: 1\nrefined: 0\n")
    with pytest.raises(InputError, match="nodes is missing"):
        U.read_sg(str(p))
    text = open(BASE).read()
    p.write_text(text[:text.index("cells:")] + text[text.index("mat_id:"):])
    with pytest.raises(InputError, match="cells or elements is missing"):
        U.read_sg(str(p))


def test_unknown_key_warns_with_closest(tmp_path):
    """An unknown key is read past with a warning that names it and the closest known key, the SG reads as before."""
    good = U.read_sg(BASE)
    path = _write(tmp_path, "refined: 0", "refined: 0\nsolvr: direct")
    with pytest.warns(UserWarning, match="unknown key solvr is not read, the closest known key is solver"):
        sg = U.read_sg(path)
    assert (sg["nodes"] == good["nodes"]).all() and sg["header"] == good["header"]
    path = _write(tmp_path, "cte: 5.000000000000000e-06}", "cte: 5.0e-6, densty: 1}")
    with pytest.warns(UserWarning, match=r"materials\[1\].densty is not read, the closest known key is "
                                         r"materials\[1\].density"):
        U.read_sg(path)


def test_run_checks_header_first(tmp_path):
    """sg_main.run refuses a bad header value with the check message before any int() of the header."""
    path = _write(tmp_path, "n_model: 3", "n_model: three")
    with pytest.raises(InputError, match="n_model is 'three', allowed: an integer"):
        M.run(path)


def test_table_matches_the_code():
    """The allowed solvers and criteria of the table are those of sg_solvers and sg_failure, every header key has a
    row, every block a table names exists."""
    rows = {(r[0], r[1]): r for r in U.YAML_KEYS}
    assert set(rows[("top", "solver")][5].split("|")) == set(SOLVERS) | {"auto", "iterative"}
    assert U.CRITERIA_NAMES == tuple(CRITERIA)
    assert all(("top", k) in rows for k in U._HEADER_KEYS)
    blocks = {r[0] for r in U.YAML_KEYS}
    assert all(r[2].split()[1] in blocks for r in U.YAML_KEYS if r[2].startswith("block"))
    assert len(rows) == len(U.YAML_KEYS)


def test_input_reference_is_current():
    """docs/reference/input.md is the text docs/scripts/input_reference.py makes from the table."""
    gen = runpy.run_path(os.path.join(ROOT, "docs", "scripts", "input_reference.py"))
    assert gen["render"]() == open(os.path.join(ROOT, "docs", "reference", "input.md")).read()


def test_command_on_a_folder(tmp_path):
    """opensg <folder> runs msg_batch on the folder: exit code 1 when an SG fails, the summary file is written."""
    (tmp_path / "broken.yaml").write_text("msg: solid\nn_model: 1\nrefined: 0\n")
    assert M.main([str(tmp_path)]) == 1
    assert "broken" in (tmp_path / "batch_summary.txt").read_text()
