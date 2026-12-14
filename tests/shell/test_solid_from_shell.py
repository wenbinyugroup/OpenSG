"""test_solid_from_shell.py -- 3-D solid constitutive laws (n_model 3) of msg: shell SGs.

manifest:  shell/manifest.json, the cases of category get_solid_props_from_shell
case:      one SG yaml and its benchmark (SwiftComp .sc.k, saved law or stored external result)
solver:    "auto"
"""
import struct
assert struct.calcsize("P") == 8

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import homo_check  # noqa: E402

CASES = [c for c in homo_check.load_manifest(os.path.join(HERE, "manifest.json")) if c["category"] == "get_solid_props_from_shell"]


@pytest.mark.parametrize("case", [pytest.param(c, id=c["case"], marks=[pytest.mark.slow] if c["slow"] else [])
                                  for c in CASES])
def test_const_law(case):
    """In: case. Out: None, the constitutive law (and thermal entries, k_eff) equal the benchmark."""
    refs = homo_check.references(case)
    r = homo_check.run_case(case)
    homo_check.assert_benchmark(r, refs)
