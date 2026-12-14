"""test_thermal_from_solid.py -- thermal entries of the constitutive laws of msg: solid SGs.

manifest:  solid/manifest.json, the cases of category get_thermal_props_from_solid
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
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "swiftcomp"))
import sc_check  # noqa: E402  (markers slow, swiftcomp, ci)

CASES = [c for c in homo_check.load_manifest(os.path.join(HERE, "manifest.json")) if c["category"] == "get_thermal_props_from_solid"]


@pytest.mark.parametrize("case", [pytest.param(c, id=c["case"], marks=sc_check.marks(c))
                                  for c in CASES])
def test_const_law(case):
    """In: case. Out: None, the constitutive law (and thermal entries, k_eff) equal the benchmark."""
    refs = homo_check.references(case)
    r = homo_check.run_case(case)
    homo_check.assert_benchmark(r, refs)
