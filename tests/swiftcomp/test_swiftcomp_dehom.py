"""test_swiftcomp_dehom.py -- local strain and stress of OpenSG (msg_dehom) against SwiftComp's local analysis (.sc.sg).

case:   one folder of tests/swiftcomp (SwiftComp round 3): <case>_loads.txt, <case>_force_loads.txt and
        lcNN/<deck>.sc.sg, the SG yaml in
        tests/solid (the same SG as the .sc.k of its homogenization test)
"""
import struct
assert struct.calcsize("P") == 8

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc_check  # noqa: E402

CASES = sorted(d for d in os.listdir(HERE) if os.path.isdir(os.path.join(HERE, d)) and not d.startswith("_"))


@pytest.mark.swiftcomp
@pytest.mark.parametrize("case", CASES)
def test_all_points(case):
    """In: case. Out: None, every SwiftComp point of every load case within GATE (strain and stress)."""
    sc_check.assert_gate(case, sc_check.compare_case(case))


@pytest.mark.swiftcomp
@pytest.mark.ci
@pytest.mark.parametrize("case", sc_check.CI_DEHOM)
def test_three_points(case):
    """In: case. Out: None, the first, middle and last SwiftComp point of every load case within GATE."""
    n_row = sc_check.row_count(case)
    sc_check.assert_gate(case, sc_check.compare_case(case, rows=[0, n_row // 2, n_row - 1]))
