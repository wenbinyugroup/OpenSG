"""test_k_reader.py -- the SwiftComp .k reader and block mapping of homo_check, on the R06 and R08 .k files.

manifest:  solid/manifest.json, cases thermal_plate_sandwich_rm (R06) and thermal_beam_box_spar_timo (R08)
r:         a result dict in OpenSG's layout built from the mapped .k blocks (no msg_homo run)
"""
import struct
assert struct.calcsize("P") == 8

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import homo_check  # noqa: E402

pytestmark = pytest.mark.ci

CASES = {c["case"]: c for c in homo_check.load_manifest(os.path.join(HERE, "manifest.json"))}
# case: (result shape of each mapped key, .k shape of each mapped block, first .k value of the thermal block)
EXPECT = {
    "thermal_plate_sandwich_rm": ({"const_law": (8, 8), "thermal.resultants": (8,)},
                                  {"const_law": (6, 6), "thermal.resultants": (6,)}, -6.1818846e2),
    "thermal_beam_box_spar_timo": ({"const_law": (6, 6), "thermal.resultants": (6,)},
                                   {"const_law": (6, 6), "thermal.resultants": (4,)}, 4.2388454),
}


def _result(refs, shapes):
    """In: references of a case, result shape per key. Out: result dict with each reference in its mapped place and
    a different nonzero number in every place no .k block maps onto."""
    r = {}
    for _, key, ref, (part, index), _ in refs:
        v = np.full(shapes[key], 7.0)
        if part is not None:
            v[part[0]:part[1], part[2]:part[3]] = ref
        elif index is not None:
            if v.ndim == 2:
                v[np.ix_(index, index)] = ref
            else:
                v[np.asarray(index)] = ref
        else:
            v[...] = ref
        head, _, tail = key.partition(".")
        if tail:
            r.setdefault(head, {})[tail] = v
        else:
            r[key] = v
    return r


@pytest.mark.parametrize("name", sorted(EXPECT))
def test_k_blocks_map(name):
    """In: case name. Out: None, the .k blocks map onto the result keys with their shapes, signs and places."""
    shapes, kshapes, first = EXPECT[name]
    refs = homo_check.references(CASES[name])
    assert {key: ref.shape for _, key, ref, _, _ in refs} == kshapes
    th = [ref for _, key, ref, _, _ in refs if key == "thermal.resultants"][0]
    assert abs(th[0] / (-first) - 1.0) < 1e-7          # sign -1: OpenSG's resultants are -SwiftComp's

    r = _result(refs, shapes)
    homo_check.assert_benchmark(r, refs)

    # a change of 1e-5 in a mapped entry fails, a change outside the mapped places does not
    r["thermal"]["resultants"][0] *= 1.0 + 1e-5
    with pytest.raises(AssertionError):
        homo_check.assert_benchmark(r, refs)
    r["thermal"]["resultants"][0] /= 1.0 + 1e-5
    r["const_law"][1, 1] *= 1.0 + 1e-5
    with pytest.raises(AssertionError):
        homo_check.assert_benchmark(r, refs)
    r["const_law"][1, 1] /= 1.0 + 1e-5
    if name == "thermal_plate_sandwich_rm":
        r["const_law"][6:, 6:] *= 3.0                    # the shear block G, which the .k does not print
    r["thermal"]["resultants"][1] = 1e3                  # plate N22T is mapped, beam F2T is not
    if name == "thermal_plate_sandwich_rm":
        with pytest.raises(AssertionError):
            homo_check.assert_benchmark(r, refs)
    else:
        homo_check.assert_benchmark(r, refs)
