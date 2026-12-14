"""test_beam_from_shell.py -- beam constitutive laws (n_model 1) of msg: shell SGs.

manifest:  shell/manifest.json, the cases of category get_beam_props_from_shell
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

CASES = [c for c in homo_check.load_manifest(os.path.join(HERE, "manifest.json")) if c["category"] == "get_beam_props_from_shell"]
APERIODIC = ("surface_tube_pm45_aperiodic", "surface_bar_urc_segment12_aperiodic")
APERIODIC_REASON = ("the aperiodic shell surface segment is not in this release, use a periodic segment or a solid "
                    "segment")


def marks(c):
    """Pytest marks of one case: slow, and xfail for the aperiodic shell surface segments.

    Parameters
    ----------
    c : dict
        One manifest case.

    Returns
    -------
    marks : list of pytest.MarkDecorator
        The marks of the case.
    """
    out = [pytest.mark.slow] if c["slow"] else []
    if c["case"] in APERIODIC:
        out.append(pytest.mark.xfail(raises=NotImplementedError, strict=True, reason=APERIODIC_REASON))
    return out


@pytest.mark.parametrize("case", [pytest.param(c, id=c["case"], marks=marks(c)) for c in CASES])
def test_const_law(case):
    """In: case. Out: None, the constitutive law (and thermal entries, k_eff) equal the benchmark."""
    refs = homo_check.references(case)
    r = homo_check.run_case(case)
    homo_check.assert_benchmark(r, refs)
