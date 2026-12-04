"""Gate: OpenSG's thermoelastic results against SwiftComp 2.1, entry by entry.

Each folder of SwiftComp_thermal/ holding a `<case>.sc.k` is one test. The test runs `opensg <case>.yaml` in
tmp_path (opensg.cli.main, the route users run), reads OpenSG's `.out` and SwiftComp's `.sc.k`, and compares every
block both print at 1e-6 per entry (the metric and the pairing are in swiftcomp_k_parse.py). The fixtures and the
rules are described in SwiftComp_thermal/README.md.

Compared, by model:
- solid (n_model 3): the 6x6 stiffness and compliance, the engineering constants, the six effective CTEs.
- plate (n_model 2): the 6x6 stiffness and compliance (the A B D part of a Reissner-Mindlin 8x8), the thermal stress
  resultants N11T N22T N12T M11T M22T M12T against -OpenSG.
- beam (n_model 1): the classical 4x4 stiffness and compliance, the 6x6 mass matrix, the thermal stress resultants
  against -OpenSG. A Timoshenko beam also its 6x6 stiffness and compliance, its resultants on F1T M1T M2T M3T, and
  SwiftComp's classical 4x4 against OpenSG's Euler-Bernoulli run of the same yaml with `refined: 0`.
- P2_bimetal_KL (2-node line elements): A and B at 1e-6. SwiftComp's one-point rule makes its D block the midpoint
  value, so the D ratios are asserted as numbers (D66 exactly 15/16) and SwiftComp's compliance is checked as the
  inverse of OpenSG's A and B with SwiftComp's D.

Not compared, because one program does not print them:
- SwiftComp only: The Contributions to Effective Specific Heat, Effective Density, In-Plane Properties, Flexural
  Properties, the plate Effective Mass Matrix, Mass Center Location, the mass moments of inertia lines, Mass per
  unit span, Mass-Weighted Radius of Gyration, Tension Center Location, Shear Center Location, the principal
  bending, shear and inertial axes lines, Principal bending stiffness EI22 and EI33, Principal shear stiffness GA22
  and GA33, The torsional stiffness GJ, and The extension stiffness EA (it holds 1/S11, not K11).
- OpenSG only: The Effective Thermal Strains per Unit Temperature Change, F2T F3T of a Timoshenko beam, Q1T Q2T and
  the transverse shear rows and columns 7-8 of a Reissner-Mindlin plate (R06).

test_the_gate_reports_each_change perturbs copies of two `.sc.k` files and asserts that the comparison reports
every change, so the gate is known to fail when it should.
"""
import os
import re
import shutil
import struct
import time
from pathlib import Path

import numpy as np
import pytest

assert struct.calcsize("P") == 8

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import swiftcomp_k_parse as K  # noqa: E402

DATA = Path(__file__).resolve().parent / "SwiftComp_thermal"
CASES = sorted(p.name for p in DATA.iterdir() if p.is_dir() and (p / (p.name + ".sc.k")).is_file())

MACRO = {3: "3D", 2: "2D", 1: "1D"}
SC_ONLY = {
    "The Contributions to Effective Specific Heat", "Effective Density", "In-Plane Properties",
    "Flexural Properties", "Effective Mass Matrix", "Mass Center Location", "Mass moments of inertia i11=i22",
    "Mass per unit span", "Mass moment of inertia i11", "Mass moments of inertia i22", "Mass moments of inertia i33",
    "Mass-Weighted Radius of Gyration", "Tension Center Location", "Shear Center Location",
    "The principal bending axes rotated from the user coordinate system",
    "The principal shear axes rotated from the user coordinate system",
    "The principal inertial axes rotated from the user coordinate system",
    "The user coordinate axes are the principal bending axes.",
    "The user coordinate axes are the principal inertial axes.",
    "Principal bending stiffness EI22", "Principal bending stiffness EI33", "Principal shear stiffness GA22",
    "Principal shear stiffness GA33", "The torsional stiffness GJ", "The extension stiffness EA",
}
OSG_ONLY = {"The Effective Thermal Strains per Unit Temperature Change"}
# the comparisons each model must make with numbers on both sides
REQUIRED = {
    ("3D", 0): ["stiffness 6x6", "compliance 6x6", "engineering constants", "effective CTEs"],
    ("2D", 0): ["plate stiffness 6x6", "plate compliance 6x6", "thermal stress resultants"],
    ("2D", 1): ["plate stiffness 6x6 (A B D)", "plate compliance 6x6", "thermal stress resultants"],
    ("1D", 0): ["classical stiffness 4x4", "classical compliance 4x4", "mass matrix 6x6",
                "thermal stress resultants"],
    ("1D", 1): ["Timoshenko stiffness 6x6", "Timoshenko compliance 6x6", "classical stiffness 4x4",
                "classical compliance 4x4", "mass matrix 6x6", "thermal stress resultants"],
}
# P2_bimetal_KL: SwiftComp D / OpenSG D, read from the two files (D66 is 15/16)
P2_D_RATIO = {(0, 0): 0.9315417295, (1, 1): 0.9315417295, (0, 1): 0.9117446573, (2, 2): 15.0 / 16.0}

_RUNS = {}


# ---------------------------------------------------------------- running OpenSG
def _header(case):
    """In: a case name.  Out: (n_model, refined, yaml text) of its fixture yaml."""
    text = (DATA / case / (case + ".yaml")).read_text()
    n_model = int(re.search(r"^n_model:\s*(\d+)", text, re.M).group(1))
    refined = int(re.search(r"^refined:\s*(\d+)", text, re.M).group(1))
    return n_model, refined, text


def _run(stem, text, folder):
    """Write `<stem>.yaml` into folder and run `opensg <stem>.yaml` there.  Out: the path of `<stem>.out`."""
    from opensg.cli import main
    folder.mkdir(parents=True, exist_ok=True)
    (folder / (stem + ".yaml")).write_text(text)
    here = os.getcwd()
    try:
        os.chdir(folder)
        rc = main([stem + ".yaml"])
    finally:
        os.chdir(here)
    out = folder / (stem + ".out")
    assert not rc, "opensg %s.yaml exited %s" % (stem, rc)
    assert out.is_file(), "opensg wrote no %s.out" % stem
    return out


def opensg_result(case, tmp_root):
    """In: a case and a folder for runs.  Out: (OpenSG's .out, its Euler-Bernoulli twin's .out or None), run once
    per pytest session and kept for the gate test."""
    if case not in _RUNS:
        n_model, refined, text = _header(case)
        out = _run(case, text, tmp_root / case)
        twin = None
        if n_model == 1 and refined == 1:
            twin_text = re.sub(r"^refined:\s*1\s*$", "refined: 0", text, count=1, flags=re.M)
            assert twin_text != text
            twin = _run(case + "_classical", twin_text, tmp_root / (case + "_classical"))
        _RUNS[case] = (out, twin)
    return _RUNS[case]


@pytest.fixture(scope="module")
def run_root(tmp_path_factory):
    return tmp_path_factory.mktemp("swiftcomp_thermal")


# ---------------------------------------------------------------- comparing
def one_point_plate(case):
    """In: a case.  Out: True for a plate whose yaml holds 2-node line elements (SwiftComp's one-point rule)."""
    import yaml
    n_model, _, text = _header(case)
    sg = yaml.safe_load(text)
    cells = sg.get("cells") or sg.get("elements") or []
    return n_model == 2 and any(len(c) == 2 for c in cells)


def compare_case(case, out, twin, sck_text=None):
    """In: a case, OpenSG's .out, its Euler-Bernoulli twin or None, SwiftComp's text (None: the fixture).
    Out: (results, unpaired SwiftComp titles, unpaired OpenSG titles), as swiftcomp_k_parse.compare_blocks."""
    n_model, refined, _ = _header(case)
    if sck_text is None:
        sck_text = (DATA / case / (case + ".sc.k")).read_text(errors="replace")
    tw = (twin.stem, K.parse(str(twin))) if twin is not None else None
    return K.compare_blocks(MACRO[n_model], refined, K.parse(str(out)), K.parse_text(sck_text), tw,
                            one_point_plate(case))


def allowed(case, name, verdict):
    """In: a case, a comparison's name and verdict.  Out: True when the verdict passes for that case."""
    n_model, refined, _ = _header(case)
    if verdict in (K.AGREE, K.FLIP):
        return True
    if verdict == K.NOT_SC:
        return name in ("thermal stress resultants, F2T F3T", "thermal stress resultants, Q1T Q2T") \
            or name.endswith("8x8, shear rows 7-8")
    if verdict == "missing in OpenSG":
        return n_model == 2 and name == "mass matrix 6x6"
    if verdict == K.ONE_POINT:
        return one_point_plate(case) and (name.endswith("D block") or "compliance" in name)
    return False


# ---------------------------------------------------------------- the gate, one test per case
@pytest.mark.parametrize("case", CASES)
def test_opensg_matches_swiftcomp(case, run_root):
    t0 = time.time()
    out, twin = opensg_result(case, run_root)
    results, only_s, only_o = compare_case(case, out, twin)
    n_model, refined, _ = _header(case)
    for name, v, worst in results:
        print("%-24s %-54s %-9s %s" % (case, name, "" if worst is None else "%.1e" % worst, v))
    print("%-24s run and compare %.1f s" % (case, time.time() - t0))

    bad = [(n, v, w) for n, v, w in results if not allowed(case, n, v)]
    assert not bad, "%s: blocks that differ from SwiftComp: %s" % (case, bad)
    judged = {n.split(" (OpenSG")[0] for n, v, w in results if w is not None}
    missing = [n for n in REQUIRED[MACRO[n_model], refined] if not any(j.startswith(n) for j in judged)]
    assert not missing, "%s: comparisons not made: %s" % (case, missing)
    assert set(only_s) <= SC_ONLY, "%s: SwiftComp blocks no comparison covers: %s" % (case, set(only_s) - SC_ONLY)
    assert set(only_o) <= OSG_ONLY, "%s: OpenSG blocks no comparison covers: %s" % (case, set(only_o) - OSG_ONLY)

    if one_point_plate(case):
        # the D block as numbers, and SwiftComp's compliance as the inverse of OpenSG's A B with SwiftComp's D
        assert case == "P2_bimetal_KL", "a new plate of 2-node elements needs its own D ratios"
        O = K.by_kind(K.parse(str(out)))
        S = K.by_kind(K.parse_text((DATA / case / (case + ".sc.k")).read_text()))
        ko, ks = O["stiffness 6x6"]["M"], S["stiffness 6x6"]["M"]
        for (i, j), want in P2_D_RATIO.items():
            got = ks[3 + i, 3 + j] / ko[3 + i, 3 + j]
            assert abs(got / want - 1.0) <= 1e-6, "D%d%d ratio %.10f, expected %.10f" % (i + 1, j + 1, got, want)
        zero = np.abs(ko[3:, 3:]) <= 1e-6 * np.abs(ko[3:, 3:]).max()
        mask = np.array([[(i, j) in P2_D_RATIO or (j, i) in P2_D_RATIO for j in range(3)] for i in range(3)])
        assert np.all(zero | mask), "a D entry without an asserted ratio"
        assert np.all(np.abs(ks[3:, 3:])[zero] <= 1e-6 * np.abs(ks[3:, 3:]).max())
        mixed = ko.copy()
        mixed[3:, 3:] = ks[3:, 3:]
        c_mix = np.linalg.inv(mixed)
        sc = K.scale_of(c_mix)
        d = np.abs(S["compliance 6x6"]["M"] - c_mix) / sc
        assert d.max() <= K.TOL, "SwiftComp's compliance is not the inverse of A B with its D: %.2e" % d.max()


# ---------------------------------------------------------------- the gate can fail
def _perturb_pair(text, label, factor):
    """In: a .sc.k text, a `label = number` label, a factor.  Out: the text with that number times factor."""
    rx = re.compile(r"^(\s*" + re.escape(label) + r"\s*=\s*)(" + K.NUM + r")", re.M)
    m = rx.search(text)
    assert m, label
    return text[:m.start(2)] + "%.7E" % (K.fnum(m.group(2)) * factor) + text[m.end(2):]


def _perturb_matrix(text, title, i, j, factor):
    """In: a .sc.k text, a matrix title, its 0-based row and column, a factor.  Out: the text with that entry times
    factor."""
    lines = text.split("\n")
    k0 = next(k for k, s in enumerate(lines) if s.strip() == title)
    rows = [k for k in range(k0 + 2, len(lines)) if lines[k].strip()][:i + 1]
    k = rows[i]
    toks = list(re.finditer(K.NUM, lines[k]))
    t = toks[j]
    lines[k] = lines[k][:t.start()] + "%.7E" % (K.fnum(t.group()) * factor) + lines[k][t.end():]
    return "\n".join(lines)


def _verdicts(case, out, twin, text):
    results, _, _ = compare_case(case, out, twin, text)
    return {n: v for n, v, _ in results}


def test_the_gate_reports_each_change(run_root):
    solid, beam = "S1_two_phase_2d", "B1_two_material_EB"
    for case in (solid, beam):
        if case not in CASES:
            pytest.skip("fixture %s missing" % case)
    runs = {c: opensg_result(c, run_root) for c in (solid, beam)}
    texts = {c: (DATA / c / (c + ".sc.k")).read_text() for c in (solid, beam)}

    base = {c: _verdicts(c, *runs[c], texts[c]) for c in (solid, beam)}
    assert all(v in (K.AGREE, K.FLIP) for c in base for v in base[c].values()), base

    changes = [
        (solid, _perturb_pair(texts[solid], "alpha11", 1.0 + 1e-5), "effective CTEs"),
        (solid, _perturb_matrix(texts[solid], "The Effective Stiffness Matrix", 1, 1, 1.0 + 1e-5), "stiffness 6x6"),
        (beam, _perturb_pair(texts[beam], "F1T", 1.0 + 1e-5), "thermal stress resultants"),
        (beam, _perturb_pair(texts[beam], "M2T", -1.0), "thermal stress resultants"),
    ]
    for case, text, block in changes:
        assert text != texts[case]
        got = _verdicts(case, *runs[case], text)
        assert got[block].startswith("DIFFER"), "%s: the change in %s was not reported (%s)" % (case, block,
                                                                                               got[block])
        others = {n: v for n, v in got.items() if n != block}
        assert others == {n: v for n, v in base[case].items() if n != block}, "%s: other blocks moved" % case
