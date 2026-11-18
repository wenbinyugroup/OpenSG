"""A 3-D msg-shell BEAM SG (n_model 1 on a quad/tri surface mesh) is the
boundary-solution SEGMENT route only: OpenSG has no periodic shell beam route.

Before the fix the CLI ran segment_timo_from_3dyaml for a segment yaml with
no `aperiodic:` key or `aperiodic: 0` (a periodic request) and wrote the
boundary-solution law -- the same digits as `aperiodic: 1` -- under a
`_Timo.out` header that says "tapered/aperiodic segment", with no refusal or
warning.  Now:

  (1) no key / `aperiodic: 0` / `aperiodic:` with no value -> SystemExit naming the cause and the remedy
      (`aperiodic: 1`), before any solve and before any file is written
      (not the --mesh picture, not the boundary yamls, not the .out);
  (2) `aperiodic: 1` -> the law is unchanged: the `_Timo.out` stiffness equals
      the clean v2.1.1 CLI on the same yaml to the last printed digit.

Fixture: tests/unit/fixtures/f4_seg_tube_pm45.yaml, a [45/-45] tube segment
(R 1 m, t 0.1 m, L 1.5 m, 24 hoop x 2 axial quads, `aperiodic: 1`), written
by the same construction as examples/OpenSG_shell/
5_taper_segment_aperiodic_boundaries/make_cylinder_segment.py, coarser.

Run:  python -m pytest -q -p no:cacheprovider tests/unit/test_shell_segment_periodic_refusal.py
"""
import os
import re
import shutil
import struct

import pytest

assert struct.calcsize("P") == 8, "64-bit interpreter required"

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "fixtures", "f4_seg_tube_pm45.yaml")
AP_LINE = re.compile(r"^aperiodic:.*$", re.M)

# The stiffness block of <base>_Timo.out written by the clean v2.1.1 CLI
# (`opensg_shell f4_seg_tube_pm45.yaml`, OML, 2 BLAS threads), 8 digits as
# printed.  Terms above max|K|/1000 are compared as printed; the rest are
# round-off (|K_ij| < 2e-4 against 7.7e9) and are checked to stay round-off.
K_BASE = [
    [7.6846656E+009, 2.0827383E-005, -3.4653947E-005, 7.8491235E+007, -1.2810866E-005, 5.4583072E-006],
    [2.0827383E-005, 3.0857839E+009, 1.5307193E-005, -7.0112643E-007, -3.6536262E+007, -2.7182228E-006],
    [-3.4653947E-005, 1.5307193E-005, 3.0857839E+009, 4.5126135E-007, 2.6839396E-005, -3.6536262E+007],
    [7.8491235E+007, -7.0112643E-007, 4.5126135E-007, 5.4730008E+009, -3.1578357E-005, 1.2979172E-004],
    [-1.2810866E-005, -3.6536262E+007, 2.6839396E-005, -3.1578357E-005, 3.4394253E+009, 2.3763765E-006],
    [5.4583072E-006, -2.7182228E-006, -3.6536262E+007, 1.2979172E-004, 2.3763765E-006, 3.4394253E+009],
]


def _yaml(tmp_path, aperiodic_line):
    """Copy the fixture into its own folder with the `aperiodic:` line
    replaced (None = removed); return the yaml path."""
    with open(FIXTURE) as f:
        txt = f.read()
    assert AP_LINE.search(txt), "fixture lost its aperiodic: line"
    txt = AP_LINE.sub("" if aperiodic_line is None else aperiodic_line, txt)
    if aperiodic_line is None:
        txt = txt.replace("\n\n", "\n", 1)
    d = tmp_path / "case"
    d.mkdir()
    p = d / "seg.yaml"
    p.write_text(txt)
    return str(p)


def _stiffness(out_path):
    """The 6x6 stiffness block of a SwiftComp-layout _Timo.out, as floats."""
    rows, on = [], False
    with open(out_path) as f:
        for ln in f:
            if "Stiffness Matrix" in ln:
                on = True
                continue
            if on:
                vals = ln.split()
                if len(vals) == 6:
                    rows.append([float(v) for v in vals])
                    if len(rows) == 6:
                        break
    assert len(rows) == 6, "no 6x6 stiffness block in %s" % out_path
    return rows


@pytest.mark.parametrize("engine", ["opensg_shell", "opensg"])
@pytest.mark.parametrize("line,shown", [
    (None, "no `aperiodic:` key"),
    ("aperiodic: 0", "`aperiodic: 0`"),
    # the key present with no value: yaml null, refused like an absent key,
    # and the message says the key has no value
    ("aperiodic:", "an `aperiodic:` key with no value"),
])
def test_periodic_shell_segment_is_refused(tmp_path, line, shown, engine):
    """A periodic request on a 3-D shell beam SG is refused before anything
    is solved or written; the message names the cause and the remedy."""
    if engine == "opensg_shell":
        from opensg_shell.cli import main
    else:
        from opensg.cli import main            # the unified command dispatches
    path = _yaml(tmp_path, line)
    with pytest.raises(SystemExit) as ei:
        main([path, "--mesh"])
    msg = str(ei.value.code)
    assert ei.value.code not in (0, None)
    assert "OpenSG has NO periodic shell beam route" in msg
    assert "boundary-solution SEGMENT route" in msg
    assert "Add  aperiodic: 1  to the yaml header" in msg
    assert shown in msg
    # nothing written: no mesh picture/msh, no boundary yamls, no .out/.npz
    assert sorted(os.listdir(os.path.dirname(path))) == ["seg.yaml"]


def test_periodic_classical_shell_segment_names_both_keys(tmp_path):
    """refined: 0 and no key: the refusal asks for both keys at once (the
    refined-0 refusal still guards a refined-0 yaml that has aperiodic: 1)."""
    from opensg_shell.cli import main
    path = _yaml(tmp_path, None)
    with open(path) as f:
        txt = f.read().replace("refined: 1", "refined: 0", 1)
    with open(path, "w") as f:
        f.write(txt)
    with pytest.raises(SystemExit) as ei:
        main([path])
    assert "Add  aperiodic: 1  and  refined: 1  to the yaml header" \
        in str(ei.value.code)
    assert sorted(os.listdir(os.path.dirname(path))) == ["seg.yaml"]


def test_aperiodic_shell_segment_law_unchanged(tmp_path):
    """`aperiodic: 1`: the segment route runs and writes the clean v2.1.1 law
    to the last printed digit."""
    from opensg_shell.cli import main
    d = tmp_path / "case"
    d.mkdir()
    path = str(d / "seg.yaml")
    shutil.copy(FIXTURE, path)
    assert main([path]) in (0, None)
    out = os.path.join(str(d), "seg_Timo.out")
    with open(out) as f:
        head = f.read()
    assert "tapered/aperiodic segment" in head
    K = _stiffness(out)
    kmax = max(abs(v) for r in K_BASE for v in r)
    for i in range(6):
        for j in range(6):
            ref = K_BASE[i][j]
            if abs(ref) > kmax / 1000.0:
                assert "%.7E" % K[i][j] == "%.7E" % ref, (i + 1, j + 1, K[i][j], ref)
            else:
                assert abs(K[i][j]) < 1e-12 * kmax, (i + 1, j + 1, K[i][j])
