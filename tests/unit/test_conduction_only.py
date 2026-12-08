"""The conduction-only run of the solid model: no material gives elastic constants, every one gives `conductivity`.

The solid model (n_model 3) then solves the conduction problem alone, on the node map, the pinned node and the SG
measure the elastic solve would use. The checks:

- the effective conductivity of a yaml without elastic constants equals the run of the same yaml with them, to
  1e-12 relative to the largest entry: a 1-D, a 2-D and a 3-D SG of the SwiftComp conduction benchmark (element
  frames, and the same SG with a ply angle of 30 deg as well), in the canonical spelling. The yamls in
  fixtures/conduction_only are the benchmark yamls (copied) and their twins with the elastic keys removed, both
  written by a script. The mesh spelling (list-form and dict-form materials) is written here;
- the `.out` holds the banner, the block "The Effective Thermal Conductivity" and the time line, nothing elastic,
  and read_k_blocks reads it;
- the refusals, one line each: materials with and without elastic constants, no elastic constants with `cte`, no
  elastic constants with n_model 1 or 2;
- the `opensg <yaml>` command runs such a yaml and refuses its dehomogenization."""
import os
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

assert struct.calcsize("P") == 8

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

EXACT = 1e-12
FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "conduction_only")
CASES = ["L0_two_layer_1d", "S1_two_phase_2d", "S5_frames_3d", "S5a_frames_angle_3d"]
ELASTIC_ENTRIES = ("C_eff", "law", "law_title", "V0", "C_ess", "cte_eff", "beta_eff", "thermal")
L_ENG = [140.0e9, 10.0e9, 10.0e9, 7.0e9, 7.0e9, 3.36e9, 0.3, 0.3, 0.49]


def close(got, want, rtol=EXACT):
    got, want = np.asarray(got, float), np.asarray(want, float)
    assert got.shape == want.shape, (got.shape, want.shape)
    err = np.abs(got - want).max()
    assert err <= rtol * np.abs(want).max(), "max error %.3e\n got  %s\n want %s" % (err, got, want)


def run(path, tmp_path, n_model=None, **kw):
    from opensg_solid.sg_homo import plate_homo_2d
    return plate_homo_2d(path, n_model=n_model, plot=False, workdir=str(tmp_path), recovery=False, **kw)


def out_of(path, tmp_path):
    return os.path.join(str(tmp_path), os.path.splitext(os.path.basename(path))[0] + ".out")


# ---------------------------------------------------------------- a small SG written here
def _y(v):
    if isinstance(v, dict):
        return "{" + ", ".join("%s: %s" % (k, _y(x)) for k, x in v.items()) + "}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_y(x) for x in v) + "]"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return "%.17e" % v
    return str(v)


def write_sg(tmp_path, name, materials, n_model=3, spelling="canonical", mixed=False):
    """A 2-D SG of 4 x 4 quads on the unit square, the middle 2 x 2 block material 1, the rest material 2.
    spelling: canonical (cells, dict materials), mesh_list (elements, list materials), mesh_dict (elements, dict
    materials). mixed=True splits the quads of the bottom row into two triangles each (two element types)."""
    n = 4
    nodes = [[i / n, j / n, 0.0] for j in range(n + 1) for i in range(n + 1)]
    cells, mat = [], []
    for j in range(n):
        for i in range(n):
            k = j * (n + 1) + i
            m = 1 if (1 <= i <= 2 and 1 <= j <= 2) else 2
            if mixed and j == 0:
                cells += [[k, k + 1, k + n + 2], [k, k + n + 2, k + n + 1]]
                mat += [m, m]
            else:
                cells.append([k, k + 1, k + n + 2, k + n + 1])
                mat.append(m)
    lines = ["msg: solid", "n_model: %d" % n_model, "refined: 0", "nodes:"]
    lines += ["- " + _y([float(x) for x in nd]) for nd in nodes]
    if spelling == "canonical":
        lines.append("cells:")
        lines += ["- " + _y(c) for c in cells]
    else:
        lines.append("elements:")
        lines += ["- " + _y([c + 1 for c in cell]) for cell in cells]
    lines.append("mat_id: " + _y(mat))
    lines.append("materials:")
    if spelling == "mesh_list":
        lines += ["- " + _y(materials[k]) for k in sorted(materials)]
    else:
        lines += ["  %d: %s" % (k, _y(materials[k])) for k in sorted(materials)]
    p = os.path.join(str(tmp_path), name + ".yaml")
    with open(p, "w") as f:
        f.write("\n".join(lines) + "\n")
    return p


def lamina(k, spelling="canonical", **extra):
    """A lamina with or without its elastic constants (k=conductivity, elastic=False drops them)."""
    elastic = extra.pop("elastic", True)
    if spelling == "mesh_list":
        m = {"name": extra.pop("name", "lamina")}
        if elastic:
            m["elastic"] = {"E": L_ENG[0:3], "G": L_ENG[3:6], "nu": L_ENG[6:9]}
    else:
        m = {"type": 1, "engineering": L_ENG} if elastic else {}
    m.update(extra)
    m["conductivity"] = k
    return m


# ---------------------------------------------------------------- equal to the run with elastic constants
@pytest.mark.parametrize("case", CASES)
def test_k_only_equals_the_run_with_elastic_constants(tmp_path, case):
    full = run(os.path.join(FIX, case + ".yaml"), tmp_path)
    bare = run(os.path.join(FIX, case + "_k_only.yaml"), tmp_path)
    assert bare.get("conduction_only") is True and "conduction_only" not in full
    for key in ELASTIC_ENTRIES:
        assert key not in bare, "conduction-only result carries %s" % key
    assert bare["conduction_time"] > 0.0
    assert bare["omega"] == pytest.approx(full["omega"], rel=1e-14)
    close(bare["k_eff"], full["k_eff"])


@pytest.mark.parametrize("spelling", ["canonical", "mesh_list", "mesh_dict"])
def test_every_spelling_with_conductivity_runs_without_elastic_constants(tmp_path, spelling):
    kf, km = [10.2, 1.256, 1.256], 0.18
    full = write_sg(tmp_path, "full_" + spelling,
                    {1: lamina(kf, spelling, angle=30.0, name="fibre"), 2: lamina(km, spelling, name="epoxy")},
                    spelling=spelling)
    bare = write_sg(tmp_path, "bare_" + spelling,
                    {1: lamina(kf, spelling, angle=30.0, name="fibre", elastic=False),
                     2: lamina(km, spelling, name="epoxy", elastic=False)}, spelling=spelling)
    rf, rb = run(full, tmp_path), run(bare, tmp_path)
    assert rb.get("conduction_only") is True and "C_eff" not in rb
    close(rb["k_eff"], rf["k_eff"])


# ---------------------------------------------------------------- the .out and read_k_blocks
def test_out_holds_only_the_conductivity_block(tmp_path):
    from opensg_solid.io.k_file import read_k_blocks
    p = os.path.join(FIX, "S5a_frames_angle_3d_k_only.yaml")
    r = run(p, tmp_path)
    with open(out_of(p, tmp_path)) as f:
        text = f.read()
    rows = [s for s in text.splitlines() if s.strip()]
    assert rows[0].startswith(" OpenSG msg-solid 3D conduction model (no elastic constants), omega 1, periodic")
    assert rows[1] == " The Effective Thermal Conductivity"
    assert set(rows[2].strip()) == {"-"}
    assert len(rows) == 7 and rows[6].startswith(" Time taken: ")
    for word in ("Stiffness", "Compliance", "Engineering", "Expansion", "Mass"):
        assert word not in text
    k = read_k_blocks(out_of(p, tmp_path))
    assert k["matrices"] == {} and "cte" not in k
    close(k["conductivity"], r["k_eff"], rtol=1e-7)          # 8 printed digits


def test_mixed_element_types(tmp_path):
    """Triangles and quads in one SG: the element batches and the SG measure of the mixed elastic solve."""
    kf, km = [10.2, 1.256, 1.256], 0.18
    full = write_sg(tmp_path, "full_mix", {1: lamina(kf, angle=30.0), 2: lamina(km)}, mixed=True)
    bare = write_sg(tmp_path, "bare_mix", {1: lamina(kf, angle=30.0, elastic=False), 2: lamina(km, elastic=False)},
                    mixed=True)
    rf, rb = run(full, tmp_path), run(bare, tmp_path)
    assert rb.get("conduction_only") is True
    assert rb["omega"] == pytest.approx(rf["omega"], rel=1e-14)
    close(rb["k_eff"], rf["k_eff"])


def test_density_and_the_aperiodic_mode(tmp_path):
    """No density at all, and the aperiodic mode (w = 0 on the boundary nodes) as in the elastic run."""
    kf, km = [10.2, 1.256, 1.256], 0.18
    full = write_sg(tmp_path, "full_ap", {1: lamina(kf, angle=30.0), 2: lamina(km)})
    bare = write_sg(tmp_path, "bare_ap", {1: lamina(kf, angle=30.0, elastic=False), 2: lamina(km, elastic=False)})
    rf = run(full, tmp_path, boundary="aperiodic")
    rb = run(bare, tmp_path, boundary="aperiodic")
    assert rb["n_boundary_nodes"] == rf["n_boundary_nodes"] > 0
    close(rb["k_eff"], rf["k_eff"])


# ---------------------------------------------------------------- refusals, one line each
def _one_line(exc):
    msg = str(exc.value)
    assert "\n" not in msg, msg
    return msg


def test_refuses_materials_with_and_without_elastic_constants(tmp_path):
    p = write_sg(tmp_path, "mixed", {1: lamina(10.0), 2: lamina(1.0, elastic=False)})
    with pytest.raises(ValueError) as e:
        run(p, tmp_path)
    msg = _one_line(e)
    assert "material 2 gives no elastic constants while material 1 does" in msg


def test_refuses_mixed_in_the_mesh_spelling_naming_the_material(tmp_path):
    p = write_sg(tmp_path, "mixed_mesh", {1: lamina(10.0, "mesh_list", name="fibre", elastic=False),
                                          2: lamina(1.0, "mesh_list", name="epoxy")}, spelling="mesh_list")
    with pytest.raises(ValueError) as e:
        run(p, tmp_path)
    assert "material fibre gives no elastic constants while material epoxy does" in _one_line(e)


def test_refuses_cte_without_elastic_constants(tmp_path):
    p = write_sg(tmp_path, "cte", {1: lamina(10.0, elastic=False, cte=[1.0e-6, 2.0e-5, 2.0e-5]),
                                   2: lamina(1.0, elastic=False)})
    with pytest.raises(ValueError) as e:
        run(p, tmp_path)
    assert "material 1 gives cte but no material gives elastic constants" in _one_line(e)


@pytest.mark.parametrize("n_model", [1, 2])
def test_refuses_the_plate_and_beam_models(tmp_path, n_model):
    p = write_sg(tmp_path, "nm%d" % n_model, {1: lamina(10.0, elastic=False), 2: lamina(1.0, elastic=False)},
                 n_model=n_model)
    with pytest.raises(ValueError) as e:
        run(p, tmp_path)
    assert "n_model is %d: the conductivity is the solid model's" % n_model in _one_line(e)


def test_with_elastic_constants_nothing_changes(tmp_path):
    """Every material with elastic constants: the elastic law and, with conductivity, k_eff after it."""
    r = run(os.path.join(FIX, "S1_two_phase_2d.yaml"), tmp_path)
    assert "C_eff" in r and "k_eff" in r and "conduction_only" not in r
    with open(out_of(os.path.join(FIX, "S1_two_phase_2d.yaml"), tmp_path)) as f:
        text = f.read()
    assert "The Effective Cauchy Continuum Stiffness Matrix" in text and "The Effective Thermal Conductivity" in text


# ---------------------------------------------------------------- the opensg command
def test_opensg_command_runs_and_refuses_the_dehomogenization(tmp_path):
    from opensg_solid.io.k_file import read_k_blocks
    d = tmp_path / "cli"
    d.mkdir()
    shutil.copyfile(os.path.join(FIX, "S1_two_phase_2d_k_only.yaml"), str(d / "k.yaml"))
    exe = shutil.which("opensg")
    pre = [exe] if exe else [sys.executable, "-c", "import sys; from opensg_solid.cli import main; main(sys.argv[1:])"]
    out = subprocess.run(pre + ["k.yaml"], cwd=str(d), capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "Effective thermal conductivity" in out.stdout
    k = read_k_blocks(str(d / "k.out"))
    assert k["matrices"] == {} and k["conductivity"].shape == (3, 3)
    out = subprocess.run(pre + ["k.yaml", "D"], cwd=str(d), capture_output=True, text=True, timeout=600)
    assert out.returncode != 0
    assert "refused: k.yaml gives no elastic constants, and dehomogenization needs the elastic law" in out.stderr
