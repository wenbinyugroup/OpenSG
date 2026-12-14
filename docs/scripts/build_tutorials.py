"""build_tutorials.py -- the OpenSG tutorials, generated from the cases of CASES.

Two steps, both on MSG with the 64-bit OpenSG environment:
  python build_tutorials.py --case <id>   runs one case as a user runs it: "opensg <id>.yaml" and, for a case with
                                          dehomogenization, "opensg <id>.yaml D", each called twice in one Python
                                          session (opensg.run): the page shows the screen and the .out of the second
                                          call, the first call's time stays in result.json. Then the SG picture, the
                                          stress plots
                                          (pvpython), the comparison with the reference and, where the page has one,
                                          the time of each solver. Writes docs/tutorials/_generated/<id>/.
  python build_tutorials.py --pages       writes one notebook (.ipynb, outputs stored) and one plain script (.py) per
                                          case, the pages msg_solid*.md and msg_shell*.md, tutorials/index.md and
                                          tutorials/comparison.md from the stored results. Notebooks, scripts and
                                          _generated folders of pages that are no longer in CASES are moved to MOVED.
  python build_tutorials.py --list        prints the case ids.

case:      one entry of CASES (id, group, title, text, src, add, ref, dehom, solvers, surface, solver_page)
RUNS:      folder of the runs (the yaml and every file the opensg command writes), env OPENSG_TUTORIAL_RUNS
SC_BENCH:  folder of the SwiftComp benchmark logs, env OPENSG_SC_BENCH
MOVED:     folder that receives the pages no longer generated, env OPENSG_TUTORIAL_MOVED
PVPYTHON:  ParaView pvpython used for the stress plots, env OPENSG_PVPYTHON
IEA_S10:   2D solid SG of the IEA blade station s10 (yaml), env OPENSG_IEA_S10_SOLID
SAMPLE_1:  SwiftComp deck of the 3D SG sample (.sc), env OPENSG_SAMPLE_1_SC, read from git tag v2.2.3 when unset
"""
import struct
assert struct.calcsize("P") == 8

import jax
jax.config.update("jax_enable_x64", True)

import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.dirname(HERE)
TREE = os.path.dirname(DOCS)
TESTS = os.path.join(TREE, "tests")
TUT = os.path.join(DOCS, "tutorials")
GEN = os.path.join(TUT, "_generated")
CASE_DIR = os.path.join(TESTS, "data", "tutorials")   # inputs and references, one folder per tutorial
RUNS = os.environ.get("OPENSG_TUTORIAL_RUNS", os.path.join(TREE, "..", "DOC2", "runs"))
SC_BENCH = os.environ.get("OPENSG_SC_BENCH", "/home/msg/a/bagla0/20261212_OpenSG_homo_rebuild/swiftcomp_benchmark")
MOVED = os.environ.get("OPENSG_TUTORIAL_MOVED",
                       "/home/msg/a/bagla0/claude_tmp_systematic/12132026/08_pypi_check/moved_pages/tutorials")
PVPYTHON = os.environ.get("OPENSG_PVPYTHON", "/home/msg/a/bagla0/opt/paraview/bin/pvpython")
PV_LIB = "/home/msg/a/bagla0/opt/paraview_extra_lib"
IEA_S10 = os.environ.get("OPENSG_IEA_S10_SOLID", os.path.join(CASE_DIR, "airfoil_section", "airfoil_section.yaml"))
SAMPLE_1 = os.environ.get("OPENSG_SAMPLE_1_SC", "")
SAMPLE_1_GIT = "v2.2.3:examples/OpenSG-solid/6_get_solid_props_from_3D_SG/sample_1/Sample_1.sc"
SQUARE_TUBE_LOG = "/home/msg/a/bagla0/OpenSG_LLM_Eval/refs/C22/swiftcomp/square_tube_conv_run.log"
TIMING = "one run on a shared server"
ALL_SOLVERS = ["direct", "superlu", "cg_cheb", "cg_amg"]
SOLVER_NAME = {"direct": "PARDISO, direct (`direct`)", "superlu": "SciPy SuperLU, direct (`superlu`)",
               "cg_cheb": "conjugate gradients, Chebyshev preconditioner (`cg_cheb`)",
               "cg_amg": "conjugate gradients, algebraic multigrid (`cg_amg`)"}
sys.path.insert(0, TESTS)
sys.path.insert(0, os.path.join(TESTS, "swiftcomp"))

K_TIMO = "Timoshenko Stiffness Matrix"


def unit_rows(n, value):
    """In: number of columns, value of the diagonal (float or list of n floats). Out: n load rows, one unit load
    case per column (list of list of float)."""
    v = value if isinstance(value, (list, tuple)) else [value] * n
    return [[float(v[i]) if i == j else 0.0 for j in range(n)] for i in range(n)]


K_SOLID = "The Effective Stiffness Matrix"
CASES = [
    # ---- msg_solid, beam
    dict(id="airfoil_section", group="msg_solid_beam", title="Airfoil section",
         text="A 2D SG of the cross section at station s10 of the IEA wind turbine blade, meshed with solid "
              "elements: the skin laminates, the two spar caps and the shear webs, homogenized to the Timoshenko "
              "beam constitutive law. The mesh is the PreVABS mesh of the section at mesh size 0.05 (6,658 elements), and "
              "the reference is VABS on the same mesh.",
         src=("file", IEA_S10),
         ref=dict(kind="vabs", path=os.path.join(CASE_DIR, "airfoil_section", "iea_s10_coarse.sg.K"), block=K_TIMO),
         dehom=dict(kind="force", columns="F1 F2 F3 M1 M2 M3", rows=unit_rows(6, 1.0), plot=5,
                    plot_text="load case 5, the bending moment M2 = 1 about the x2 axis (the chord direction), the "
                              "flapwise bending of the blade")),
    dict(id="tapered_segment", group="msg_solid_beam", title="Tapered blade segment",
         text="A 3D SG of segment 10 of the BAR-URC blade (span 37.93 m to 41.38 m), 42,974 eight-node hexahedra, "
              "not periodic along the span: the two end faces are solved as 2D SGs and their solutions are applied "
              "to the segment. Homogenized to the Timoshenko beam constitutive law per unit length. The mesh is "
              "`examples/data/Solid_3DSG/bar_urc_npl_1_ar_5-segment_10.yaml` of "
              "[OpenSG FEniCSx](https://github.com/wenbinyugroup/OpenSG-FEniCSx) (OpenSG 1.0), and the reference "
              "is the OpenSG FEniCSx result of the same segment (commit ef452e9, "
              "`examples/3_get_beam_props_from_3D_solid_segment.py` with `Taper=True`, solve time 33.2 s).",
         src=("file", os.path.join(CASE_DIR, "tapered_segment", "tapered_segment.yaml")),
         ref=dict(kind="fenicsx", path=os.path.join(CASE_DIR, "tapered_segment", "fenicsx_segment_10.txt")),
         bounds=dict(left=("tapered_segment_left.yaml", "seg10_left.sg.K", 37.931),
                     right=("tapered_segment_right.yaml", "seg10_right.sg.K", 41.379))),
    # ---- msg_solid, plate
    dict(id="laminate_plate", group="msg_solid_plate", title="Laminate plate",
         text="A 9-ply laminate given as a 1D SG through the thickness (one five-node line element per ply), "
              "homogenized to the Reissner-Mindlin plate constitutive law.",
         src=("test", "solid", "plate_layup_line5_r1"),
         dehom=dict(kind="strain", columns="e11 e22 2e12 k11 k22 2k12",
                    rows=unit_rows(6, [1e-3, 1e-3, 1e-3, 1.3123e-2, 1.3123e-2, 1.3123e-2]), plot=4,
                    plot_text="load case 4, the curvature k11 = 1.3123e-2 (a surface strain of 1e-3 on the 0.1524 "
                              "thick laminate)")),
    dict(id="sandwich_plate", group="msg_solid_plate", title="Sandwich plate",
         text="A 2D SG of a sandwich plate: two face laminates and a re-entrant honeycomb core, 6640 three-node "
              "triangles. Homogenized to the classical plate constitutive law, then dehomogenized under six unit "
              "strains.",
         src=("test", "solid", "plate_rhc_tri3_r0"),
         dehom=dict(kind="strain", columns="e11 e22 2e12 k11 k22 2k12", sc="plate_rhc_tri3_r0", plot=4,
                    plot_text="load case 4, the curvature k11")),
    # ---- msg_solid, solid
    dict(id="ud_composite", group="msg_solid_solid", title="Unidirectional composite",
         text="A 2D SG of a unidirectional composite, a fiber in a matrix. Every element carries its material "
              "frame in the orientation block, here with the fiber axis normal to the SG plane. Homogenized to the "
              "3D solid constitutive law, then dehomogenized under six unit strains.",
         src=("test", "solid", "solid_udcomp_frames_tri3"),
         dehom=dict(kind="strain", columns="e11 e22 e33 2e23 2e13 2e12", sc="solid_udcomp_frames_tri3", plot=1,
                    plot_text="load case 1, the strain e11 = 1e-3 along the fiber")),
    dict(id="square_tube", group="msg_solid_solid", title="Square tube",
         text="A 2D SG of a square grid: walls of one orthotropic ply on a square midline. Homogenized to the 3D "
              "solid constitutive law per unit area of the walls (omega 0.12).",
         src=("file", os.path.join(CASE_DIR, "square_tube", "square_tube.yaml")),
         ref=dict(kind="swiftcomp", path=os.path.join(CASE_DIR, "square_tube", "square_tube.sc.k"), block=K_SOLID,
                  log=SQUARE_TUBE_LOG),
         dehom=dict(kind="strain", columns="e11 e22 e33 2e23 2e13 2e12", rows=unit_rows(6, 1e-3), plot=2,
                    plot_text="load case 2, the strain e22 = 1e-3 in the plane of the SG")),
    dict(id="sg_3d_sample", group="msg_solid_solid", title="3D SG sample",
         text="A 3D SG of an aluminum lattice sample, 545741 four-node tetrahedra, periodic along the three axes. "
              "Homogenized to the 3D solid constitutive law.",
         src=("sample_1",),
         ref=dict(kind="swiftcomp", path=os.path.join(CASE_DIR, "sg_3d_sample", "Sample_1.sc.k"), block=K_SOLID),
         dehom=dict(kind="strain", columns="e11 e22 e33 2e23 2e13 2e12", rows=unit_rows(6, 1e-3), plot=1,
                    plot_text="load case 1, the strain e11 = 1e-3")),
    # ---- msg_solid, thermal
    dict(id="thermal_expansion", group="msg_solid_thermal", title="Unidirectional composite thermal expansion",
         text="A 2D SG of a unidirectional glass/epoxy composite with a coefficient of thermal expansion for each "
              "material: the 3D solid constitutive law and the effective coefficients of thermal expansion.",
         src=("test", "solid", "thermal_solid_ud_frames_tri3"),
         dehom=dict(kind="force", columns="s11 s22 s33 s23 s13 s12, then the temperature change dT",
                    rows=[r + [0.0] for r in unit_rows(6, 1e6)] + [[0.0] * 6 + [1.0]], plot=7,
                    plot_text="load case 7, a uniform temperature change dT = 1 with zero average stress: the "
                              "stress left in the SG by the different expansion of fiber and matrix")),
    dict(id="thermal_conductivity", group="msg_solid_thermal", title="Unidirectional yarn conductivity",
         text="A 2D SG of a unidirectional yarn (fiber and matrix) with a thermal conductivity for each material: "
              "the effective 3x3 thermal conductivity.",
         src=("test", "solid", "cond_yarn_frames_tri3")),
    # ---- msg_shell, beam
    dict(id="airfoil_section_shell", group="msg_shell_beam", title="Airfoil section (shell)",
         text="The cross section at station s10 of the IEA wind turbine blade with the walls meshed as shell line "
              "elements on the wall mid-surface, homogenized to the Timoshenko beam constitutive law. The reference "
              "is VABS on the solid mesh of the same section, so the differences are those of the shell model of "
              "the walls.",
         src=("test", "shell", "line_iea22_r020_refined"), add=["reference: 0.5"],
         ref=dict(kind="vabs", path=os.path.join(CASE_DIR, "airfoil_section", "iea_s10_coarse.sg.K"), block=K_TIMO)),
    # ---- msg_shell, solid
    dict(id="cellular_solid", group="msg_shell_solid", title="Cellular solid",
         text="A 2D SG of a cellular solid with walls inclined at 15 degrees, made of shell line elements, "
              "homogenized to the 3D solid constitutive law. The reference is the SwiftComp result of Deo et al. "
              "(2023) on a solid mesh of the walls.",
         src=("test", "shell", "line_honeycomb_p15_omega"), add=["reference: 0.5"],
         dehom=dict(kind="strain", columns="e11 e22 e33 2e23 2e13 2e12", rows=unit_rows(6, 1e-3), plot=2,
                    plot_text="load case 2, the strain e22 = 1e-3 in the plane of the SG"),
         ref=dict(kind="table", path=os.path.join(CASE_DIR, "cellular_solid", "deo2023_swiftcomp.txt"), scale=1e6)),
    dict(id="hierarchical_square", group="msg_shell_solid", title="Hierarchical square",
         text="A 2D SG of a hierarchical square lattice made of shell line elements, homogenized to the 3D solid "
              "constitutive law. The reference is the SwiftComp result of Deo et al. (2023) on a solid mesh of the "
              "walls.",
         src=("file", os.path.join(CASE_DIR, "hierarchical_square", "hierarchical_square.yaml")),
         dehom=dict(kind="strain", columns="e11 e22 e33 2e23 2e13 2e12", rows=unit_rows(6, 1e-3), plot=2,
                    plot_text="load case 2, the strain e22 = 1e-3 in the plane of the SG"),
         ref=dict(kind="table", path=os.path.join(CASE_DIR, "hierarchical_square", "deo2023_swiftcomp.txt"),
                  scale=1e6)),
    dict(id="schwarz_p_lattice", group="msg_shell_solid", title="Schwarz P lattice", surface=True,
         text="A Schwarz P minimal surface made of shell surface elements, periodic along the three axes, "
              "homogenized to the 3D solid constitutive law.",
         src=("test", "shell", "surface_schwarz_p")),
    # ---- solvers
    dict(id="solvers", group=None, title="Solvers", solver_page=True, solvers=ALL_SOLVERS,
         text="The Reissner-Mindlin plate SG of 6640 three-node triangles run with each linear solver of OpenSG: "
              "direct (PARDISO), superlu (SciPy SuperLU), cg_cheb (conjugate gradients with a Chebyshev "
              "preconditioner) and cg_amg (conjugate gradients with algebraic multigrid). The page lists the time "
              "of each and the time SwiftComp took for the same SG.",
         src=("test", "solid", "plate_rhc_tri3_r1")),
]
EXTRA = {"msg_solid_beam": ["failure"], "msg_shell_beam": ["tapered_shell_segment", "shell_cross_section"]}    # pages written by hand (docs/tutorials/failure.ipynb), kept and listed
HOLD = {"airfoil_section_shell": "waits for the IEA blade input file"}     # cases left out of the pages
CASES = [c for c in CASES if c["id"] not in HOLD]
BY_ID = {c["id"]: c for c in CASES}

TREE_PAGES = [("msg_solid", "SGs meshed with solid elements.",
               [("msg_solid_beam", "Beam"), ("msg_solid_plate", "Plate"), ("msg_solid_solid", "Solid"),
                ("msg_solid_thermal", "Thermal")]),
              ("msg_shell", "SGs meshed with shell elements.",
               [("msg_shell_beam", "Beam"), ("msg_shell_solid", "Solid")])]
INDEX = ("# Tutorials\n\nEach tutorial runs one SG with OpenSG as a user runs it: the input, the command and what it "
         "prints, the .out file, the dehomogenization with its stress plots where the case has one, and the "
         "comparison with SwiftComp or VABS. The notebooks store their outputs, the plain scripts next to them run "
         "the same steps. The pages are generated by `docs/scripts/build_tutorials.py`.\n\nEach tutorial runs the "
         "`opensg` command in a notebook (download it from the page), with a plain `.py` script beside it. The same "
         "run from Python is in {doc}`../getting_started`.\n\n```{toctree}\n:maxdepth: 1\n\nmsg_solid\nmsg_shell\n"
         "solvers\ncomparison\n```\n")
REF_NAME = {"fenicsx": "OpenSG FEniCSx", "swiftcomp": "SwiftComp", "vabs": "VABS", "table": "SwiftComp", "text": "FEniCSx OpenSG",
            "dat": "the stored OpenSG result (the SwiftComp result is to be added)"}
ELEMENT = {(1, 2): "line2", (1, 3): "line3", (1, 5): "line5", (2, 3): "tri3", (2, 6): "tri6", (2, 4): "quad4",
           (2, 8): "quad8", (2, 9): "quad9", (3, 4): "tet4", (3, 10): "tet10", (3, 8): "hex8", (3, 20): "hex20"}
MODEL = {(1, 0): "Euler-Bernoulli beam", (1, 1): "Timoshenko beam", (2, 0): "classical plate",
         (2, 1): "Reissner-Mindlin plate", (3, 0): "3D solid"}
COMP = ["11", "22", "33", "23", "13", "12"]


# ================================================================ helpers
def manifest_case(tree, case):
    import homo_check
    for m in homo_check.load_manifest(os.path.join(TESTS, tree, "manifest.json")):
        if m["case"] == case:
            return m
    raise KeyError(case)


def env():
    e = dict(os.environ)
    e["PYTHONPATH"] = os.path.join(TREE, "src") + os.pathsep + e.get("PYTHONPATH", "")
    return e


def set_solver(text, solver):
    """In: yaml text, solver name. Out: the text with the top-level key solver set."""
    if re.search(r"(?m)^solver:", text):
        return re.sub(r"(?m)^solver:.*$", "solver: %s" % solver, text)
    return "solver: %s\n%s" % (solver, text)


def log_time(path):
    """In: SwiftComp log. Out: seconds between 'SwiftComp begins at' and 'ends at' (hhmmss.sss clock time) or None."""
    t = {}
    for line in open(path, errors="replace"):
        m = re.search(r"SwiftComp (begins|ends) at\s+([0-9.]+)", line)
        if m:
            t[m.group(1)] = float(m.group(2))
    if "begins" not in t or "ends" not in t:
        return None

    def sec(v):
        h, r = divmod(v, 10000)
        mi, s = divmod(r, 100)
        return h * 3600 + mi * 60 + s
    d = sec(t["ends"]) - sec(t["begins"])
    return d + 86400 if d < 0 else d


def swiftcomp_time(case, k_path):
    """In: test case name, path of its .sc.k. Out: seconds from the homogenization log of the SwiftComp benchmark, or
    None. Looked for in this order: <case>/<deck>.sc.log (rounds 1 and 2), then round3/<case>/lc01/<deck>.sc.H.log."""
    if not os.path.isdir(SC_BENCH):
        return None
    deck = os.path.basename(k_path)[:-2] if k_path else None          # <deck>.sc
    cands = []
    for root, _, files in sorted(os.walk(SC_BENCH)):
        if os.path.basename(root) == case:
            cands += [os.path.join(root, f) for f in files if f.endswith(".sc.log")]
        cands += [os.path.join(root, f) for f in files if deck and f == deck + ".log"]
    lc01 = os.path.join(SC_BENCH, "round3", case, "lc01")
    if os.path.isdir(lc01):
        cands += [os.path.join(lc01, f) for f in sorted(os.listdir(lc01)) if f.endswith(".sc.H.log")]
    for p in cands:
        t = log_time(p)
        if t is not None:
            return t
    return None


def short_yaml(path):
    """In: SG yaml. Out: its top-level one-line keys, the first 3 nodes and a line "...". A flow mapping that runs over
    several lines is kept whole."""
    lines = open(path, errors="replace").read().splitlines()
    out, k = [], 0
    while k < len(lines):
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):\s*(\S.*)?$", lines[k])
        if m and m.group(2) and not m.group(2).startswith("#"):
            block = [lines[k]]
            while sum(b.count("{") for b in block) > sum(b.count("}") for b in block) and k + 1 < len(lines):
                k += 1
                block.append(lines[k])
            out += block
        k += 1
    i = lines.index("nodes:")
    return "\n".join(out + lines[i:i + 4] + ["..."])


def plain_yaml(text):
    """In: shortened yaml text. Out: the same lines without comment lines and trailing comments."""
    return "\n".join(re.sub(r"\s+#.*$", "", ln) for ln in text.splitlines() if not ln.lstrip().startswith("#"))


def screen_time(screen):
    m = re.search(r"Time taken:\s*([0-9.]+)", screen or "")
    return float(m.group(1)) if m else None


def sc_to_yaml(sc, out):
    """Writes the OpenSG yaml of a SwiftComp 3D SG deck of four-node tetrahedra and one isotropic material.
    In: deck path, yaml path. Out: (nodes, elements)."""
    toks = [ln.split() for ln in open(sc) if ln.strip()]
    k = 2
    nn, ne = int(toks[k][1]), int(toks[k][2])
    nd = [toks[k + 1 + i][1:4] for i in range(nn)]
    el = [toks[k + 1 + nn + i][2:6] for i in range(ne)]
    e_mod, nu = float(toks[k + 1 + nn + ne + 2][0]), float(toks[k + 1 + nn + ne + 2][1])
    g_mod = e_mod / (2 * (1 + nu))
    with open(out, "w") as f:
        f.write("# 3D SG sample: an aluminum lattice of four-node tetrahedra (MPa)\nmsg: solid\nn_model: 3\n"
                "refined: 0\nnodes:\n")
        f.write("".join("- [%s %s %s]\n" % tuple(p) for p in nd))
        f.write("elements:\n" + "".join("- [%s %s %s %s]\n" % tuple(e) for e in el))
        f.write("materials:\n- name: aluminum\n  density: 0.0\n  elastic:\n"
                "    E: [%.6f, %.6f, %.6f]\n    G: [%.6f, %.6f, %.6f]\n    nu: [%.6f, %.6f, %.6f]\n"
                "sets:\n  element:\n  - name: aluminum\n    labels: all\n"
                % ((e_mod,) * 3 + (g_mod,) * 3 + (nu,) * 3))
    return nn, ne


def source_text(c, run):
    """In: case, run folder. Out: the yaml text of the case (before the added lines)."""
    kind = c["src"][0]
    if kind == "test":
        m = manifest_case(c["src"][1], c["src"][2])
        return open(os.path.join(m["root"], m["yaml"])).read()
    if kind == "file":                          # a tutorial yaml of the data folder: its dehom line is written again
        return "".join(ln for ln in open(c["src"][1]) if not ln.startswith("dehom:"))
    sc = SAMPLE_1
    if not sc:
        sc = os.path.join(run, "Sample_1.sc")
        with open(sc, "wb") as f:
            f.write(subprocess.run(["git", "show", SAMPLE_1_GIT], cwd=TREE, capture_output=True, check=True).stdout)
    y = os.path.join(run, "_sample.yaml")
    sc_to_yaml(sc, y)
    text = open(y).read()
    os.remove(y)
    return text


# ================================================================ references
def entry_names(key, ref):
    if ref.ndim == 2:
        p = "k" if key == "k_eff" else "C"
        return {(i, j): "%s%d%d" % (p, i + 1, j + 1) for i in range(ref.shape[0]) for j in range(ref.shape[1])}
    return {(i,): ("CTE %s" % COMP[i] if key == "cte_eff" and len(ref) == 6 else "entry %d" % (i + 1))
            for i in range(len(ref))}


def compare(v, ref, key, entries=None):
    """In: OpenSG values v, reference ref, result key, optional [(name, index, reference value)] to compare.
    Out: dict of the table rows and the largest percent difference. Without entries: the upper triangle and the
    diagonal of a square matrix (the unique entries of a symmetric matrix), every entry otherwise. Entries with
    |reference| < 1e-6 max|reference| are counted, not listed."""
    v = np.asarray(v, float)
    if entries is None:
        ref = np.asarray(ref, float)
        names = entry_names(key, ref)
        square = ref.ndim == 2 and ref.shape[0] == ref.shape[1]
        entries = [(names[ij], ij, float(ref[ij])) for ij in np.ndindex(ref.shape) if not (square and ij[0] > ij[1])]
    big = max(abs(r) for _, _, r in entries)
    rows, small = [], 0
    for name, ij, r in entries:
        if abs(r) >= 1e-6 * big:
            rows.append([name, float(v[ij]), r, 100.0 * abs(v[ij] - r) / abs(r)])
        else:
            small += 1
    return dict(rows=rows, max_pct=max(x[3] for x in rows), n_small=small)


def references(c, r):
    """In: case, msg_homo result. Out: list of comparisons (dict: kind, label, key, rows, max_pct, n_small, ref_s)."""
    import homo_check
    out = []
    ref = c.get("ref")
    if ref is None:
        m = manifest_case(c["src"][1], c["src"][2])
        for label, key, val, pick, _ in homo_check.references(m):
            v = homo_check.select(homo_check._get(r, key), pick)
            v = v.reshape(val.shape) if v.size == val.size else v
            b = next(b for b in m["benchmark"] if os.path.basename(b.get("k") or b.get("file")) == label)
            cm = compare(v, val, key)
            t = swiftcomp_time(m["case"], os.path.join(m["root"], b["k"])) if b["kind"] == "swiftcomp" else None
            cm.update(kind=b["kind"], label=label, key=key, ref_s=t)
            out.append(cm)
        return out
    law = np.asarray(r["const_law"], float)
    if ref["kind"] in ("table", "fenicsx"):
        entries = []
        for line in open(ref["path"]):
            if line.strip() and not line.startswith("#"):
                name, val = line.split()
                entries.append((name, (int(name[1]) - 1, int(name[2]) - 1), float(val) * ref.get("scale", 1.0)))
        cm = compare(law, None, "const_law", entries)
    else:
        K = homo_check.parse_k(ref["path"])
        cm = compare(law, K[next(k for k in K if k.startswith(ref["block"]))], "const_law")
    t = log_time(ref["log"]) if ref.get("log") and os.path.exists(ref["log"]) else None
    cm.update(kind=ref["kind"], label=os.path.basename(ref["path"]), key="const_law", ref_s=t)
    return [cm]


# ================================================================ SG picture (matplotlib, the real solved mesh)
def sg_picture(sg, c, png):
    """Draws the SG mesh coloured by material (solid) or layup (shell). Out: True when element frame arrows are drawn."""
    arrows = False
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    nodes = np.asarray(sg["nodes"], float)
    cells = [list(map(int, e)) for e in sg["cells"]]
    if sg["msg"] == "shell":
        from opensg.sg_utilities import element_sections
        group = element_sections(sg) + 1
        gname = [s.get("elementSet", "layup %d" % (k + 1)) for k, s in enumerate(sg["sections"])]
        label = "layup"
    else:
        group = np.asarray(sg["mat_id"], int)
        mats = sg["materials"]
        gname = {k: str(mats[k].get("name", "material %d" % k)) if isinstance(mats[k], dict) else "material %d" % k
                 for k in mats}
        label = "material"
    ids = sorted(set(int(g) for g in group))
    col = {g: plt.cm.rainbow(x) for g, x in zip(ids, np.linspace(0, 1, max(len(ids), 2))[:len(ids)])}

    def name(g):
        return gname[g - 1] if isinstance(gname, list) else gname.get(g, "%s %d" % (label, g))

    handles = [plt.Rectangle((0, 0), 1, 1, fc=col[g]) for g in ids]
    surface = sg["msg"] == "shell" and c.get("surface", False)
    beam = int(sg["header"]["n_model"]) == 1
    n_sg = 3 if surface else (2 if sg["msg"] == "shell" else int(sg.get("dim", nodes.shape[1])))
    if n_sg == 1:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        x3 = nodes[:, 0]
        for e, g in zip(cells, group):
            lo, hi = sorted([x3[e[0]], x3[e[1]]])
            ax.add_patch(plt.Rectangle((0, lo), 1, hi - lo, fc=col[int(g)], ec="k", lw=0.6))
            ax.plot(np.full(len(e), 0.5), x3[e], "k.", ms=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(x3.min(), x3.max())
        ax.set_xticks([])
        ax.set_ylabel("x3")
    elif n_sg == 2 and sg["msg"] == "shell":
        span = np.ptp(nodes, axis=0)
        a, b = np.argsort(span)[::-1][:2]
        a, b = sorted([a, b])
        fig, ax = plt.subplots(figsize=(7, 6))
        segs = [nodes[[e[0], e[1]]][:, [a, b]] for e in cells]
        ax.add_collection(LineCollection(segs, colors=[col[int(g)] for g in group], linewidths=2.5))
        ax.plot(nodes[:, a], nodes[:, b], "k.", ms=2)
        ax.set_aspect("equal")
        ax.autoscale()
        ax.set_xlabel("y2" if beam else "x%d" % (a + 1))
        ax.set_ylabel("y3" if beam else "x%d" % (b + 1))
    elif n_sg == 2:
        fig, ax = plt.subplots(figsize=(7, 6))
        corner = {3: 3, 6: 3, 4: 4, 8: 4, 9: 4}
        polys = [nodes[e[:corner[len(e)]]][:, :2] for e in cells]
        ax.add_collection(PolyCollection(polys, facecolors=[col[int(g)] for g in group], edgecolors="none" if len(cells) > 2000 else "k",
                                         linewidths=0 if len(cells) > 2000 else 0.6))
        ori = sg.get("orientation")
        if ori is not None:
            ori = np.asarray(ori, float).reshape(len(cells), 9)
            if np.ptp(ori, axis=0).max() > 1e-9 and len(cells) <= 2000:   # frames differ, mesh not dense: draw the in-plane axis
                cen = np.array([p.mean(0) for p in polys])
                pick = np.linspace(0, len(cells) - 1, min(len(cells), 250)).astype(int)
                e1, e2 = ori[pick, 0:3], ori[pick, 3:6]
                d = np.where((np.linalg.norm(e1[:, :2], axis=1) > 0.3)[:, None], e1[:, :2], e2[:, :2])
                L = 0.025 * float(np.ptp(nodes[:, :2], axis=0).max())
                ax.quiver(cen[pick, 0], cen[pick, 1], d[:, 0], d[:, 1], color="k", scale_units="xy",
                          scale=1.0 / L, width=0.002)
                arrows = True
        ax.set_aspect("equal")
        ax.autoscale()
        ax.set_xlabel("y2" if beam else "x1")
        ax.set_ylabel("y3" if beam else "x2")
    else:
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111, projection="3d")
        if surface:
            corner = {3: 3, 6: 3, 4: 4, 8: 4, 9: 4}
            faces = [(e[:corner[len(e)]], g) for e, g in zip(cells, group)]
        else:
            fdef = {4: [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)],
                    10: [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)],
                    8: [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
                    20: [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]}
            seen = {}
            for e, g in zip(cells, group):
                for f in fdef[len(e)]:
                    t = tuple(e[k] for k in f)
                    key = tuple(sorted(t))
                    seen[key] = None if key in seen else (t, g)
            faces = [v for v in seen.values() if v is not None]
        if beam:                                # plot axes (x3, x1, x2): the beam axis mesh z along the horizontal
            nodes = nodes[:, [2, 0, 1]]
        polys = [nodes[list(f)] for f, _ in faces]
        ax.add_collection3d(Poly3DCollection(polys, facecolors=[col[int(g)] for _, g in faces], edgecolors="none" if len(polys) > 3000 else "k",
                                             linewidths=0 if len(polys) > 3000 else 0.3))
        lo, hi = nodes.min(0), nodes.max(0)
        for k, f in enumerate((ax.set_xlim, ax.set_ylim, ax.set_zlim)):
            f(lo[k], hi[k])
        ax.set_box_aspect(tuple(np.maximum(hi - lo, 1e-3 * (hi - lo).max())))
        names = ("x3", "x1", "x2") if beam else ("x1", "x2", "x3")    # a beam segment: its axis x3 horizontal
        ax.set_xlabel(names[0], labelpad=8)
        ax.set_ylabel(names[1], labelpad=8)
        ax.set_zlabel(names[2], labelpad=8)
    if len(ids) <= 20:
        fig.legend(handles, [name(g) for g in ids], title=label, loc="center left", bbox_to_anchor=(0.86, 0.5),
                   frameon=False)
        fig.subplots_adjust(right=0.82)
    fig.savefig(png, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return arrows


# ================================================================ dehomogenization plots
def gauss_field(path, n_cells):
    """In: <base>_<case>_gauss.vtu written by "opensg <case>.yaml D", number of SG elements. Out: dict of points,
    stress and element (0-based)."""
    import meshio
    m = meshio.read(path)
    el = np.asarray(m.point_data["element"]).ravel().astype(int)
    if el.min() == 1 and el.max() == n_cells:
        el = el - 1
    return dict(points=np.asarray(m.points), stress=np.asarray(m.point_data["stress"]), element=el)


def exploded_vtu(r, sg, comp_idx, path):
    """Each element keeps its own corner nodes, the stress of the element fitted linearly through its integration
    points and evaluated at those corners (the field jumps across elements and materials, no node averaging).
    In: field r (points, stress, element), sg, components to store (list of int). Out: path written."""
    import meshio
    nodes = np.asarray(sg["nodes"], float)
    cells = [list(map(int, e)) for e in sg["cells"]]
    n_sg = int(sg.get("dim", nodes.shape[1]))
    x_o = np.asarray(r["points"], float)[:, 3 - n_sg:]      # the writer puts the SG coordinates last
    s_o = np.asarray(r["stress"], float)
    el = np.asarray(r["element"], int)
    corner = {(2, 3): 3, (2, 6): 3, (2, 4): 4, (2, 8): 4, (2, 9): 4, (3, 4): 4, (3, 10): 4, (3, 8): 8, (3, 20): 8}
    vtype = {3: "triangle", 4: "quad" if n_sg == 2 else "tetra", 8: "hexahedron"}
    order = np.argsort(el, kind="stable")
    starts = np.searchsorted(el[order], np.arange(len(cells) + 1))
    n_q = np.diff(starts)
    groups = {}
    for e, cell in enumerate(cells):
        groups.setdefault((corner[(n_sg, len(cell))], int(n_q[e])), []).append(e)
    pts, vals, blocks, off = [], [], [], 0
    for (nc, nq), es in groups.items():
        es = np.array(es)
        cc = np.array([cells[e][:nc] for e in es])                  # (G, nc) corner nodes
        xc = nodes[cc][:, :, :n_sg]                                  # (G, nc, d)
        xm = xc.mean(1, keepdims=True)
        q = order[starts[es][:, None] + np.arange(nq)[None, :]]      # (G, nq) Gauss points of each element
        A = np.concatenate([np.ones((len(es), nq, 1)), x_o[q] - xm], axis=2)
        coef = np.linalg.pinv(A) @ s_o[q]                            # least squares per element, (G, 1+d, 6)
        val = np.concatenate([np.ones((len(es), nc, 1)), xc - xm], axis=2) @ coef
        pts.append(nodes[cc].reshape(-1, nodes.shape[1]))
        vals.append(val.reshape(-1, 6))
        blocks.append((vtype[nc], off + np.arange(len(es) * nc).reshape(-1, nc)))
        off += len(es) * nc
    vals = np.concatenate(vals)
    p = np.concatenate(pts)
    p = p[:, :3] if p.shape[1] >= 3 else np.hstack([p, np.zeros((len(p), 3 - p.shape[1]))])
    meshio.write(path, meshio.Mesh(p, blocks, point_data={"s%s" % COMP[k]: vals[:, k] for k in comp_idx}))
    return path


def pv_render(vtu, field, png, view="flat"):
    cmd = [PVPYTHON, os.path.join(HERE, "render_vtu.py"), vtu, field, png, view]
    e = dict(os.environ)
    e["LD_LIBRARY_PATH"] = PV_LIB + os.pathsep + e.get("LD_LIBRARY_PATH", "")
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, env=e)
    return p.returncode == 0 and os.path.exists(png), (p.stdout + p.stderr)[-2000:]


def layup_plot(r, png):
    """1D SG: the stress at the integration points through the thickness, one curve per component."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.asarray(r["points"], float)[:, 2]           # the writer puts the thickness coordinate last
    s = np.asarray(r["stress"], float)
    o = np.argsort(x)
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.5), sharey=True)
    cols = plt.cm.rainbow(np.linspace(0, 1, 6))
    for k, ax in enumerate(axs.ravel()):
        ax.plot(s[o, k], x[o], ".", color=cols[k], ms=5)
        ax.set_xlabel("s%s" % COMP[k])
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 3))
    for ax in axs[:, 0]:
        ax.set_ylabel("x3")
    fig.tight_layout()
    fig.savefig(png, dpi=110, bbox_inches="tight")
    plt.close(fig)


def shell_plot(path, comp, png):
    """msg: shell SG of line elements: one stress at the through-thickness points of every wall, in the mesh axes of
    the yaml. In: <base>_<case>_gauss.vtu, component index (0..5 in the order of COMP), output picture."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import meshio
    m = meshio.read(path)
    x = np.asarray(m.points, float)
    s = np.asarray(m.point_data["stress"], float)[:, comp]
    a, b = [k for k in range(3) if np.ptp(x[:, k]) > 0][:2]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sc = ax.scatter(x[:, a], x[:, b], c=s, s=3, cmap="rainbow", linewidths=0)
    ax.set_aspect("equal")
    ax.set_xlabel("x%d" % (a + 1))
    ax.set_ylabel("x%d" % (b + 1))
    cb = fig.colorbar(sc, ax=ax, shrink=0.85)
    cb.formatter.set_powerlimits((-2, 3))
    cb.update_ticks()
    fig.savefig(png, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ================================================================ one case
SECOND = ("The time is that of a second call in one Python session (`opensg.run`): the first call of a session "
          "loads and compiles the JAX kernels.")
MARK = "@@ second call @@"


def run_session(run, yaml_name, mode=None):
    """In: run folder, yaml file name, None or "D". Out: (first screen, second screen, return code): opensg.run called
    twice in one Python session, so the second call shows the time without loading and compiling the JAX kernels."""
    code = ("import sys\nfrom opensg.sg_main import run\nm = %r\nrun(%r, mode=m)\nprint(%r, flush=True)\n"
            "run(%r, mode=m)\n" % (mode or "H", yaml_name, MARK, yaml_name))
    p = subprocess.run([sys.executable, "-c", code], cwd=run, capture_output=True, text=True, env=env())
    first, _, second = p.stdout.partition(MARK + "\n")
    if p.returncode and p.stderr:
        second += "\n" + p.stderr
    return first, second, p.returncode


DATA = CASE_DIR
DATA_URL = "https://github.com/wenbinyugroup/OpenSG/tree/main/tests/data/tutorials/%s"



def reference_files(c):
    """Reference result files of one tutorial: the ref path of the case, else the benchmark files of its manifest.

    Parameters
    ----------
    c : dict
        One entry of CASES.

    Returns
    -------
    list of str
        Existing file paths.
    """
    ref = c.get("ref")
    if ref is not None:
        paths = [ref["path"]]
    elif c["src"][0] == "test":
        m = manifest_case(c["src"][1], c["src"][2])
        paths = [os.path.join(m["root"], b.get("k") or b.get("file")) for b in m["benchmark"]]
    else:
        paths = []
    return [p for p in paths if p and os.path.exists(p)]


def keep_inputs(cid, run):
    """Copy the yaml and the load file of one tutorial run into tests/data/tutorials/<id>/.

    Parameters
    ----------
    cid : str
        Tutorial id.
    run : str
        Run folder of the tutorial.

    Returns
    -------
    list of str
        File names copied.
    """
    out = os.path.join(DATA, cid)
    os.makedirs(out, exist_ok=True)
    names = [n for n in (cid + ".yaml", cid + "_loads.txt") if os.path.exists(os.path.join(run, n))]
    for n in names:
        shutil.copy(os.path.join(run, n), os.path.join(out, n))
    for p in reference_files(BY_ID[cid]):
        q = os.path.join(out, os.path.basename(p))
        if not (os.path.exists(q) and os.path.samefile(p, q)):
            shutil.copy(p, q)
        names.append(os.path.basename(p))
    return names


def run_case(cid):
    from opensg.sg_homo import msg_homo
    from opensg.sg_utilities import read_sg
    c = BY_ID[cid]
    gen = os.path.join(GEN, cid)
    run = os.path.join(RUNS, cid)
    for d in (gen, run):
        os.makedirs(d, exist_ok=True)
    for f in os.listdir(run):                   # files of an earlier run of this case
        if os.path.isfile(os.path.join(run, f)):
            os.remove(os.path.join(run, f))
    yaml_name = cid + ".yaml"
    text = source_text(c, run).rstrip("\n") + "\n" + "".join(s + "\n" for s in c.get("add", []))
    res = dict(id=cid)
    dh = c.get("dehom")
    if dh:
        loads = cid + "_loads.txt"
        if os.path.exists(os.path.join(CASE_DIR, cid, loads)) and not dh.get("rows"):
            shutil.copy(os.path.join(CASE_DIR, cid, loads), os.path.join(run, loads))
        else:
            with open(os.path.join(run, loads), "w") as f:
                f.write("".join("  ".join("%.11e" % v for v in row) + "\n" for row in dh["rows"]))
        text += "dehom: {kind: %s, loads: %s, vtu: true}\n" % (dh["kind"], loads)
        res["loads"] = loads
        res["loads_text"] = open(os.path.join(run, loads)).read()
    with open(os.path.join(run, yaml_name), "w") as f:
        f.write(text)
    res["yaml_short"] = short_yaml(os.path.join(run, yaml_name))
    # ---- the commands, exactly as a user runs them
    first, res["screen"], rc = run_session(run, yaml_name)              # the page shows the second call
    res["time_first_s"] = screen_time(first)
    res["returncode"] = rc
    out_path = os.path.join(run, cid + ".out")
    res["out_text"] = open(out_path).read() if os.path.exists(out_path) else None
    if dh:
        first_d, res["screen_d"], res["returncode_d"] = run_session(run, yaml_name, "D")
        res["time_first_d_s"] = screen_time(first_d)
    # ---- SG picture
    sg = read_sg(os.path.join(run, yaml_name))
    hdr = sg["header"]
    n_model = int(hdr["n_model"])
    res["model"] = MODEL[(n_model, 0 if n_model == 3 else int(hdr.get("refined", 0)))]
    nodes = np.asarray(sg["nodes"])
    surface = sg["msg"] == "shell" and c.get("surface", False)
    n_sg = 3 if surface else (2 if sg["msg"] == "shell" else int(sg.get("dim", nodes.shape[1])))
    dim_e = 2 if surface else (1 if sg["msg"] == "shell" else n_sg)          # dimension of one element
    res["element"] = ", ".join(("shell " if sg["msg"] == "shell" else "") + ELEMENT.get((dim_e, n), "%d-node" % n)
                               for n in sorted(set(len(e) for e in sg["cells"])))
    res["shell"] = sg["msg"] == "shell"
    res["n_elements"] = len(sg["cells"])
    res["n_nodes"] = int(nodes.shape[0])
    res["dofs"] = int(nodes.shape[0]) * (6 if sg["msg"] == "shell" else 3)
    res["n_sg"] = n_sg
    try:
        arrows = sg_picture(sg, c, os.path.join(gen, "sg.png"))
        res["sg_png"], res["frames_drawn"] = "sg.png", bool(arrows)
    except Exception as e:                      # the page says the picture is missing
        res["sg_png_error"] = repr(e)
    # ---- the constitutive law in memory and its comparison
    r = msg_homo(os.path.join(run, yaml_name))
    if r.get("const_law") is None:              # conduction only: one temperature dof per node
        res["model"], res["dofs"] = "heat conduction", res["n_nodes"]
    res["comparison"] = references(c, r)
    if r.get("const_law") is not None:
        res["const_law"] = np.asarray(r["const_law"], float).tolist()
    if c.get("bounds"):
        import homo_check
        res["bounds"] = {}
        for side, (face, kfile, x1) in c["bounds"].items():
            t0 = time.perf_counter()
            law = np.asarray(msg_homo(os.path.join(CASE_DIR, cid, face))["const_law"], float)
            b = dict(face=face, x1=x1, opensg=law.tolist(), time_s=time.perf_counter() - t0)
            kp = os.path.join(CASE_DIR, cid, kfile)
            if os.path.exists(kp):
                K = homo_check.parse_k(kp)
                b["vabs"] = np.asarray(K[next(k for k in K if k.startswith(K_TIMO))], float).tolist()
                b["vabs_file"] = kfile
            res["bounds"][side] = b
    # ---- solvers: first call (compile included unless cached) and a second call
    res["solvers"] = []
    for s in c.get("solvers", []):
        sol_dir = os.path.join(run, "solvers")
        os.makedirs(sol_dir, exist_ok=True)
        yp = os.path.join(sol_dir, "%s_%s.yaml" % (cid, s))
        with open(yp, "w") as f:
            f.write(set_solver(text, s))
        row = dict(solver=s)
        try:
            t0 = time.perf_counter()
            msg_homo(yp)
            row["first_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            msg_homo(yp)
            row["second_s"] = time.perf_counter() - t0
        except Exception as e:
            row["refused"] = str(e).splitlines()[0][:300]
        res["solvers"].append(row)
    # ---- dehomogenization: stress plots from the integration-point file the command wrote, local fields
    if dh:
        n_cases = len([ln for ln in res["loads_text"].splitlines() if ln.strip() and not ln.startswith("#")])
        res["n_load_cases"] = n_cases
        k = str(dh.get("plot", n_cases))
        gauss = os.path.join(run, "%s_%s_gauss.vtu" % (cid, k))
        res["contours"] = []
        for f in os.listdir(gen):               # stress plots of an earlier run of this case
            if re.match(r"^(s\d\d|stress)_\w+\.png$", f):
                os.remove(os.path.join(gen, f))
        if res["shell"]:
            for j in range(6):
                png = "s%s_%s.png" % (COMP[j], k)
                shell_plot(gauss, j, os.path.join(gen, png))
                res["contours"].append(dict(png=png, field="s%s" % COMP[j], case=k, shell=True))
        elif n_sg == 1:
            layup_plot(gauss_field(gauss, len(sg["cells"])), os.path.join(gen, "stress_%s.png" % k))
            res["contours"].append(dict(png="stress_%s.png" % k, field="all six stresses", case=k))
        else:
            vtu = os.path.join(run, "%s_%s_exploded.vtu" % (cid, k))
            exploded_vtu(gauss_field(gauss, len(sg["cells"])), sg, list(range(6)), vtu)
            jobs = [(j, "s%s_%s.png" % (COMP[j], k)) for j in range(6)]
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(3) as ex:
                done = list(ex.map(lambda jp: pv_render(vtu, "s%s" % COMP[jp[0]], os.path.join(gen, jp[1]),
                                                        "flat" if n_sg == 2 else "iso"), jobs))
            for (j, png), (ok, log) in zip(jobs, done):
                res["contours"].append(dict(png=png if ok else None, field="s%s" % COMP[j], case=k,
                                            log=None if ok else log))
        if dh.get("sc"):
            try:
                import sc_check
                loc = sc_check.compare_case(dh["sc"])
                res["local_swiftcomp"] = {str(int(lc[2:])): dict(strain=v["strain_err"], stress=v["stress_err"])
                                          for lc, v in loc.items() if int(lc[2:]) <= n_cases}
            except Exception as e:
                res["local_swiftcomp_error"] = repr(e)[:300]
    res["inputs"] = keep_inputs(cid, run)
    with open(os.path.join(gen, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("%s done: rc %d, comparison %s" % (cid, rc, [x.get("max_pct") for x in res["comparison"]]))


# ================================================================ pages
def _src(text):
    lines = text.split("\n")
    return [ln + "\n" for ln in lines[:-1]] + [lines[-1]]


class NB:
    def __init__(self):
        self.cells, self.n = [], 0

    def md(self, text):
        self.cells.append(dict(cell_type="markdown", id="c%02d" % len(self.cells), metadata={}, source=_src(text)))

    def code(self, src, out=None):
        self.n += 1
        outs = [] if out is None else [dict(output_type="stream", name="stdout", text=_src(out))]
        self.cells.append(dict(cell_type="code", id="c%02d" % len(self.cells), metadata={}, execution_count=self.n,
                               source=_src(src), outputs=outs))

    def save(self, path):
        nb = dict(cells=self.cells, nbformat=4, nbformat_minor=5,
                  metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                                language_info=dict(name="python", pygments_lexer="ipython3")))
        with open(path, "w") as f:
            json.dump(nb, f, indent=1)



SMALL = 1e-3      # entries below SMALL x the largest reference entry: value listed, percent difference not compared


def shown(cm):
    """Rows of one comparison as the page lists them, and the largest percent difference of the compared rows.

    Parameters
    ----------
    cm : dict
        One comparison of result.json (rows [entry, OpenSG, reference, percent]).

    Returns
    -------
    rows : list of [str, float, float, float or None]
        Percent None for an entry below SMALL x the largest |reference|.
    max_pct : float
    n_dash : int
        Number of entries with a dash.
    """
    big = max(abs(r[2]) for r in cm["rows"])
    rows = [[r[0], r[1], r[2], r[3] if abs(r[2]) >= SMALL * big else None] for r in cm["rows"]]
    pcts = [r[3] for r in rows if r[3] is not None]
    return rows, max(pcts), len(rows) - len(pcts)

def fmt_t(v):
    return "-" if v is None else ("%.2f" % v if v >= 0.1 else "%.3f" % v)


def console(cmd, screen):
    return "```console\n$ %s\n%s\n```" % (cmd, (screen or "").rstrip("\n"))


def ref_name(res):
    return REF_NAME[res["comparison"][0]["kind"]] if res["comparison"] else "the reference"


KIT = os.path.join(SC_BENCH, "tutorial_timing")      # timing kit of the reference codes, run by the user
KIT_RUN = {"airfoil_section": ("vabs", "vabs", "iea_s10_coarse.sg")}   # tutorial: (tool folder, name in timing.txt, deck)
KIT_SKIP = {"tapered_segment"}                       # its SwiftComp run is a different model, kept out of the page


def kit_time(cid):
    """Seconds of the reference run of one tutorial in the timing kit (the last run listed), or None.

    Parameters
    ----------
    cid : str
        Tutorial id.

    Returns
    -------
    float or None
    """
    import datetime
    ref = BY_ID[cid].get("ref") or {}
    if ref.get("kind") == "fenicsx":                 # the OpenSG FEniCSx table states its solve time
        m = re.search(r"solve time ([0-9.]+) s", open(ref["path"]).read())
        return float(m.group(1)) if m else None
    if cid in KIT_SKIP:
        return None
    tool, name, deck = KIT_RUN.get(cid, ("swiftcomp", cid, None))
    p = os.path.join(KIT, tool, "timing.txt")
    if not os.path.exists(p):
        return None
    t = None
    for line in open(p, errors="replace"):
        w = line.split()
        if len(w) == 8 and w[0] == name and (deck is None or w[1] == deck):
            a, b = (datetime.datetime.strptime("%s %s" % (w[k], w[k + 1][:11]), "%m/%d/%Y %H:%M:%S.%f")
                    for k in (3, 6))
            t = (b - a).total_seconds()
    return t


def ref_time(res):
    t = next((x["ref_s"] for x in res["comparison"] if x.get("ref_s") is not None), None)
    return t if t is not None else kit_time(res["id"])


def solver_table(res):
    s = "Time of each solver (%s):\n\n| solver | first call (s) | second call (s) |\n|---|---|---|\n" % TIMING
    for row in res["solvers"]:
        if "refused" in row:
            s += "| %s | refused | %s |\n" % (SOLVER_NAME.get(row["solver"], row["solver"]), row["refused"].replace("|", "/"))
        else:
            s += "| %s | %s | %s |\n" % (SOLVER_NAME.get(row["solver"], row["solver"]), fmt_t(row["first_s"]), fmt_t(row["second_s"]))
    if ref_time(res) is not None:
        s += "| %s | %s | |\n" % (ref_name(res), fmt_t(ref_time(res)))
    return s


def comparison_text(res):
    s = ""
    for cm in res["comparison"]:
        what = {"const_law": "constitutive law", "cte_eff": "effective coefficients of thermal expansion",
                "k_eff": "effective thermal conductivity"}.get(cm["key"], cm["key"])
        rows, max_pct, n_dash = shown(cm)
        s += ("The %s against %s (`%s`), the unique entries. The largest difference is %.2e %%.\n\n"
              % (what, REF_NAME[cm["kind"]], cm["label"], max_pct))
        s += "| entry | OpenSG | reference | % difference |\n|---|---|---|---|\n"
        s += "".join("| %s | %.8e | %.8e | %s |\n" % (r[0], r[1], r[2], "-" if r[3] is None else "%.2e" % r[3])
                     for r in rows)
        if n_dash:
            s += ("\nA dash marks the %d coupling entries below 1/1000 of the largest entry: they are orders of "
                  "magnitude smaller than the major entries of the law, so their percent difference is not "
                  "compared.\n" % n_dash)
        if cm["n_small"]:
            s += "\nThe other %d entries are below 1e-6 of the largest reference entry.\n" % cm["n_small"]
        s += "\n"
    t = ref_time(res)
    if t is not None:
        s += "OpenSG time: **%s s**. %s time: %.2f s.\n\n" % (fmt_t(screen_time(res["screen"])), ref_name(res), t)
    loc = res.get("local_swiftcomp")
    if loc:
        s += ("Local fields against the SwiftComp local analysis, max |OpenSG - SwiftComp| / max |SwiftComp| over "
              "the SG:\n\n| load case | strain | stress |\n|---|---|---|\n")
        s += "".join("| %s | %.1e | %.1e |\n" % (lc, v["strain"], v["stress"])
                     for lc, v in sorted(loc.items(), key=lambda x: int(x[0])))
    return s


def mesh_line(res):
    """In: stored result. Out: the mesh in one line: element count and type, node count."""
    return "Mesh: {:,} {} elements, {:,} nodes.".format(res["n_elements"], res["element"], res["n_nodes"])



def bounds_text(res):
    """Markdown of the end faces of a tapered segment: the OpenSG law of the left end, of the right end and of the
    tapered segment side by side, every unique term.

    Parameters
    ----------
    res : dict
        result.json of the tutorial, with "bounds".

    Returns
    -------
    str
    """
    L, R = res["bounds"]["left"], res["bounds"]["right"]
    s = ("The two end faces of the segment are 2D SGs of their own, in the data folder (`%s`, `%s`). OpenSG solves "
         "each of them before the segment (%.2f s and %.2f s). For a cross section OpenSG gives the VABS result (see "
         "the airfoil section tutorial), and on these two faces it agrees with OpenSG FEniCSx to 5e-4 %%.\n\n"
         "The Timoshenko law of the left end (x3 = %.3f m), the right end (x3 = %.3f m) and the tapered segment, every "
         "unique term. Between: whether the segment term lies between the two end terms.\n\n"
         "| entry | left end | right end | tapered segment | between |\n|---|---|---|---|---|\n"
         % (L["face"], R["face"], L["time_s"], R["time_s"], L["x1"], R["x1"]))
    vl, vr, seg = np.asarray(L["opensg"]), np.asarray(R["opensg"]), np.asarray(res["const_law"])
    big = max(np.abs(vl).max(), np.abs(vr).max())
    for i in range(6):
        for j in range(i, 6):
            lo, hi = sorted((vl[i, j], vr[i, j]))
            small = max(abs(vl[i, j]), abs(vr[i, j])) < SMALL * big
            s += "| C%d%d | %.6e | %.6e | %.6e | %s |\n" % (i + 1, j + 1, vl[i, j], vr[i, j], seg[i, j],
                                                           "-" if small else ("yes" if lo <= seg[i, j] <= hi else "no"))
    s += ("\nA dash marks the coupling entries below 1/1000 of the largest entry, orders of magnitude smaller than the "
          "major entries.\n")
    return s


def page(res, c):
    nb = NB()
    g = "_generated/%s" % c["id"]
    nb.md("# %s\n\n%s" % (c["title"], c["text"]))
    files = res.get("inputs") or [c["id"] + ".yaml"]
    nb.md("## 1. Input\n\n%s The input files of this tutorial are in the repository, folder [`tests/data/tutorials/%s`]"
          "(%s): %s. The reference result to compare the output with is in the same folder. The SG yaml, shortened.\n\n```yaml\n%s\n```"
          % (mesh_line(res), c["id"], DATA_URL % c["id"], ", ".join("`%s`" % n for n in files),
             plain_yaml(res["yaml_short"])))
    if res.get("sg_png"):
        nb.md("The SG as solved: the mesh of the yaml, coloured by %s.%s\n\n![SG](%s/sg.png)"
              % ("layup" if res.get("shell") else "material",
                 " Black arrows: the in-plane material axis of each element frame (one element in several)."
                 if res.get("frames_drawn") else "", g))
    nb.md("## 2. Command\n\n" + console("opensg %s.yaml" % c["id"], res["screen"]) + "\n\n" + SECOND)
    nb.md("## 3. Output\n\nThe .out file the run writes.")
    nb.code("print(open(\"%s.out\").read())" % c["id"], res["out_text"] or "(no .out written)")
    n = 4
    dh = c.get("dehom")
    if dh:
        nb.md("## 4. Dehomogenization\n\nThe dehom block of the yaml names the kind of the loads and the load file: "
              "`dehom: {kind: %s, loads: %s, vtu: true}`. The load file holds one row per load case, the values in "
              "the order %s. Load cases are numbered by row.\n\n```text\n%s\n```\n\n%s"
              % (dh["kind"], res["loads"], dh["columns"], res["loads_text"].rstrip("\n"),
                 console("opensg %s.yaml D" % c["id"], res["screen_d"]) + "\n\n" + SECOND))
        case = res["contours"][0]["case"] if res.get("contours") else "-"
        nb.md("The run writes `%s_dehom.txt` and, with `vtu: true`, one pair of VTU files per load case. The plots "
              "below are made from the integration-point file of %s: all six stresses, %s." % (
                  c["id"], dh.get("plot_text", "load case %s" % case),
                  "s11 s22 s33 s23 s13 s12, in the axes of the SG" if not res.get("shell") else
                  "s11 s22 s33 s23 s13 s12, in the mesh axes of the yaml, at the points through the thickness of "
                  "every wall"))
        for ct in res.get("contours", []):
            if ct["png"]:
                if ct["field"].startswith("all"):
                    what = ("The six stresses s11 s22 s33 s23 s13 s12 at the integration points through the "
                            "thickness, load case %s, one panel per stress" % ct["case"])
                elif ct.get("shell"):
                    what = ("Stress %s under load case %s at the points through the thickness of every wall"
                            % (ct["field"], ct["case"]))
                else:
                    what = ("Stress %s under load case %s, each element fitted linearly through its integration "
                            "points (no averaging across elements)" % (ct["field"], ct["case"]))
                nb.md("%s.\n\n![%s](%s/%s)" % (what, ct["field"], g, ct["png"]))
        n = 5
    nb.md("## %d. Comparison with %s\n\n" % (n, ref_name(res)) + comparison_text(res)
          + ("\n" + solver_table(res) if res["solvers"] else ""))
    if res.get("bounds"):
        nb.md("## %d. End faces\n\n" % (n + 1) + bounds_text(res))
    return nb


def script(res, c):
    s = ('"""%s: the tutorial as a plain script. Run it in a folder holding %s.yaml%s."""\nimport subprocess\n\n'
         "subprocess.run([\"opensg\", \"%s.yaml\"], check=True)\nprint(open(\"%s.out\").read())\n"
         % (c["title"], c["id"], " and %s" % res["loads"] if res.get("loads") else "", c["id"], c["id"]))
    if c.get("dehom"):
        s += "subprocess.run([\"opensg\", \"%s.yaml\", \"D\"], check=True)\n" % c["id"]
    return s


def solver_page(res, c):
    nb = NB()
    nb.md("# %s\n\n%s\n\nThe solver is chosen in the yaml with one line, for example `solver: cg_amg`. Without the "
          "line OpenSG uses `auto`: the direct solver up to 1.2 million dofs, cg_amg above." % (c["title"], c["text"]))
    nb.md("%s\n\n```yaml\n%s\n```" % (mesh_line(res), plain_yaml(res["yaml_short"])))
    nb.md("The run with the default solver:\n\n" + console("opensg %s.yaml" % c["id"], res["screen"]) + "\n\n" + SECOND)
    nb.md("Each solver on a copy of the yaml with the line `solver: <name>`, timed in Python. The first call includes "
          "the JAX compilation unless the compile cache holds it, the second call is the steady time.")
    code = ("import time\nfrom opensg.sg_homo import msg_homo\n\n"
            "for s in [\"direct\", \"superlu\", \"cg_cheb\", \"cg_amg\"]:\n"
            "    path = \"%s_%%s.yaml\" %% s          # the yaml with the line solver: s\n"
            "    t0 = time.perf_counter()\n    r = msg_homo(path)\n    t1 = time.perf_counter() - t0\n"
            "    t0 = time.perf_counter()\n    r = msg_homo(path)\n    t2 = time.perf_counter() - t0\n"
            "    print(s, round(t1, 2), round(t2, 2))" % c["id"])
    out = "".join("%s %s\n" % (row["solver"], "refused: " + row["refused"] if "refused" in row else
                               "%.2f %.2f" % (row["first_s"], row["second_s"])) for row in res["solvers"])
    nb.code(code, out)
    nb.md(solver_table(res) + "\n" + comparison_text(res))
    return nb


def move_stale(ids):
    """Moves the notebooks, scripts and _generated folders of pages that are no longer in CASES to MOVED."""
    moved = []
    for f in sorted(os.listdir(TUT)):
        stem, ext = os.path.splitext(f)
        if ext in (".ipynb", ".py") and stem not in ids:
            os.makedirs(MOVED, exist_ok=True)
            shutil.move(os.path.join(TUT, f), os.path.join(MOVED, f))
            moved.append(f)
    if os.path.isdir(GEN):
        for d in sorted(os.listdir(GEN)):
            if os.path.isdir(os.path.join(GEN, d)) and d not in ids:
                os.makedirs(os.path.join(MOVED, "_generated"), exist_ok=True)
                shutil.move(os.path.join(GEN, d), os.path.join(MOVED, "_generated", d))
                moved.append("_generated/" + d)
    return moved


def tree_pages():
    """Writes msg_solid.md, msg_shell.md and one page per group of CASES."""
    for name, text, groups in TREE_PAGES:
        groups = [(g, t) for g, t in groups if any(c["group"] == g for c in CASES) or g in EXTRA]
        with open(os.path.join(TUT, name + ".md"), "w") as f:
            f.write("# %s\n\n%s\n\n```{toctree}\n:maxdepth: 1\n\n%s```\n"
                    % (name, text, "".join(g + "\n" for g, _ in groups)))
        for g, title in groups:
            with open(os.path.join(TUT, g + ".md"), "w") as f:
                f.write("# %s\n\n```{toctree}\n:maxdepth: 1\n\n%s```\n"
                        % (title, "".join(c["id"] + "\n" for c in CASES if c["group"] == g)
                           + "".join(x + "\n" for x in EXTRA.get(g, []))))


def pages():
    os.makedirs(TUT, exist_ok=True)
    allres = []
    for c in CASES:
        p = os.path.join(GEN, c["id"], "result.json")
        if not os.path.exists(p):
            print("missing", c["id"])
            continue
        res = json.load(open(p))
        nb = solver_page(res, c) if c.get("solver_page") else page(res, c)
        nb.save(os.path.join(TUT, c["id"] + ".ipynb"))
        with open(os.path.join(TUT, c["id"] + ".py"), "w") as f:
            f.write(script(res, c))
        allres.append((c, res))
    print("moved:", move_stale({c["id"] for c in CASES} | {x for v in EXTRA.values() for x in v}))
    tree_pages()
    with open(os.path.join(TUT, "index.md"), "w") as f:
        f.write(INDEX)
    comp = ("# Time Compare with Benchmark\n\nOne line per tutorial. Largest difference: the largest 100 "
            "|OpenSG - reference| / |reference| over the unique entries with |reference| >= max|reference| / 1000. "
            "OpenSG time: the time the opensg command prints, second call in one Python session. Reference time: start to end of the SwiftComp or VABS run in the "
            "timing kit, run on a Windows desktop computer, not the server OpenSG ran on (%s).\n\n| tutorial | element | elements | dofs | reference | largest %% "
            "difference | OpenSG time (s) | reference time (s) |\n|---|---|---|---|---|---|---|---|\n" % TIMING)
    for c, res in allres:
        pct = max((shown(x)[1] for x in res["comparison"]), default=None)
        comp += "| [%s](%s.ipynb) | %s | %d | %d | %s | %s | %s | %s |\n" % (
            c["title"], c["id"], res["element"], res["n_elements"], res["dofs"], ref_name(res),
            "%.1e" % pct if pct is not None else "-", "**%s**" % fmt_t(screen_time(res["screen"])), fmt_t(ref_time(res)))
    with open(os.path.join(TUT, "comparison.md"), "w") as f:
        f.write(comp)
    print("pages:", len(allres))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--case"]:
        for cid in a[1:]:
            run_case(cid)
    elif a[:1] == ["--pages"]:
        pages()
    else:
        print("\n".join(c["id"] for c in CASES))
