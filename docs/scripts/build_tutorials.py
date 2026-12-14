"""build_tutorials.py -- the OpenSG tutorials, generated from the test cases of tests/solid, tests/shell and the
SwiftComp local cases of tests/swiftcomp.

Two steps, both on MSG with the 64-bit OpenSG environment:
  python build_tutorials.py --case <id>   runs one case: the opensg command on a copy of the test yaml (and its load
                                          table when the case has dehomogenization), the VTU files, the SG picture,
                                          the contour plots (pvpython), the comparison with the SwiftComp .sc.k and
                                          the time of each solver. Writes docs/tutorials/_generated/<case>/.
  python build_tutorials.py --pages       writes one notebook (.ipynb, outputs stored) and one plain script (.py) per
                                          case, tutorials/index.md and tutorials/comparison.md from the stored results.
  python build_tutorials.py --list        prints the case ids.

case:     one entry of CASES (id, case, tree, dehom, solvers, title, text)
RUNS:     folder of the runs (the yaml copies and every file the opensg command writes), env OPENSG_TUTORIAL_RUNS
PVPYTHON: ParaView pvpython used for the contour plots, env OPENSG_PVPYTHON
"""
import struct
assert struct.calcsize("P") == 8

import jax
jax.config.update("jax_enable_x64", True)

import base64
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
RUNS = os.environ.get("OPENSG_TUTORIAL_RUNS", os.path.join(TREE, "..", "DOC2", "runs"))
SC_BENCH = os.path.join(TREE, "..", "..", "swiftcomp_benchmark")
PVPYTHON = os.environ.get("OPENSG_PVPYTHON", "/home/msg/a/bagla0/opt/paraview/bin/pvpython")
PV_LIB = "/home/msg/a/bagla0/opt/paraview_extra_lib"
UNDER_LOAD = "under load, to be rerun quietly before release"
ALL_SOLVERS = ["direct", "superlu", "cg_cheb", "cg_amg"]
sys.path.insert(0, TESTS)
sys.path.insert(0, os.path.join(TESTS, "swiftcomp"))

CASES = [
    dict(id="01_general_beam_sandwich", case="beam_rhc_tri3_r1", tree="solid", dehom=True,
         title="A full case: Timoshenko beam of a sandwich section, homogenization and dehomogenization",
         text="The general example. A 2-D SG of a sandwich beam section (6640 three-node triangles): two face "
              "laminates given as anisotropic 6x6 laws and a re-entrant honeycomb core, homogenized to the "
              "Timoshenko beam law, "
              "then dehomogenized under seven load cases (six unit strains and one combined force case). The page "
              "walks through every input, every file the run writes and the stress plots."),
    dict(id="02_beam_classical", case="beam_prism_quad4_r0", tree="solid", dehom=True,
         title="Euler-Bernoulli beam from a 2-D SG",
         text="A prismatic isotropic beam section of 8 four-node quadrilaterals, refined: 0, homogenized to the "
              "classical (Euler-Bernoulli) 4x4 beam law, then dehomogenized under five load cases."),
    dict(id="03_beam_timoshenko_quad9", case="beam_isorect_quad9_r1", tree="solid", dehom=True,
         title="Timoshenko beam from a 2-D SG of nine-node quadrilaterals",
         text="The isotropic 1 x 2 rectangle of the VABS example isorect, 2 nine-node quadrilaterals, refined: 1, "
              "homogenized to the Timoshenko 6x6 beam law and dehomogenized under seven load cases."),
    dict(id="04_plate_classical_layup", case="plate_layup_line5_r0", tree="solid", dehom=True,
         title="Classical plate from a 1-D layup SG",
         text="A 9-ply laminate given as a 1-D SG (one five-node line element per ply), refined: 0, homogenized to "
              "the classical plate law (A, B, D) and dehomogenized under seven load cases."),
    dict(id="05_plate_refined_layup", case="plate_layup_line5_r1", tree="solid", dehom=False,
         title="Reissner-Mindlin plate from a 1-D layup SG",
         text="The same 9-ply laminate, refined: 1: the classical plate law and the transverse shear stiffness G "
              "of the Reissner-Mindlin plate."),
    dict(id="06_plate_classical_2d", case="plate_rhc_tri3_r0", tree="solid", dehom=True,
         title="Classical plate from a 2-D SG",
         text="A sandwich plate SG of 6640 three-node triangles with three layers, refined: 0, homogenized to the "
              "classical plate law and dehomogenized under seven load cases."),
    dict(id="07_plate_refined_3d", case="plate_cube_tet10_r1", tree="solid", dehom=False,
         title="Reissner-Mindlin plate from a 3-D SG",
         text="A 3-D plate SG of 48 ten-node tetrahedra, refined: 1, homogenized to the Reissner-Mindlin plate law."),
    dict(id="08_solid_3d", case="solid_cube_bilayer_tet10", tree="solid", dehom=True,
         title="3-D solid law from a 3-D SG",
         text="A cube of two materials, 48 ten-node tetrahedra, periodic along the three axes, homogenized to the "
              "6x6 law of a 3-D solid and dehomogenized under seven load cases."),
    dict(id="09_solid_element_frames", case="solid_udcomp_frames_tri3", tree="solid", dehom=True,
         title="Element frames: a unidirectional composite with turned material axes",
         text="A 2-D SG of a unidirectional composite, 1536 three-node triangles. Every element carries its "
              "material frame in the orientation block (9 numbers: e1, e2, e3 in the SG axes). Here every row is "
              "[0 0 1, 1 0 0, 0 1 0]: the fiber axis e1 lies along x3, normal to the SG plane. The SG is "
              "homogenized to the 3-D solid law and dehomogenized under seven load cases. Tutorial 01 shows frames "
              "that change from element to element."),
    dict(id="10_thermal_cte", case="thermal_solid_two_phase_hex8", tree="solid", dehom=False,
         title="Thermal expansion: the effective CTE of a two-phase 3-D SG",
         text="A two-phase 3-D SG of eight-node hexahedra with a CTE given for each material: the 3-D solid law "
              "and the effective coefficients of thermal expansion."),
    dict(id="11_conduction", case="cond_two_phase_tet10", tree="solid", dehom=False,
         title="Heat conduction: the effective thermal conductivity",
         text="A two-phase 3-D SG of ten-node tetrahedra with a conductivity for each material: the effective "
              "3x3 thermal conductivity."),
    dict(id="12_void", case="plate_void_quad4_2d", tree="solid", dehom=False,
         title="An SG with a void",
         text="A plate SG of four-node quadrilaterals where part of the SG holds no material: the classical plate "
              "law with the void left out of the mesh, the SG measure taken from the SG extent."),
    dict(id="13_shell_line", case="line_laminate_square", tree="shell", dehom=False,
         title="Shell line elements: 3-D solid law of a laminate square SG",
         text="A periodic 2-D SG made of shell line elements (laminate walls with 15-degree plies) homogenized to "
              "the 3-D solid 6x6 law. SwiftComp has no shell elements: the page compares with the stored OpenSG "
              "reference of the test."),
    dict(id="14_shell_surface", case="surface_schwarz_p", tree="shell", dehom=False, solvers=["direct", "cg_amg"],
         title="Shell surface elements: 3-D solid law of a Schwarz P lattice",
         text="A Schwarz P minimal surface made of shell surface elements, periodic along the three axes, "
              "homogenized to the 3-D solid 6x6 law. SwiftComp has no shell elements: the page compares with the "
              "stored OpenSG reference of the test."),
    dict(id="15_tapered_segment", case="seg_taper_bar_urc_segment12", tree="solid", dehom=False,
         solvers=["direct", "cg_amg"],
         title="A tapered blade segment (BAR-URC segment 12)",
         text="A 3-D SG of a tapered segment of the BAR-URC blade, not periodic along the span: the two end faces "
              "are solved as 2-D SGs and their solutions are applied to the segment. Homogenized to the Timoshenko "
              "6x6 beam law and compared with the FEniCSx OpenSG result of the same segment."),
    dict(id="16_solvers", case="plate_rhc_tri3_r1", tree="solid", dehom=False, solver_page=True,
         title="Solvers: direct and iterative on the same SG",
         text="The Reissner-Mindlin plate SG of 6640 three-node triangles run with each linear solver of OpenSG: "
              "direct (PARDISO), superlu (SciPy SuperLU), cg_cheb (conjugate gradients with a Chebyshev "
              "preconditioner) and cg_amg (conjugate gradients with algebraic multigrid). The page lists the time "
              "of each and the difference of the laws, and the time SwiftComp took for the same SG."),
]
BY_ID = {c["id"]: c for c in CASES}

ELEMENT = {(1, 2): "line2", (1, 3): "line3", (1, 5): "line5", (2, 3): "tri3", (2, 6): "tri6", (2, 4): "quad4",
           (2, 8): "quad8", (2, 9): "quad9", (3, 4): "tet4", (3, 10): "tet10", (3, 8): "hex8", (3, 20): "hex20"}
MODEL = {(1, 0): "Euler-Bernoulli beam", (1, 1): "Timoshenko beam", (2, 0): "classical plate",
         (2, 1): "Reissner-Mindlin plate", (3, 0): "3-D solid"}
COMP = ["11", "22", "33", "23", "13", "12"]
FILE_TEXT = {".out": "the homogenized law and the run data in the SwiftComp .k layout (text)",
             ".ech": "the echo file: periodicity of each macro direction and the points adjusted (text)",
             "_dehom.txt": "strain and stress at every integration point, one table per load case (text)",
             "_nonlinear.txt": "result of the nonlinear classical beam (text)",
             "_layups.npz": "the 1-D layup laws of the shell walls, read again by a later dehomogenization (binary)",
             ".npz": "the saved homogenization (V0, V1, law) that a later dehomogenization reads (binary)",
             "_gauss.vtu": "one vertex per integration point: strain and stress in the SG axes and in the material "
                           "axes (ParaView)",
             ".vtu": "the SG mesh with material id, material axes, nodal averages of strain and stress (ParaView)"}


# ================================================================ helpers
def manifest_case(c):
    import homo_check
    for m in homo_check.load_manifest(os.path.join(TESTS, c["tree"], "manifest.json")):
        if m["case"] == c["case"]:
            return m
    raise KeyError(c["case"])


def opensg_cmd():
    exe = os.path.join(os.path.dirname(sys.executable), "opensg")
    return [exe] if os.path.exists(exe) else [sys.executable, "-c", "import sys; from opensg.sg_main import main; "
                                                                    "sys.exit(main())"]


def env():
    e = dict(os.environ)
    e["PYTHONPATH"] = os.path.join(TREE, "src") + os.pathsep + e.get("PYTHONPATH", "")
    return e


def set_solver(text, solver):
    """In: yaml text, solver name. Out: the text with the top-level key solver set."""
    if re.search(r"(?m)^solver:", text):
        return re.sub(r"(?m)^solver:.*$", "solver: %s" % solver, text)
    return "solver: %s\n%s" % (solver, text)


def swiftcomp_time(case, k_path):
    """In: case name, path of its .sc.k. Out: (seconds, log path) from 'SwiftComp begins at' / 'ends at' (hhmmss.sss
    clock time) of the homogenization log, or (None, None). Looked for in this order: <case>/<deck>.sc.log of the
    homogenization benchmark (rounds 1 and 2), then the homogenization step (H) of the first load case of round 3,
    round3/<case>/lc01/<deck>.sc.H.log, which runs the same deck."""
    deck = os.path.basename(k_path)[:-2] if k_path else None          # <deck>.sc
    cands = []
    for root, _, files in sorted(os.walk(SC_BENCH)):
        if os.path.basename(root) == case:
            cands += [os.path.join(root, f) for f in files if f.endswith(".sc.log")]
    for root, _, files in sorted(os.walk(SC_BENCH)):
        cands += [os.path.join(root, f) for f in files if deck and f == deck + ".log"]
    cands += [os.path.join(SC_BENCH, "round3", case, "lc01", f) for f in
              sorted(os.listdir(os.path.join(SC_BENCH, "round3", case, "lc01")))
              if f.endswith(".sc.H.log")] if os.path.isdir(os.path.join(SC_BENCH, "round3", case, "lc01")) else []
    for p in cands:
        t = {}
        for line in open(p, errors="replace"):
            m = re.search(r"SwiftComp (begins|ends) at\s+([0-9.]+)", line)
            if m:
                t[m.group(1)] = float(m.group(2))
        if "begins" in t and "ends" in t:
            def sec(v):
                h, r = divmod(v, 10000)
                mi, s = divmod(r, 100)
                return h * 3600 + mi * 60 + s
            d = sec(t["ends"]) - sec(t["begins"])
            return (d + 86400 if d < 0 else d), os.path.relpath(p, os.path.join(SC_BENCH, ".."))
    return None, None


def entry_name(shape, i, j=None):
    return "C%d%d" % (i + 1, j + 1) if j is not None else "entry %d" % (i + 1)


def compare(v, ref):
    """In: OpenSG values v, reference ref (same shape). Out: dict with the per entry table and the maxima.
    Percent error = 100 |v - ref| / |ref| on the entries with |ref| >= 1e-6 max|ref|. The other entries are listed by
    their difference scaled by max|ref|."""
    v, ref = np.atleast_1d(np.asarray(v, float)), np.atleast_1d(np.asarray(ref, float))
    big = float(np.abs(ref).max())
    rows, pe, small = [], [], []
    for idx in np.ndindex(ref.shape):
        name = entry_name(ref.shape, *idx)
        if abs(ref[idx]) >= 1e-6 * big:
            p = 100.0 * abs(v[idx] - ref[idx]) / abs(ref[idx])
            pe.append(p)
            rows.append([name, float(v[idx]), float(ref[idx]), p])
        else:
            small.append(abs(v[idx] - ref[idx]) / big)
    return dict(rows=rows, max_pct=max(pe) if pe else None, n_small=len(small),
                small_scaled=max(small) if small else None)


def tail(path, n_head=40, n_tail=0):
    lines = open(path, errors="replace").read().splitlines()
    if len(lines) <= n_head + n_tail + 1:
        return "\n".join(lines) + "\n"
    out = lines[:n_head] + ["... (%d lines not shown) ..." % (len(lines) - n_head - n_tail)]
    return "\n".join(out + (lines[-n_tail:] if n_tail else [])) + "\n"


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
    surface = sg["msg"] == "shell" and c["case"].startswith("surface")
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
        ax.set_xlabel("x%d" % (a + 1))
        ax.set_ylabel("x%d" % (b + 1))
    elif n_sg == 2:
        fig, ax = plt.subplots(figsize=(7, 6))
        corner = {3: 3, 6: 3, 4: 4, 8: 4, 9: 4}
        polys = [nodes[e[:corner[len(e)]]][:, :2] for e in cells]
        ax.add_collection(PolyCollection(polys, facecolors=[col[int(g)] for g in group], edgecolors="k",
                                         linewidths=0.15 if len(cells) > 500 else 0.6))
        ori = sg.get("orientation")
        if ori is not None and c.get("frames", True):
            ori = np.asarray(ori, float).reshape(len(cells), 9)
            if np.ptp(ori, axis=0).max() > 1e-9:            # element frames differ: draw the in-plane axis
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
        ax.set_xlabel("y2" if c["case"].startswith("beam") else "x1")
        ax.set_ylabel("y3" if c["case"].startswith("beam") else "x2")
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
        polys = [nodes[list(f)] for f, _ in faces]
        ax.add_collection3d(Poly3DCollection(polys, facecolors=[col[int(g)] for _, g in faces], edgecolors="k",
                                             linewidths=0.05 if len(polys) > 3000 else 0.3))
        lo, hi = nodes.min(0), nodes.max(0)
        for k, f in enumerate((ax.set_xlim, ax.set_ylim, ax.set_zlim)):
            f(lo[k], hi[k])
        ax.set_box_aspect(tuple(np.maximum(hi - lo, 1e-3 * (hi - lo).max())))
        ax.set_xlabel("x1", labelpad=8)
        ax.set_ylabel("x2", labelpad=8)
        ax.set_zlabel("x3", labelpad=8)
    if len(ids) <= 20:
        fig.legend(handles, [name(g) for g in ids], title=label, loc="center left", bbox_to_anchor=(0.86, 0.5),
                   frameon=False)
        fig.subplots_adjust(right=0.82)
    fig.savefig(png, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return arrows


# ================================================================ dehomogenization plots
def exploded_vtu(r, sg, comp_idx, path):
    """Each element keeps its own corner nodes, the stress of the element fitted linearly through its integration
    points and evaluated at those corners (the field jumps across elements and materials, no node averaging).
    In: one msg_dehom result r, sg, components to store (list of int). Out: path written, field name."""
    import meshio
    nodes = np.asarray(sg["nodes"], float)
    cells = [list(map(int, e)) for e in sg["cells"]]
    n_sg = int(sg.get("dim", nodes.shape[1]))
    x_o = np.asarray(r["points"], float)[:, :n_sg]
    s_o = np.asarray(r["stress"], float)
    el = np.asarray(r["element"], int)
    corner = {(2, 3): 3, (2, 6): 3, (2, 4): 4, (2, 8): 4, (2, 9): 4, (3, 4): 4, (3, 10): 4, (3, 8): 8, (3, 20): 8}
    vtype = {3: "triangle", 4: "quad" if n_sg == 2 else "tetra", 8: "hexahedron"}
    pts, conn, vals, mat = [], [], [], []
    order = np.argsort(el, kind="stable")
    starts = np.searchsorted(el[order], np.arange(len(cells) + 1))
    for e, cell in enumerate(cells):
        nc = corner[(n_sg, len(cell))]
        xc = nodes[cell[:nc], :n_sg]
        q = order[starts[e]:starts[e + 1]]
        A = np.hstack([np.ones((len(q), 1)), x_o[q] - xc.mean(0)])
        coef = np.linalg.lstsq(A, s_o[q], rcond=None)[0]
        val = np.hstack([np.ones((nc, 1)), xc - xc.mean(0)]) @ coef
        conn.append(list(range(len(pts), len(pts) + nc)))
        pts.extend(nodes[cell[:nc]])
        vals.extend(val)
        mat.append(int(sg["mat_id"][e]))
    by = {}
    for k, cc in enumerate(conn):
        by.setdefault(len(cc), []).append(k)
    blocks = [(vtype[n], np.array([conn[k] for k in ks])) for n, ks in by.items()]
    vals = np.array(vals)
    pdata = {"s%s" % COMP[k]: vals[:, k] for k in comp_idx}
    meshio.write(path, meshio.Mesh(np.array(pts)[:, :3] if np.array(pts).shape[1] >= 3 else
                                   np.hstack([np.array(pts), np.zeros((len(pts), 3 - np.array(pts).shape[1]))]),
                                   blocks, point_data=pdata))
    return path


def pv_render(vtu, field, png, view="flat"):
    cmd = [PVPYTHON, os.path.join(HERE, "render_vtu.py"), vtu, field, png, view]
    e = dict(os.environ)
    e["LD_LIBRARY_PATH"] = PV_LIB + os.pathsep + e.get("LD_LIBRARY_PATH", "")
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, env=e)
    return p.returncode == 0 and os.path.exists(png), (p.stdout + p.stderr)[-2000:]


def layup_plot(results, cases, png):
    """1-D SG: the stress at the integration points through the thickness, one curve per component, last case."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = results[-1]
    x = np.asarray(r["points"], float)[:, 0]
    s = np.asarray(r["stress"], float)
    o = np.argsort(x)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    cols = plt.cm.rainbow(np.linspace(0, 1, 6))
    for k in range(6):
        ax.plot(s[o, k], x[o], ".", color=cols[k], label="s%s" % COMP[k], ms=5)
    ax.set_xlabel("stress")
    ax.set_ylabel("x3")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.savefig(png, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ================================================================ one case
def run_case(cid):
    import homo_check
    from opensg.sg_homo import msg_homo
    from opensg.sg_utilities import read_sg
    c = BY_ID[cid]
    m = manifest_case(c)
    gen = os.path.join(GEN, c["case"])
    run = os.path.join(RUNS, c["case"])
    for d in (gen, run):
        os.makedirs(d, exist_ok=True)
    res = dict(id=cid, case=c["case"], tree=c["tree"], point=m["point"],
               test_yaml=os.path.relpath(os.path.join(m["root"], m["yaml"]), TREE).replace("\\", "/"))
    src = os.path.join(m["root"], m["yaml"])
    yaml_name = c["case"] + ".yaml"
    text = open(src).read()
    extra = ""
    if c["dehom"]:
        loads = os.path.join(TESTS, "swiftcomp", c["case"], c["case"] + "_loads.txt")
        shutil.copy(loads, os.path.join(run, os.path.basename(loads)))
        shutil.copy(loads, os.path.join(gen, os.path.basename(loads)))
        extra = ("\n# load table of the dehomogenization and the ParaView files (added for the tutorial)\ndehom:\n"
                 "  table: %s\n  vtu: true\n") \
                % os.path.basename(loads)
        res["loads"] = os.path.basename(loads)
    with open(os.path.join(run, yaml_name), "w") as f:
        f.write(text.rstrip("\n") + "\n" + extra)
    res["yaml_added"] = extra
    res["yaml_head"] = tail(os.path.join(run, yaml_name), 40, 12 if extra else 0)
    res["yaml_lines"] = len(open(os.path.join(run, yaml_name)).read().splitlines())
    # ---- the command, exactly as a user runs it
    before = set(os.listdir(run))
    for f in before - {yaml_name, res.get("loads")}:
        os.remove(os.path.join(run, f)) if os.path.isfile(os.path.join(run, f)) else None
    before = set(os.listdir(run))
    t0 = time.perf_counter()
    p = subprocess.run(opensg_cmd() + [yaml_name], cwd=run, capture_output=True, text=True, env=env())
    res["command_wall_s"] = time.perf_counter() - t0
    res["command"] = "opensg %s" % yaml_name
    res["screen"] = p.stdout + (("\n[stderr]\n" + p.stderr) if p.returncode and p.stderr else "")
    res["returncode"] = p.returncode
    written = sorted(set(os.listdir(run)) - before)
    base = c["case"]
    out_path = os.path.join(run, base + ".out")
    res["out_text"] = open(out_path).read() if os.path.exists(out_path) else None
    if res["out_text"]:
        shutil.copy(out_path, os.path.join(gen, base + ".out"))
    with open(os.path.join(gen, "screen.txt"), "w") as f:
        f.write(res["screen"])
    # ---- SG picture
    sg = read_sg(os.path.join(run, yaml_name))
    hdr = sg["header"]
    n_model, refined = int(hdr["n_model"]), (0 if int(hdr["n_model"]) == 3 else int(hdr.get("refined", 0)))
    res["model"] = MODEL[(n_model, refined)]
    nodes = np.asarray(sg["nodes"])
    surface = sg["msg"] == "shell" and c["case"].startswith("surface")
    n_sg = 3 if surface else (2 if sg["msg"] == "shell" else int(sg.get("dim", nodes.shape[1])))
    npe = sorted(set(len(e) for e in sg["cells"]))
    dim_e = 2 if surface else (1 if sg["msg"] == "shell" else n_sg)          # dimension of one element
    res["element"] = ", ".join(("shell " if sg["msg"] == "shell" else "") + ELEMENT.get((dim_e, n), "%d-node" % n)
                               for n in npe)
    res["n_elements"] = len(sg["cells"])
    res["n_nodes"] = int(nodes.shape[0])
    res["dofs"] = int(nodes.shape[0]) * (6 if sg["msg"] == "shell" else 3)
    res["n_sg"] = n_sg
    try:
        arrows = sg_picture(sg, c, os.path.join(gen, "sg.png"))
        res["sg_png"], res["frames_drawn"] = "sg.png", bool(arrows)
    except Exception as e:                      # the page says the picture is missing
        res["sg_png_error"] = repr(e)
    # ---- the law in memory and its comparison
    r = msg_homo(os.path.join(run, yaml_name))
    res["result_keys"] = sorted(k for k, v in r.items() if v is not None)
    if r.get("const_law") is None:              # conduction only: one temperature dof per node
        res["model"], res["dofs"] = "heat conduction", res["n_nodes"]
    res["const_law"] = None if r.get("const_law") is None else np.asarray(r["const_law"]).tolist()
    for k in ("cte_eff", "k_eff"):
        if r.get(k) is not None:
            res[k] = np.asarray(r[k]).tolist()
    comps = []
    try:
        refs = homo_check.references(m)
    except BaseException as e:                  # pytest.skip while a .k is missing
        refs, res["reference_note"] = [], str(e)
    for label, key, ref, pick, tol in refs:
        v = homo_check._get(r, key)
        v = homo_check.select(v, pick)
        v = v.reshape(ref.shape) if v.size == ref.size else v
        kind = next(b["kind"] for b in m["benchmark"] if os.path.basename(b.get("k") or b.get("file")) == label)
        cmp_ = compare(v, ref)
        cmp_.update(label=label, key=key, kind=kind, scaled=homo_check.scaled_diff(v, ref), tol=tol)
        if kind == "swiftcomp":
            kpath = next(os.path.join(m["root"], b["k"]) for b in m["benchmark"] if b.get("k") and
                         os.path.basename(b["k"]) == label)
            cmp_["swiftcomp_s"], cmp_["swiftcomp_log"] = swiftcomp_time(c["case"], kpath)
        comps.append(cmp_)
    res["comparison"] = comps
    # ---- solvers: first call (compile included unless cached) and a second call
    sol_dir = os.path.join(run, "solvers")
    os.makedirs(sol_dir, exist_ok=True)
    law0, times = None, []
    for s in c.get("solvers", ALL_SOLVERS):
        yp = os.path.join(sol_dir, "%s_%s.yaml" % (base, s))
        with open(yp, "w") as f:
            f.write(set_solver(text, s))
        row = dict(solver=s)
        try:
            t0 = time.perf_counter()
            rs = msg_homo(yp)
            row["first_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            rs = msg_homo(yp)
            row["second_s"] = time.perf_counter() - t0
            L = np.asarray(rs["const_law"] if rs.get("const_law") is not None else rs["k_eff"], float)
            if law0 is None:
                law0 = L
            row["law_diff"] = float(np.abs(L - law0).max() / np.abs(law0).max())
        except Exception as e:
            row["refused"] = str(e).splitlines()[0][:300]
        times.append(row)
    res["solvers"] = times
    # ---- dehomogenization: VTU files, contour plots, SwiftComp local fields
    if c["dehom"]:
        vtus = [f for f in written if f.endswith(".vtu")]
        res["vtu_from_command"] = bool(vtus)
        from opensg.sg_dehom import msg_dehom, read_dehom
        from opensg.sg_write import write_vtu
        cases = read_dehom(os.path.join(run, yaml_name))
        fields = msg_dehom(os.path.join(run, yaml_name), homo=r, cases=cases)
        if not vtus:
            before_v = set(os.listdir(run))
            write_vtu(os.path.join(run, base + ".vtu"), sg, fields, cases)
            res["vtu_written"] = sorted(set(os.listdir(run)) - before_v)
        res["n_load_cases"] = len(cases)
        res["load_ids"] = [str(k["case"]) for k in cases]
        res["contours"] = []
        last = str(cases[-1]["case"])
        if n_sg == 1:
            layup_plot(fields, cases, os.path.join(gen, "stress_%s.png" % last))
            res["contours"].append(dict(png="stress_%s.png" % last, field="all six stresses", case=last))
        else:
            vtu = os.path.join(run, "%s_%s_exploded.vtu" % (base, last))
            exploded_vtu(fields[-1], sg, [0, 5, 4], vtu)
            for k in (0, 5, 4):
                png = "s%s_%s.png" % (COMP[k], last)
                ok, log = pv_render(vtu, "s%s" % COMP[k], os.path.join(gen, png), "flat" if n_sg == 2 else "iso")
                res["contours"].append(dict(png=png if ok else None, field="s%s" % COMP[k], case=last,
                                            log=None if ok else log))
        try:
            import sc_check
            loc = sc_check.compare_case(c["case"])
            res["local_swiftcomp"] = {lc: dict(strain=v["strain_err"], stress=v["stress_err"], match=v["match"])
                                      for lc, v in loc.items()}
        except Exception as e:
            res["local_swiftcomp_error"] = repr(e)[:300]
    # ---- every file the run writes
    files = sorted(set(os.listdir(run)) - before - {"solvers"})
    res["files"] = [dict(name=f, bytes=os.path.getsize(os.path.join(run, f)), by_command=f in written)
                    for f in files]
    with open(os.path.join(gen, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("%s done: rc %d, %d files, comparison %s" % (cid, p.returncode, len(files),
                                                        [x.get("max_pct") for x in comps]))


# ================================================================ pages
def _src(text):
    lines = text.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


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


def law_table(L):
    L = np.asarray(L)
    if L.ndim == 1:
        return "| " + " | ".join("%.6e" % v for v in L) + " |\n" + "|---" * len(L) + "|\n"
    head = "| | " + " | ".join("j = %d" % (j + 1) for j in range(L.shape[1])) + " |\n"
    head += "|---" * (L.shape[1] + 1) + "|\n"
    return head + "".join("| i = %d | " % (i + 1) + " | ".join("%.6e" % v for v in L[i]) + " |\n"
                          for i in range(L.shape[0]))


def fmt_t(v):
    return "-" if v is None else ("%.2f" % v if v >= 0.1 else "%.3f" % v)


def solver_table(res):
    s = "| solver | first call (s) | second call (s) | law difference to the first solver |\n|---|---|---|---|\n"
    for row in res["solvers"]:
        if "refused" in row:
            s += "| %s | refused | | %s |\n" % (row["solver"], row["refused"].replace("|", "/"))
        else:
            s += "| %s | %s | %s | %.1e |\n" % (row["solver"], fmt_t(row["first_s"]), fmt_t(row["second_s"]),
                                                row["law_diff"])
    return s


def file_line(name, case):
    for suf in ("_gauss.vtu", "_dehom.txt", "_nonlinear.txt", "_layups.npz", ".out", ".ech", ".npz", ".vtu",
                ".yaml", ".txt"):
        if name.endswith(suf):
            if suf == ".yaml":
                return "the input (copy of the test yaml)"
            if suf == ".txt" and "loads" in name:
                return "the load table of the dehomogenization (input)"
            if name.endswith("_exploded.vtu"):
                return "written by this tutorial for the contour plots: each element with its own corner nodes"
            return FILE_TEXT.get(suf, "")
    return ""


def page(res, c):
    nb = NB()
    g = "_generated/%s" % res["case"]
    nb.md("# %s\n\n%s\n\nTest case `%s` (`%s`).\n\nSG: %d %s elements, %d nodes, %d dofs before the periodic "
          "constraints. Model: %s." % (c["title"], c["text"], res["case"], res["test_yaml"],
                                       res["n_elements"], res["element"], res["n_nodes"], res["dofs"], res["model"]))
    nb.md("## 1. The input\n\nThe SG yaml (the test input `%s`%s). The cell prints its first lines, the whole file "
          "has %d lines." % (res["test_yaml"], ", with the dehom block (load table, VTU files) added at the end"
                             if res.get("yaml_added") else "", res["yaml_lines"]))
    nb.code("show(\"%s.yaml\", head=40%s)" % (res["case"], ", tail=12" if res.get("yaml_added") else ""),
            res["yaml_head"])
    if res.get("loads"):
        nb.md("The load table: whitespace-separated columns, `#` comment lines, one header line. Kind `strain` "
              "gives the macro strains, kind `force` the macro forces and moments.")
        nb.code("print(open(\"%s\").read())" % res["loads"], open(os.path.join(GEN, res["case"], res["loads"])).read())
    if res.get("sg_png"):
        nb.md("The SG as solved: the mesh of the yaml, coloured by %s.%s\n\n![SG](%s/sg.png)"
              % ("layup" if res["tree"] == "shell" else "material",
                 " Black arrows: the in-plane material axis of each element frame (one element in several)."
                 if res.get("frames_drawn") else "", g))
    nb.md("## 2. The command\n\nThe run prints:")
    nb.code("!opensg %s.yaml" % res["case"], res["screen"])
    nb.md("## 3. The .out file\n\nShown in full.")
    nb.code("print(open(\"%s.out\").read())" % res["case"], res["out_text"] or "(no .out written)")
    nb.md("## 4. The homogenized law\n\n" + (("%s law, C_ij:\n\n" % res["model"] + law_table(res["const_law"]))
                                              if res.get("const_law") else "")
          + ("\nEffective CTE [11 22 33 23 13 12]:\n\n" + law_table(res["cte_eff"]) if res.get("cte_eff") else "")
          + ("\nEffective thermal conductivity k_ij:\n\n" + law_table(res["k_eff"]) if res.get("k_eff") else ""))
    rows = "| file | bytes | what it holds |\n|---|---|---|\n"
    for f in res["files"]:
        rows += "| `%s` | %d | %s%s |\n" % (f["name"], f["bytes"], file_line(f["name"], res["case"]),
                                           "" if f["by_command"] or f["name"].endswith((".yaml", "_loads.txt"))
                                           else " (written by the Python cell of step 6)")
    nb.md("## 5. The files of the run\n\n" + rows)
    if c["dehom"]:
        vtu_note = ("\n\nThe dehom block has `vtu: true`, so the command writes one pair of VTU files per load case "
                    "(section 5). The plots below are made from the integration-point fields of the last load case."
                    if res.get("vtu_from_command") else
                    "\n\nThe opensg command does not write the VTU files yet (sg_main calls write_vtu in a later "
                    "round). The cell below writes them with the same functions the command will call. Run it after "
                    "the command.")
        nb.md("## 6. Dehomogenization: VTU files and stress plots\n\n%d load cases (%s).%s"
              % (res["n_load_cases"], ", ".join(res["load_ids"]), vtu_note))
        if not res.get("vtu_from_command"):
            nb.code("from opensg.sg_utilities import read_sg\nfrom opensg.sg_dehom import msg_dehom, read_dehom\n"
                    "from opensg.sg_write import write_vtu\n\nsg = read_sg(\"%s.yaml\")\ncases = read_dehom(\"%s.yaml\")\n"
                    "fields = msg_dehom(\"%s.yaml\", cases=cases)\nfor pair in write_vtu(\"%s.vtu\", sg, fields, cases):\n"
                    "    print(*pair)" % ((res["case"],) * 4),
                    "".join("%s_%s.vtu %s_%s_gauss.vtu\n" % (res["case"], i, res["case"], i) for i in res["load_ids"]))
        for ct in res.get("contours", []):
            if ct["png"]:
                what = ("Stress at the integration points through the thickness, load case %s" % ct["case"]
                        if ct["field"].startswith("all") else
                        "Stress %s under load case %s, each element fitted linearly through its integration points (no "
                        "averaging across elements), rendered with pvpython" % (ct["field"], ct["case"]))
                nb.md("%s.\n\n![%s](%s/%s)" % (what, ct["field"], g, ct["png"]))
            else:
                nb.md("The plot of %s under load case %s did not render: see the log in result.json."
                      % (ct["field"], ct["case"]))
    nb.md("## 7. Comparison and time\n\n" + comparison_text(res) + "\n\nTime of each solver (%s):\n\n"
          % UNDER_LOAD + solver_table(res))
    return nb


def comparison_text(res):
    s = ""
    for cm in res["comparison"]:
        ref = {"swiftcomp": "SwiftComp `%s`" % cm["label"],
               "dat": "the stored OpenSG test reference `%s` (SwiftComp has no shell elements)" % cm["label"],
               "text": "the FEniCSx OpenSG result `%s`" % cm["label"]}[cm["kind"]]
        s += ("Against %s (%s): largest percent error %s over the %d entries with |reference| >= 1e-6 max|reference|"
              % (ref, cm["key"], "%.2e %%" % cm["max_pct"] if cm["max_pct"] is not None else "-", len(cm["rows"])))
        if cm["n_small"]:
            s += ", the other %d entries differ by at most %.1e max|reference|" % (cm["n_small"], cm["small_scaled"])
        s += ". Test gate (|difference| / sqrt(C_ii C_jj)): %.1e against %.0e.\n\n" % (cm["scaled"], cm["tol"])
        s += "| entry | OpenSG | reference | % error |\n|---|---|---|---|\n"
        s += "".join("| %s | %.8e | %.8e | %.2e |\n" % tuple(r) for r in cm["rows"])
        if cm.get("swiftcomp_s") is not None:
            s += "\nSwiftComp took %.2f s on this SG (begin and end times in `%s`).\n" % (cm["swiftcomp_s"],
                                                                                         cm["swiftcomp_log"])
        s += "\n"
    if res.get("reference_note"):
        s += "No reference: %s\n\n" % res["reference_note"]
    loc = res.get("local_swiftcomp")
    if loc:
        s += ("Local fields against the SwiftComp local analysis (.sc.sg), max |OpenSG - SwiftComp| / max "
              "|SwiftComp| over the file:\n\n| load case | strain | stress | points |\n|---|---|---|---|\n")
        s += "".join("| %s | %.1e | %.1e | %s |\n" % (lc, v["strain"], v["stress"], v["match"])
                     for lc, v in sorted(loc.items()))
    elif res.get("local_swiftcomp_error"):
        s += "Local fields against SwiftComp: not compared (%s).\n" % res["local_swiftcomp_error"]
    return s


SHOW = '''def show(path, head=40, tail=0):
    """Prints the first head lines and the last tail lines of a text file."""
    lines = open(path).read().splitlines()
    if len(lines) <= head + tail + 1:
        print("\\n".join(lines))
    else:
        print("\\n".join(lines[:head] + ["... (%d lines not shown) ..." % (len(lines) - head - tail)]
                        + (lines[-tail:] if tail else [])))'''


def script(res, c):
    return ('"""%s: the tutorial %s as a plain script. Run it in a folder holding %s.yaml%s."""\n'
            "import os\nimport subprocess\n\n%s\n\n\nshow(\"%s.yaml\", head=40)\n"
            "subprocess.run([\"opensg\", \"%s.yaml\"], check=True)\nprint(open(\"%s.out\").read())\n"
            "for f in sorted(os.listdir(\".\")):\n    print(f, os.path.getsize(f))\n"
            % (res["case"], c["id"], res["case"], " and %s" % res["loads"] if res.get("loads") else "", SHOW,
               res["case"], res["case"], res["case"])
            + ("\nfrom opensg.sg_utilities import read_sg\nfrom opensg.sg_dehom import msg_dehom, read_dehom\n"
               "from opensg.sg_write import write_vtu\n\nsg = read_sg(\"%s.yaml\")\ncases = read_dehom(\"%s.yaml\")\n"
               "fields = msg_dehom(\"%s.yaml\", cases=cases)\nprint(write_vtu(\"%s.vtu\", sg, fields, cases))\n"
               % ((res["case"],) * 4) if c["dehom"] and not res.get("vtu_from_command") else ""))


def solver_page(res, c):
    nb = NB()
    sc = next((cm for cm in res["comparison"] if cm.get("swiftcomp_s") is not None), None)
    nb.md("# %s\n\n%s\n\nTest case `%s` (%s), %d %s elements, %d dofs before the periodic constraints.\n\n"
          "The solver is chosen in the yaml with one line, for example `solver: cg_amg`. Without the line OpenSG "
          "uses `auto`: the direct solver up to 1.2 million dofs, cg_amg above."
          % (c["title"], c["text"], res["case"], res["test_yaml"], res["n_elements"], res["element"], res["dofs"]))
    nb.code(SHOW + "\n\nshow(\"%s.yaml\", head=8)" % res["case"], tail(os.path.join(RUNS, res["case"],
                                                                                   res["case"] + ".yaml"), 8))
    nb.md("The run with the default solver:")
    nb.code("!opensg %s.yaml" % res["case"], res["screen"])
    nb.md("Each solver on a copy of the yaml with the line `solver: <name>`, timed in Python. The first call "
          "includes the JAX compilation unless the compile cache holds it, the second call is the steady time.")
    code = ("import time\nfrom opensg.sg_homo import msg_homo\n\n"
            "for s in [\"direct\", \"superlu\", \"cg_cheb\", \"cg_amg\"]:\n"
            "    path = \"%s_%%s.yaml\" %% s          # the yaml with the line solver: s\n"
            "    t0 = time.perf_counter(); r = msg_homo(path); t1 = time.perf_counter() - t0\n"
            "    t0 = time.perf_counter(); r = msg_homo(path); t2 = time.perf_counter() - t0\n"
            "    print(s, round(t1, 2), round(t2, 2))" % res["case"])
    out = "".join("%s %s\n" % (row["solver"], "refused: " + row["refused"] if "refused" in row else
                               "%.2f %.2f" % (row["first_s"], row["second_s"])) for row in res["solvers"])
    nb.code(code, out)
    nb.md("Time and law difference (%s). The law difference is max |C_solver - C_direct| / max |C_direct|.\n\n"
          % UNDER_LOAD + solver_table(res)
          + ("\nSwiftComp took %.2f s for the same SG (begin and end times in `%s`)." % (sc["swiftcomp_s"],
                                                                                       sc["swiftcomp_log"])
             if sc else "\nNo SwiftComp time is stored for this SG.")
          + "\n\n" + comparison_text(res))
    return nb


def pages():
    os.makedirs(TUT, exist_ok=True)
    allres, missing = [], []
    for c in CASES:
        p = os.path.join(GEN, c["case"], "result.json")
        if not os.path.exists(p):
            print("missing", c["id"])
            continue
        res = json.load(open(p))
        res["id"] = c["id"]
        m = manifest_case(c)
        for cm in res["comparison"]:            # SwiftComp time read again: logs may have come in since the run
            if cm["kind"] == "swiftcomp":
                kpath = next(os.path.join(m["root"], b["k"]) for b in m["benchmark"]
                             if b.get("k") and os.path.basename(b["k"]) == cm["label"])
                cm["swiftcomp_s"], cm["swiftcomp_log"] = swiftcomp_time(c["case"], kpath)
                if cm["swiftcomp_s"] is None:
                    missing.append((c["id"], c["case"], cm["label"]))
        nb = solver_page(res, c) if c.get("solver_page") else page(res, c)
        if not c.get("solver_page"):
            nb.cells.insert(1, dict(cell_type="code", id="cshow", metadata={}, execution_count=None,
                                    source=_src(SHOW), outputs=[]))
        nb.save(os.path.join(TUT, c["id"] + ".ipynb"))
        with open(os.path.join(TUT, c["id"] + ".py"), "w") as f:
            f.write(script(res, c))
        allres.append((c, res))
    idx = ("# Tutorials\n\nEach tutorial is one test case of OpenSG run as a user runs it: the input, the command and "
           "what it prints, the .out file, the homogenized law, the files the run writes, the stress plots where the "
           "case has dehomogenization, and the comparison with SwiftComp (percent error and time). The notebooks "
           "store their outputs, the plain scripts next to them run the same steps. The pages are generated by "
           "`docs/scripts/build_tutorials.py` from the test cases.\n\n```{toctree}\n:maxdepth: 1\n\n"
           + "".join("%s\n" % c["id"] for c, _ in allres) + "comparison\n```\n")
    with open(os.path.join(TUT, "index.md"), "w") as f:
        f.write(idx)
    comp = ("# Comparison with SwiftComp\n\nOne line per tutorial. Percent error: the largest 100 |OpenSG - "
            "reference| / |reference| over the law entries with |reference| >= 1e-6 max|reference|. Times in "
            "seconds, the second call of msg_homo in one Python process (%s). SwiftComp time: begin and end "
            "times of its homogenization log.\n\n| tutorial | case | model | element | elements | dofs | reference "
            "| %% error vs reference | " % UNDER_LOAD + " | ".join(ALL_SOLVERS) + " | SwiftComp |\n" + "|---" * 13 + "|\n")
    for c, res in allres:
        cm = res["comparison"][0] if res["comparison"] else {}
        ref = {"swiftcomp": "SwiftComp .k", "dat": "stored OpenSG", "text": "FEniCSx OpenSG"}.get(cm.get("kind"), "-")
        pct = max((x["max_pct"] for x in res["comparison"] if x.get("max_pct") is not None), default=None)
        t = {row["solver"]: (("refused" if "refused" in row else fmt_t(row["second_s"]))) for row in res["solvers"]}
        sct = next((x["swiftcomp_s"] for x in res["comparison"] if x.get("swiftcomp_s") is not None), None)
        comp += "| [%s](%s.ipynb) | %s | %s | %s | %d | %d | %s | %s | %s | %s |\n" % (
            c["id"][:2], c["id"], res["case"], res["model"], res["element"], res["n_elements"], res["dofs"], ref,
            "%.1e" % pct if pct is not None else "-", " | ".join(t.get(s, "not run") for s in ALL_SOLVERS),
            fmt_t(sct))
    comp += ("\n\"not run\": the shell surface and the tapered segment were timed with direct and cg_amg only. "
             "\"refused\": cg_cheb refuses shell SGs (6 dofs per node with drilling rows). SwiftComp \"-\": no "
             "SwiftComp log with begin and end times is stored for this SG, or SwiftComp has no such model (shell "
             "elements, the tapered segment).\n")
    with open(os.path.join(TUT, "comparison.md"), "w") as f:
        f.write(comp)
    with open(os.path.join(GEN, "swiftcomp_times_missing.txt"), "w") as f:
        f.write("".join("%s %s %s\n" % t for t in sorted(set(missing))))
    print("pages:", len(allres), "SwiftComp times missing:", missing)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--case"]:
        for cid in a[1:]:
            run_case(cid)
    elif a[:1] == ["--pages"]:
        pages()
    else:
        print("\n".join(c["id"] for c in CASES))
