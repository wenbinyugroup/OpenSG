"""swiftcomp_benchmark.py -- OpenSG against SwiftComp: law difference, time, memory and the time of each pipeline stage.

case:       manifest case name (tests/solid/manifest.json or tests/shell/manifest.json) (str)
solver:     solver written into a yaml copy as "solver: <name>", none keeps the yaml's own (str)
variant:    header lines replaced in a yaml copy, e.g. "n_model=1,refined=1" (str)
tag:        name of the result file results/<tag>.json (str)
n_calls:    steady calls after the first call (int)
out:        folder of results/, runs/ and img/ (str)

Run on MSG, one process per case, one at a time:
    python swiftcomp_benchmark.py run --case beam_prism_quad4_r0 --out <dir>
    python swiftcomp_benchmark.py render --case beam_prism_quad4_r0 --out <dir>
The pipeline is not edited: the module functions sg_homo calls are wrapped in this process (stage timers), each
wrapper ends with jax.block_until_ready on what the function returns.
"""
import struct
assert struct.calcsize("P") == 8

import jax
jax.config.update("jax_enable_x64", True)

import argparse
import json
import os
import platform
import re
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(HERE)
ROOT = os.path.dirname(TESTS)
sys.path.insert(0, TESTS)

MANIFESTS = (os.path.join(TESTS, "solid", "manifest.json"), os.path.join(TESTS, "shell", "manifest.json"))

# stage of each function sg_homo calls (module attribute names of opensg.sg_homo)
STAGES = {
    "read yaml": ("read_sg",),
    "materials": ("material_arrays", "layup_sgs", "element_sections", "shell_C_ess"),
    "periodicity": ("detect_periodicity", "periodic_remap", "periodic_beam_points", "reduced_node_map",
                    "expand_columns"),
    "batches and mesh tables": ("build_batches", "shell_batches", "line_order", "line_strip", "strip_tables",
                                "type_groups", "solid_end_faces", "sg_measure", "is_line_mesh"),
    "assembly": ("solid_system", "shell_system", "gamma_l_columns", "shell_system_columns", "assemble_csr"),
    "constraint rows": ("rigid_body_rows", "shell_constraint_rows", "boundary_values", "lagrange_parts",
                        "dirichlet_lift", "restore_dirichlet"),
    "solver setup": ("make_solver",),
    "law": ("classical", "timoshenko", "timoshenko_rhs", "tapered_timoshenko", "rm_first_order_rhs",
            "rm_H_blocks", "rm_plate_law"),
    "thermal": ("thermal_columns", "thermal_entries"),
    "conduction": ("conduction_system", "conductivity_law"),
}
STAGE_ORDER = ["read yaml", "materials", "periodicity", "batches and mesh tables", "assembly", "constraint rows",
               "solver setup", "solve", "law", "thermal", "conduction", "nested SGs (wall layups, end faces)",
               "other (pipeline glue)", "writing (.out, .ech)"]
ELEM = {(1, 2): "line2", (1, 3): "line3", (1, 4): "line4", (1, 5): "line5", (2, 3): "tri3", (2, 6): "tri6",
        (2, 4): "quad4", (2, 8): "quad8", (2, 9): "quad9", (3, 4): "tet4", (3, 10): "tet10", (3, 8): "hex8",
        (3, 20): "hex20", (3, 27): "hex27", (3, 6): "wedge6", (3, 15): "wedge15"}
MODEL = {1: "beam", 2: "plate", 3: "solid"}


# ---------------------------------------------------------------- stage timers

def _block(out):
    for leaf in jax.tree_util.tree_leaves(out):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
    return out


class Timers:
    """Stage times of the msg_homo calls of this process: records[i] = {stage: seconds, "total": seconds}."""

    def __init__(self):
        self.records, self.cur, self.depth, self.busy, self.solver = [], None, 0, False, None

    def add(self, stage, dt):
        if self.cur is not None:
            self.cur[stage] = self.cur.get(stage, 0.0) + dt

    def timed(self, stage, f):
        def w(*a, **k):
            if self.busy or self.cur is None:        # inside a timed function or a nested SG: no second count
                return f(*a, **k)
            self.busy = True
            t0 = time.perf_counter()
            try:
                return _block(f(*a, **k))
            finally:
                self.add(stage, time.perf_counter() - t0)
                self.busy = False
        w.__name__ = getattr(f, "__name__", "f")
        return w

    def homo(self, f):
        """homo_solid / homo_shell: a call inside another one (wall layups, aperiodic end faces) is one stage."""
        def w(*a, **k):
            if self.depth == 0 or self.cur is None:
                self.depth += 1
                try:
                    return f(*a, **k)
                finally:
                    self.depth -= 1
            busy, self.busy = self.busy, True
            self.depth += 1
            t0 = time.perf_counter()
            try:
                return _block(f(*a, **k))
            finally:
                self.depth -= 1
                self.busy = busy
                if not busy:
                    self.add("nested SGs (wall layups, end faces)", time.perf_counter() - t0)
        w.__name__ = getattr(f, "__name__", "f")
        return w

    def solver_factory(self, f):
        timers = self

        def w(name, **kw):
            if timers.busy or timers.cur is None:
                return f(name, **kw)
            from opensg.sg_solvers import resolve_auto_solver
            n, nd = int(kw["n_unique"]), int(kw.get("ndof", 3))
            used = name
            if name == "auto":
                used = resolve_auto_solver(n, len(kw["J_euu"]) == 1 and nd != 6)
            C = kw.get("C")
            info = dict(asked=name, used=used, n_unique=n, ndof=nd, n_rows=0 if C is None else int(C.shape[1]),
                        n_pinned=0 if kw.get("pin_dofs") is None else int(len(kw["pin_dofs"])))
            stage_solve = "conduction" if nd == 1 else "solve"
            if nd != 1 and timers.solver is None:
                timers.solver = info
            t0 = time.perf_counter()
            timers.busy = True
            try:
                s = f(name, **kw)
            finally:
                timers.busy = False
                timers.add("conduction" if nd == 1 else "solver setup", time.perf_counter() - t0)

            class Solve:
                def __call__(self, *a, **k):
                    if timers.busy or timers.cur is None:
                        return s(*a, **k)
                    timers.busy = True
                    t1 = time.perf_counter()
                    try:
                        return _block(s(*a, **k))
                    finally:
                        timers.busy = False
                        timers.add(stage_solve, time.perf_counter() - t1)

                def __getattr__(self, k):
                    return getattr(s, k)
            return Solve()
        return w


def install(timers):
    """Wrap the functions sg_homo calls (its module namespace only, src is not edited)."""
    import opensg.sg_homo as H
    for stage, names in STAGES.items():
        for nm in names:
            if nm == "make_solver":
                continue
            if hasattr(H, nm):
                setattr(H, nm, timers.timed(stage, getattr(H, nm)))
    if hasattr(H, "make_solver"):
        H.make_solver = timers.solver_factory(H.make_solver)
    for nm in ("homo_solid", "homo_shell"):
        if hasattr(H, nm):
            setattr(H, nm, timers.homo(getattr(H, nm)))
    return H


# ---------------------------------------------------------------- cases, yaml copies, SG facts

def find_case(name):
    from homo_check import load_manifest
    for m in MANIFESTS:
        for c in load_manifest(m):
            if c["case"] == name:
                c["tree"] = os.path.basename(os.path.dirname(m))
                return c
    raise SystemExit("no case %s in %s" % (name, MANIFESTS))


def yaml_copy(src, dst, solver=None, variant=None):
    """Copy of the case yaml with "solver:" and the header lines of variant set. Out: dst."""
    set_ = {}
    if solver:
        set_["solver"] = solver
    for kv in (variant or "").split(","):
        if kv.strip():
            k, v = kv.split("=")
            set_[k.strip()] = v.strip()
    with open(src) as f:
        lines = f.readlines()
    done = set()
    for i, line in enumerate(lines):
        k = line.split(":")[0]
        if k in set_ and not line.startswith((" ", "-")):
            lines[i] = "%s: %s\n" % (k, set_[k])
            done.add(k)
    lines = ["%s: %s\n" % (k, v) for k, v in set_.items() if k not in done] + lines
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w") as f:
        f.writelines(lines)
    return dst


def sg_facts(sg):
    """SG dimension, element types and counts, nodes, materials in words."""
    if sg["msg"] == "shell":
        lens = sorted({len(c) for c in sg["cells"]})
        pts = np.asarray(sg["nodes"], float)
        span = np.ptp(pts, axis=0)
        line = len(lens) == 1 and lens[0] in (3, 5) and min(span) < 1e-9 * max(span.max(), 1.0) or \
            all(l in (2, 3, 5) for l in lens) and min(span) < 1e-9 * max(span.max(), 1.0)
        kinds = {}
        for c in sg["cells"]:
            t = ("shell line%d" % len(c)) if line else ("shell tri%d" % len(c) if len(c) in (3, 6) else
                                                        "shell quad%d" % len(c))
            kinds[t] = kinds.get(t, 0) + 1
        dim = 2 if line else 3
        nd = 6
    else:
        dim = int(sg["dim"])
        kinds = {}
        for c in sg["cells"]:
            t = ELEM.get((dim, len(c)), "%d-node" % len(c))
            kinds[t] = kinds.get(t, 0) + 1
        nd = 3
    mats = []
    mats_in = sg.get("materials") or {}
    if isinstance(mats_in, list):
        mats_in = {i + 1: m for i, m in enumerate(mats_in)}
    for k, m in mats_in.items():
        if isinstance(m, dict):
            nm = m.get("name", "material %s" % k)
            typ = {0: "isotropic", 1: "orthotropic", 2: "anisotropic"}.get(int(m.get("type", 1)) if str(
                m.get("type", "1")).lstrip("-").isdigit() else 1, str(m.get("type")))
            extra = [w for w in ("cte", "conductivity") if m.get(w) is not None]
            mats.append("%s (%s%s)" % (nm, typ, ", " + ", ".join(extra) if extra else ""))
        else:
            mats.append(str(k))
    return dict(dim=dim, elements=kinds, n_elements=len(sg["cells"]), n_nodes=int(len(sg["nodes"])),
                mesh_dofs=int(len(sg["nodes"]) * nd), materials=mats)


def swiftcomp_time(case):
    """SwiftComp wall time from <deck>.sc.log ("begins at" / "ends at" hhmmss.sss), or None."""
    base = os.path.normpath(os.path.join(ROOT, "..", "..", "swiftcomp_benchmark"))
    d = os.path.join(base, case["category"], case["case"])
    if not os.path.isdir(d):
        return None
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".sc.log"):
            txt = open(os.path.join(d, fn), errors="replace").read()
            b = re.search(r"begins at\s+([\d.]+)", txt)
            e = re.search(r"ends at\s+([\d.]+)", txt)
            if b and e:
                def sec(s):
                    s = s.split(".")[0].zfill(6) + "." + (s.split(".")[1] if "." in s else "0")
                    return int(s[:2]) * 3600 + int(s[2:4]) * 60 + float(s[4:])
                dt = sec(e.group(1)) - sec(b.group(1))
                return dict(deck=fn, seconds=dt + 86400 if dt < 0 else dt)
    return None


def machine():
    out = dict(host=platform.node(), python=platform.python_version(), jax=jax.__version__,
               threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                         "OPENBLAS_NUM_THREADS")})
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                out["cpu"] = line.split(":", 1)[1].strip()
                break
        out["cores_visible"] = os.cpu_count()
        out["load_before"] = os.getloadavg()
    except OSError:
        pass
    return out


def compare(case, r):
    """Each reference block of the case: the test's own measure and max|d| / max|ref|."""
    from homo_check import _get, references, scaled_diff, select
    out = []
    try:
        refs = references(case)
    except BaseException as e:              # pytest.skip when a .k is missing
        return [dict(label="none", error=str(e))]
    for label, key, ref, pick, tol in refs:
        v = _get(r, key)
        if v is None:
            out.append(dict(label=label, key=key, error="result has no %s" % key))
            continue
        v = select(v, pick)
        v = v.reshape(ref.shape) if v.size == ref.size else v
        if v.shape != ref.shape:
            out.append(dict(label=label, key=key, error="shape %s, reference %s" % (v.shape, ref.shape)))
            continue
        m = float(np.max(np.abs(ref)))
        out.append(dict(label=label, key=key, test_measure=scaled_diff(v, ref), tol=tol,
                        max_rel=float(np.max(np.abs(v - ref))) / m if m > 0 else float(np.max(np.abs(v - ref)))))
    return out


# ---------------------------------------------------------------- one run

def run(args):
    from opensg.sg_utilities import profile, read_sg
    from opensg import sg_write
    case = find_case(args.case)
    tag = args.tag or args.case + ("__" + args.solver if args.solver else "") + \
        ("__" + args.variant.replace("=", "").replace(",", "_") if args.variant else "")
    src = os.path.join(case["root"], case["yaml"])
    run_dir = os.path.join(args.out, "runs", tag)
    path = yaml_copy(src, os.path.join(run_dir, os.path.basename(src)), args.solver, args.variant)
    sg = read_sg(path)
    hdr = sg["header"]
    timers = Timers()
    H = install(timers)
    base = os.path.splitext(path)[0]

    def homo_and_write(p):
        timers.cur = {}
        t0 = time.perf_counter()
        r = H.msg_homo(p)
        timers.cur["total"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        n_model = int(hdr.get("n_model"))
        if r.get("const_law") is None:
            sg_write.write_conductivity_out(base + ".out", r["k_eff"], timers.cur["total"], "conduction only")
        else:
            sg_write.write_sc_K(base + ".out", r["const_law"], timers.cur["total"], MODEL.get(n_model, ""),
                                constants=n_model == 3, cte=r.get("cte_eff"), thermal=r.get("thermal"),
                                conductivity=r.get("k_eff"))
        sg_write.write_ech(base + ".ech", r.get("periodicity") or {}, os.path.basename(p))
        timers.cur["writing (.out, .ech)"] = time.perf_counter() - t1
        timers.records.append(timers.cur)
        timers.cur = None
        return r

    m0 = machine()
    r, st = profile(homo_and_write, path, n_calls=args.n_calls)
    recs = timers.records
    first, steady = recs[0], recs[1:]

    def split(rec):
        named = sum(v for k, v in rec.items() if k not in ("total", "writing (.out, .ech)"))
        d = {k: rec.get(k, 0.0) for k in STAGE_ORDER if k not in ("other (pipeline glue)",)}
        d["other (pipeline glue)"] = max(rec["total"] - named, 0.0)
        return d

    stage_first = split(first)
    stage_steady = {k: statistics.median([split(x)[k] for x in steady]) for k in STAGE_ORDER}
    res = dict(tag=tag, case=case["case"], tree=case["tree"], category=case["category"], point=case.get("point"),
               yaml=os.path.relpath(src, ROOT), solver_asked=args.solver, variant=args.variant,
               n_model=int(hdr.get("n_model")), refined=0 if int(hdr.get("n_model")) == 3 else int(hdr.get("refined", 0)),
               msg=sg["msg"], sg=sg_facts(sg), solver=timers.solver,
               first_call=first["total"], steady_median=statistics.median([x["total"] for x in steady]),
               steady_all=[x["total"] for x in steady], peak_host_GB=st["peak_host"] / 1e9,
               stage_first=stage_first, stage_steady=stage_steady,
               compare=compare(case, r) if not args.variant else [],
               swiftcomp=swiftcomp_time(case), machine=m0)
    os.makedirs(os.path.join(args.out, "results"), exist_ok=True)
    with open(os.path.join(args.out, "results", tag + ".json"), "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    if args.save_law:
        np.savetxt(os.path.join(args.out, "results", tag + ".law.txt"), np.asarray(r.get("const_law")
                                                                                    if r.get("const_law") is not None
                                                                                    else r["k_eff"]), "%.17e")
    print("RESULT", tag, "first %.3f s steady %.3f s" % (res["first_call"], res["steady_median"]),
          json.dumps(res["compare"]))


# ---------------------------------------------------------------- SG picture

def _faces3(c):
    n = len(c)
    if n in (4, 10):
        return [(c[0], c[1], c[2]), (c[0], c[1], c[3]), (c[1], c[2], c[3]), (c[0], c[2], c[3])]
    if n in (8, 20, 27):
        return [(c[0], c[1], c[2], c[3]), (c[4], c[5], c[6], c[7]), (c[0], c[1], c[5], c[4]),
                (c[1], c[2], c[6], c[5]), (c[2], c[3], c[7], c[6]), (c[3], c[0], c[4], c[7])]
    if n in (6, 15):
        return [(c[0], c[1], c[2]), (c[3], c[4], c[5]), (c[0], c[1], c[4], c[3]), (c[1], c[2], c[5], c[4]),
                (c[2], c[0], c[3], c[5])]
    return []


def render(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from opensg.sg_utilities import read_sg
    case = find_case(args.case)
    sg = read_sg(os.path.join(case["root"], case["yaml"]))
    pts = np.asarray(sg["nodes"], float)[:, :3]
    cells = [list(c) for c in sg["cells"]]
    if sg["msg"] == "shell":
        from opensg.sg_utilities import element_sections
        tag = np.asarray(element_sections(sg)) + 1
        names = {int(t): "section %d" % t for t in np.unique(tag)}
    else:
        tag = np.asarray(sg["mat_id"])
        names = {int(k): (m.get("name") if isinstance(m, dict) and m.get("name") else "material %s" % k)
                 for k, m in sg["materials"].items()}
    ids = sorted(set(int(t) for t in tag))
    cmap = plt.get_cmap("rainbow")
    col = {t: cmap(i / max(len(ids) - 1, 1)) for i, t in enumerate(ids)}
    span = np.ptp(pts, axis=0)
    used = np.argsort(-span)
    nz = int(np.sum(span > 1e-9 * max(span.max(), 1e-300)))
    fig = plt.figure(figsize=(6.4, 4.2))
    if nz == 1:
        ax = fig.add_subplot(111)
        a = used[0]
        for c, t in zip(cells, tag):
            z = pts[c, a]
            ax.fill_between([0, 1], z.min(), z.max(), color=col[int(t)], ec="k", lw=0.3)
        ax.set_xticks([])
        ax.set_ylabel("x%d (thickness)" % (a + 1))
    elif nz == 2 or (sg["msg"] == "shell" and len(cells[0]) in (2, 3, 5) and span.min() < 1e-9 * span.max()):
        ax = fig.add_subplot(111)
        a, b = sorted(used[:2])
        if sg["msg"] == "shell" or all(len(c) in (2, 3, 5) for c in cells) and sg.get("dim", 2) != 2:
            segs = [pts[c][:, [a, b]] for c in cells]
            ax.add_collection(LineCollection(segs, colors=[col[int(t)] for t in tag], lw=1.5))
        else:
            polys = [pts[c[:4] if len(c) in (4, 8, 9) else c[:3]][:, [a, b]] for c in cells]
            ax.add_collection(PolyCollection(polys, facecolors=[col[int(t)] for t in tag], edgecolors="k",
                                             linewidths=0.15))
        ax.autoscale()
        ax.set_aspect("equal")
        ax.set_xlabel("x%d" % (a + 1))
        ax.set_ylabel("x%d" % (b + 1))
    else:
        ax = fig.add_subplot(111, projection="3d")
        if sg["msg"] == "shell":
            faces = [(tuple(c[:4] if len(c) in (4, 8, 9) else c[:3]), int(t)) for c, t in zip(cells, tag)]
        else:
            cnt = {}
            for c, t in zip(cells, tag):
                for f in _faces3(c):
                    key = tuple(sorted(f))
                    cnt.setdefault(key, [0, f, int(t)])[0] += 1
            faces = [(v[1], v[2]) for v in cnt.values() if v[0] == 1]
        ax.add_collection3d(Poly3DCollection([pts[list(f)] for f, _ in faces], facecolors=[col[t] for _, t in faces],
                                             edgecolors="k", linewidths=0.05 if len(faces) > 3000 else 0.2))
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(np.maximum(hi - lo, 1e-3 * (hi - lo).max()))
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_zlabel("x3")
    ax.legend(handles=[Patch(color=col[t], label=names.get(t, str(t))) for t in ids], loc="upper left",
              bbox_to_anchor=(1.02, 1.0), fontsize=8, frameon=False)
    os.makedirs(os.path.join(args.out, "img"), exist_ok=True)
    fn = os.path.join(args.out, "img", case["case"] + ".png")
    fig.savefig(fn, dpi=130, bbox_inches="tight")
    print("IMAGE", fn)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=("run", "render"))
    p.add_argument("--case", required=True)
    p.add_argument("--solver")
    p.add_argument("--variant")
    p.add_argument("--tag")
    p.add_argument("--n-calls", type=int, default=3)
    p.add_argument("--save-law", action="store_true")
    p.add_argument("--out", default=os.path.join(os.getcwd(), "benchmark_out"))
    a = p.parse_args()
    (run if a.what == "run" else render)(a)


if __name__ == "__main__":
    main()
