"""code_map.py -- the code map page of the docs (docs/reference/code_map.md) from a graphify code graph of OpenSG.

graph:   graph.json written by `graphify extract <tree> --code-only` on a tree holding src/ and tests/ (path)
tree:    that tree, read again for the functions a body names without calling them directly (path)
out:     the page to write (path)
report:  optional text file for the developers: functions without callers, private names used across modules (path)
"""
import ast
import collections
import json
import os
import re
import struct
import sys

assert struct.calcsize("P") == 8

SKIP = {"stage", "InputError", "MeshError", "SolverError", "OpenSGError", "warn", "_step", "check_header",
        "_yaml_keys", "_yaml_block", "_top_block", "unit_scale", "scale_back", "element", "knum", "_table", "_pack",
        "_unpack", "profile", "stage_timing", "stage_table", "_function_table", "direction_line"}
STEPS = [
    ("The opensg command", "sg_main.run", 1,
     "`opensg case.yaml [D | F]` calls `run(path, mode)`. Mode H (no letter) homogenizes and saves the result, D "
     "dehomogenizes, F runs the failure analysis. D and F read the saved homogenization."),
    ("Homogenization", "sg_homo.msg_homo", 1,
     "`msg_homo` reads the yaml and dispatches on `msg` to the solid route or the shell route. Each route builds the "
     "element batches, the constraint rows and the kernel columns, solves the KKT system once and forms the "
     "constitutive law."),
    ("Solid route", "sg_homo.homo_solid", 1,
     "The solid route: periodicity check, element tables, the system columns of the operators, the solve, the law "
     "algebra (classical, Timoshenko, Reissner-Mindlin), the thermal and mass blocks."),
    ("Shell route", "sg_homo.homo_shell", 1,
     "The shell route: the layup SGs of the walls (1D solid SGs), the wall strips and junctions, the shell system, "
     "the solve and the law. A segment that is not periodic along the beam axis solves its two ends first as short "
     "periodic strips (segment_end_strips) and prescribes their fields on the segment, as the solid route does."),
    ("Dehomogenization", "sg_dehom.msg_dehom", 1,
     "`msg_dehom` turns each load case into macro strains, then recovers the local strain and stress, by the solid "
     "route or by the two-step shell route (wall resultants, then the plies)."),
    ("Failure", "sg_failure.msg_failure", 1,
     "`msg_failure` recovers the stresses of each load case through `msg_dehom`, rotates them to the material axes "
     "and evaluates the criterion of each material: the failure index and strength ratio, the first-failure loads "
     "and the failure envelope."),
    ("Solvers", "sg_solvers.make_solver", 1,
     "One solver interface: the direct solvers (PARDISO, SuperLU) and the conjugate-gradient solvers with an "
     "algebraic-multigrid or a Chebyshev preconditioner."),
]


def load(path):
    g = json.load(open(path))
    nodes = {n["id"]: n for n in g["nodes"]}
    calls = collections.defaultdict(set)
    callers = collections.defaultdict(set)
    imports = collections.defaultdict(set)
    for e in g["links"]:
        a, b = nodes.get(e["source"]), nodes.get(e["target"])
        if a is None or b is None:
            continue
        if e["relation"] in ("calls", "indirect_call"):
            calls[a["id"]].add(b["id"])
            callers[b["id"]].add(a["id"])
        if e["relation"] in ("imports", "imports_from"):
            imports[a.get("source_file", "")].add(b.get("source_file", ""))
    return nodes, calls, callers, imports


def add_references(tree, nodes, calls, callers, imports):
    """Add a call link for every opensg function a function body names (dispatch through a variable included), and
    every opensg import, those inside functions included."""
    where = {(n["source_file"], name(n)): k for k, n in nodes.items() if is_src(n)}
    for root, _, files in os.walk(os.path.join(tree, "src", "opensg")):
        for fname in files:
            if not fname.endswith(".py"):
                continue
            rel = os.path.relpath(os.path.join(root, fname), tree).replace(os.sep, "/")
            mod = ast.parse(open(os.path.join(root, fname)).read())
            known = {nm: rel for (f, nm) in where if f == rel}
            for imp in ast.walk(mod):
                if isinstance(imp, ast.ImportFrom) and (imp.module or "").startswith("opensg"):
                    src = "src/" + imp.module.replace(".", "/") + ".py"
                    if not os.path.exists(os.path.join(tree, src)):
                        src = src[:-3] + "/__init__.py"
                    if src != rel:
                        imports[rel].add(src)
                    for a in imp.names:
                        if (src, a.name) in where:
                            known[a.asname or a.name] = (src, a.name)
            for fn in mod.body:
                if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or (rel, fn.name) not in where:
                    continue
                a = where[(rel, fn.name)]
                for x in ast.walk(fn):
                    if isinstance(x, ast.Name) and x.id in known and x.id != fn.name:
                        hit = known[x.id]
                        b = where.get(hit) if isinstance(hit, tuple) else where.get((rel, x.id))
                        if b is not None:
                            calls[a].add(b)
                            callers[b].add(a)


def is_src(n):
    return n.get("source_file", "").startswith("src/opensg/") and n.get("_callable")


def module(n):
    return n["source_file"][len("src/"):-3].replace("/", ".").replace(".__init__", "")


def name(n):
    return n["label"].rstrip("()").split(".")[-1]


def find(nodes, dotted):
    mod, fn = dotted.rsplit(".", 1)
    hit = [n for n in nodes.values() if is_src(n) and name(n) == fn and module(n).endswith(mod)]
    if len(hit) != 1:
        raise SystemExit("entry %s: %d matches" % (dotted, len(hit)))
    return hit[0]["id"]


def walk(entry, depth, nodes, calls, public=False):
    seen, edges, front = {entry}, set(), [entry]
    for _ in range(depth):
        nxt = []
        for a in front:
            for b in sorted(calls[a]):
                nb = nodes[b]
                if not is_src(nb) or name(nb) in SKIP or b == a or (public and name(nb).startswith("_")):
                    continue
                edges.add((a, b))
                if b not in seen:
                    seen.add(b)
                    nxt.append(b)
        front = nxt
    return seen, edges


def module_table(tree, imports):
    """One row per module of src/opensg: its role (the first docstring line) and the opensg modules it imports."""
    def short(f):
        return f[len("src/opensg/"):-3].replace("/__init__", "").replace("__init__", "opensg")

    rows = ["| module | role | imports from opensg |", "|---|---|---|"]
    mods = sorted(f for f in {f for f in imports} | {t for v in imports.values() for t in v}
                  if f.startswith("src/opensg/"))
    for f in mods:
        doc = ast.get_docstring(ast.parse(open(os.path.join(tree, f)).read())) or ""
        role = doc.splitlines()[0] if doc else ""
        role = role.split(" -- ", 1)[1] if " -- " in role else role
        uses = ", ".join("`%s`" % short(t) for t in sorted(imports.get(f, ())) if t.startswith("src/opensg/"))
        rows.append("| `%s` | %s | %s |" % (short(f), role.replace("|", "/"), uses or "-"))
    return "\n".join(rows)


# architecture: (box id, module, functions, what the box does); the arrows are the data path; CHECK lists the calls
# behind them, each verified in the graph (a missing one stops the page build)
ARCH_HOMO = [
    ("Y", "", [], "SG yaml"),
    ("R", "sg_utilities", ["read_sg"], "nodes, elements, materials, header"),
    ("M", "sg_mesh", ["build_batches", "type_groups", "sg_measure"], "element batches, SG measure"),
    ("C", "sg_constraints", ["detect_periodicity", "periodic_remap", "rigid_body_rows", "boundary_values"],
     "periodic map, Lagrange rows, boundary SG values"),
    ("G", "sg_gamma", ["_grad_rows", "_macro_Ge", "_operator_rows"], "MSG strain operators"),
    ("A", "sg_assembly", ["solid_system", "element_tables", "system_columns"], "element stiffness and the operator columns"),
    ("S", "sg_solvers", ["make_solver"], "one KKT solve: V0, then V1"),
    ("L", "sg_constitutive", ["classical", "timoshenko", "rm_plate_law", "mass_law"], "constitutive law"),
    ("W", "sg_main, sg_write", ["save_homo", "write_sc_K"], ".out, .ech, .npz"),
]
ARCH_DEHOM = [
    ("D", "sg_dehom", ["macro_states", "dehom_solid", "dehom_shell"],
     "macro strains of the load cases, local strain and stress"),
    ("F", "sg_failure", ["msg_failure"], "failure index, strength ratio, first failure, envelope"),
    ("O", "sg_write", ["write_dehom", "write_failure"], "_dehom.txt, VTU, _failure.txt"),
]
ARCH_EDGES = [("Y", "R"), ("R", "M"), ("R", "C"), ("M", "A"), ("G", "A"), ("A", "S"), ("C", "S"), ("S", "L"),
              ("L", "W"), ("W", "D"), ("M", "D"), ("C", "D"), ("D", "F"), ("D", "O"), ("F", "O")]
CHECK = [("sg_homo.msg_homo", "read_sg"), ("sg_homo.homo_solid", "build_batches"),
         ("sg_homo.homo_solid", "detect_periodicity"), ("sg_homo.homo_solid", "periodic_remap"),
         ("sg_homo.homo_solid", "rigid_body_rows"), ("sg_homo.homo_solid", "solid_system"),
         ("sg_assembly.element_tables", "_grad_rows"), ("sg_assembly.element_tables", "_macro_Ge"),
         ("sg_homo.homo_solid", "make_solver"), ("sg_homo.homo_solid", "classical"),
         ("sg_homo.homo_solid", "timoshenko"), ("sg_main.run", "save_homo"),
         ("sg_dehom.dehom_solid", "macro_states"), ("sg_dehom.dehom_solid", "build_batches"),
         ("sg_dehom.dehom_solid", "periodic_remap"), ("sg_failure.msg_failure", "msg_dehom"),
         ("sg_main.run", "write_dehom"), ("sg_main.run", "write_failure")]


def architecture(nodes, calls):
    """The data path of homogenization and dehomogenization, module by module, every call behind it checked."""
    for caller, callee in CHECK:
        if not any(name(nodes[b]) == callee for b in calls[find(nodes, caller)]):
            raise SystemExit("architecture: %s does not call %s in the graph" % (caller, callee))

    def box(b):
        key, mod, fns, what = b
        if not mod:
            return '    %s(["%s"])' % (key, what)
        return '    %s["<b>%s</b><br/><i>%s</i><br/>%s"]' % (key, mod, what, "<br/>".join(fns))

    lines = ["```{mermaid}", "%%{init: {\"themeVariables\": {\"fontSize\": \"22px\"}}}%%", "flowchart LR",
             '  subgraph H["Homogenization: opensg case.yaml"]']
    lines += [box(b) for b in ARCH_HOMO]
    lines += ["  end", '  subgraph DF["Dehomogenization and failure: opensg case.yaml D, F"]']
    lines += [box(b) for b in ARCH_DEHOM]
    lines += ["  end"]
    lines += ["  %s --> %s" % e for e in ARCH_EDGES]
    lines += ["```"]
    return "\n".join(lines)


def module_boxes(entry, seen, nodes):
    """One box per module with the functions of the step in it, an arrow from the entry to each box."""
    by_mod = collections.defaultdict(list)
    for k in seen:
        if k != entry:
            by_mod[module(nodes[k])].append(name(nodes[k]))
    lines = ["```{mermaid}", "flowchart LR", '  e["%s"]' % name(nodes[entry])]
    for i, m in enumerate(sorted(by_mod)):
        fns = sorted(set(by_mod[m]))
        lines.append('  m%d["<b>%s</b><br/>%s"]' % (i, m.replace("opensg.", ""), "<br/>".join(fns)))
        lines.append("  e --> m%d" % i)
    lines += ["  style e stroke-width:3px", "```"]
    return "\n".join(lines)


def report(nodes, calls, callers, path):
    out = ["# Functions of src/opensg without a caller in src or tests (graphify calls links)", ""]
    for k, n in sorted(nodes.items(), key=lambda kv: (kv[1].get("source_file", ""), kv[1]["label"])):
        if not is_src(n) or n.get("_callable_class"):
            continue
        who = [nodes[c] for c in callers[k]]
        if not who and name(n) not in ("main",):
            out.append("- %s %s %s" % (n["source_file"], n.get("source_location", ""), name(n)))
    out += ["", "# Private names (leading _) called from another module", ""]
    for k, n in sorted(nodes.items(), key=lambda kv: kv[1]["label"]):
        if is_src(n) and name(n).startswith("_"):
            other = sorted({nodes[c]["source_file"] for c in callers[k]
                            if nodes[c].get("source_file") != n["source_file"]})
            if other:
                out.append("- %s.%s used in %s" % (module(n), name(n), ", ".join(other)))
    open(path, "w").write("\n".join(out) + "\n")


def main(argv):
    graph, tree, out = argv[1], argv[2], argv[3]
    nodes, calls, callers, imports = load(graph)
    add_references(tree, nodes, calls, callers, imports)
    page = ["# Code map", "",
            "How the code of `src/opensg` fits together, drawn from a code graph of the source (graphify, built "
            "from the Python syntax tree) and checked against it. The {doc}`Python API <../api>` describes each "
            "function.", "",
            "## Architecture", "",
            "The data path of one SG, one box per module with its main functions. Homogenization reads the SG, "
            "builds the element batches and the constraints (periodic map, Lagrange rows), assembles the element "
            "stiffness with the MSG strain operators, solves one KKT system for the fluctuations V0 (and V1 for the "
            "refined models) and forms the constitutive law. It saves the result in `<base>.npz`. Dehomogenization "
            "takes V0 and V1 from there, with the same element batches and periodic map, and recovers the local "
            "strain and stress of each load case without a new solve. The failure analysis evaluates the criteria "
            "on those stresses. `homo_solid` and `homo_shell` (`sg_homo`) call the homogenization steps in turn, "
            "`dehom_solid` and `dehom_shell` (`sg_dehom`) the dehomogenization steps.", "",
            architecture(nodes, calls), "",
            "The sections below open each step: the entry function in a bold box and, one box per module, the "
            "public functions it calls. Private helpers and the helpers for timing, errors and number formats are "
            "left out.", ""]
    for title, dotted, depth, text in STEPS:
        entry = find(nodes, dotted)
        seen, _ = walk(entry, depth, nodes, calls, public=True)
        page += ["## " + title, "", text, "", module_boxes(entry, seen, nodes), ""]
    page += ["## Modules", "",
             "Each module of `src/opensg`, its role and the opensg modules it imports (at the top of the file or "
             "inside a function). The finite-element core `fe_jax` is imported by `sg_mesh`, `sg_elements`, "
             "`sg_assembly`, `sg_nonlinear` and `sg_solvers/cg_cheb`.", "",
             module_table(tree, imports), ""]
    open(out, "w").write(re.sub(r"\b([123])-D\b", r"\1D", "\n".join(page)))   # 1D, 2D, 3D on the page
    if len(argv) > 4:
        report(nodes, calls, callers, argv[4])
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv)
