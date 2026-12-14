"""Tapered shell segment tutorial: runs the shell segment, the solid segment and the two solid end faces, writes
docs/tutorials/tapered_shell_segment.ipynb.

Parameters
----------
repo : str
    Checkout whose docs and tests/data/tutorials are read and written.
src : str
    Folder holding the opensg package that is run (the src folder of a checkout).
run : str
    Run folder, emptied and filled with the yaml copies and the outputs.
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import time

assert struct.calcsize("P") == 8
import numpy as np  # noqa: E402

MARK = "@@ second call @@"          # the page shows the second call of one Python session
TERMS = [(i, j) for i in range(6) for j in range(i, 6)]
NAMES = ["F1", "F2", "F3", "M1", "M2", "M3"]


def worker(path, npz):
    """Run one yaml twice in one Python session with opensg.sg_main.run, save the 6x6, the shell end sections
    and the times."""
    import jax
    jax.config.update("jax_enable_x64", True)
    from opensg import sg_homo as H
    from opensg.sg_main import run
    ends, tend = [], []
    orig = H.homo_shell

    def wrap(sg, *a):
        t = time.perf_counter()
        r = orig(sg, *a)
        ends.append(np.array(r["const_law"]))     # inner calls end first: left end, right end, then the segment
        tend.append(time.perf_counter() - t)
        return r

    H.homo_shell = wrap
    times = []
    for k in range(2):
        ends.clear()
        tend.clear()
        if k:
            print(MARK, flush=True)
        t = time.perf_counter()
        D = np.array(run(path)["homo"]["const_law"])
        times.append(time.perf_counter() - t)
    out = dict(D=D, times=np.array(times))
    if len(ends) >= 3:
        out.update(endL=ends[0], endR=ends[1], tend=np.array(tend[:2]))
    np.savez(npz, **out)


def mesh_line(path):
    """'N <type> elements, M nodes.' from a yaml."""
    nodes = elems = 0
    nper, block = None, None
    for ln in open(path):
        if not ln.startswith((" ", "-")):
            block = ln.split(":")[0]
        elif block == "nodes" and ln.lstrip().startswith("- "):
            nodes += 1
        elif block == "elements" and ln.lstrip().startswith("- "):
            elems += 1
            if nper is None:
                nper = len(ln.strip()[2:].strip("[]").replace(",", " ").split())
    kind = {4: "quad4", 8: "hex8"}[nper]
    if kind == "quad4" and "msg: shell" in open(path).read(200):
        kind = "MITC4+ quad4 shell"
    return "%s %s elements, %s nodes" % (format(elems, ","), kind, format(nodes, ","))


def ring_lines(path):
    """Mesh lines of the two end sections of a shell segment: the quad edges on the end planes (line2)."""
    xyz, quads, block = [], [], None
    for ln in open(path):
        if not ln.startswith((" ", "-")):
            block = ln.split(":")[0]
        elif block in ("nodes", "elements") and ln.lstrip().startswith("- "):
            v = ln.strip()[2:].strip("[]").replace(",", " ").split()
            (xyz if block == "nodes" else quads).append([float(s) for s in v])
    z = np.array(xyz)[:, 2]
    quads = np.array(quads, dtype=int) - 1
    out = {}
    for key, z0 in (("shell_left", z.min()), ("shell_right", z.max())):
        on = np.abs(z - z0) < 0.02                      # the end nodes lie within 0.02 m of the end plane
        edges = {tuple(sorted((q[k], q[(k + 1) % 4]))) for q in quads for k in range(4)
                 if on[q[k]] and on[q[(k + 1) % 4]]}
        out[key] = "%d line2 shell elements, %d nodes" % (len(edges), len({n for e in edges for n in e}))
    return out


def short(path):
    """Header, three nodes, two elements and the first section and material of a yaml."""
    lines = open(path).read().splitlines()
    out, k = [], 0
    while k < len(lines):
        ln = lines[k]
        if ln.startswith(("nodes:", "elements:")):
            out += lines[k:k + 3] + ["..."]
        elif ln.startswith("sections:"):
            out += lines[k:k + 7] + ["..."]
        elif ln.startswith("materials:"):
            out += lines[k:k + 3] + ["  ..."]
        elif not ln.startswith((" ", "-")):
            out.append(ln if len(ln) < 100 else ln[:60] + " ...")
        k += 1
    return "\n".join(out)


def g(v):
    return "%.4e" % v


def pct_table(ref, val, ref_name, val_name):
    """All 21 unique terms: reference, value, % difference (dash below 1/1000 of the largest reference term)."""
    big = np.abs(ref).max()
    rows = []
    for i, j in TERMS:
        p = "-" if abs(ref[i, j]) < big / 1000 else "%+.2f" % (100 * (val[i, j] - ref[i, j]) / abs(ref[i, j]))
        rows.append("| C%d%d | %s | %s | %s |" % (i + 1, j + 1, g(ref[i, j]), g(val[i, j]), p))
    return ("| term | %s | %s | %% difference |\n|---|---|---|---|\n" % (ref_name, val_name)) + "\n".join(rows)


def max_pct(ref, val):
    big = np.abs(ref).max()
    return max(100 * abs(val[i, j] - ref[i, j]) / abs(ref[i, j]) for i, j in TERMS if abs(ref[i, j]) >= big / 1000)


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def main(repo, src, run):
    data = os.path.join(repo, "tests", "data", "tutorials")
    files = {"shell": os.path.join(data, "tapered_shell_segment", "tapered_shell_segment.yaml"),
             "solid": os.path.join(data, "tapered_segment", "tapered_segment.yaml"),
             "left": os.path.join(data, "tapered_segment", "tapered_segment_left.yaml"),
             "right": os.path.join(data, "tapered_segment", "tapered_segment_right.yaml")}
    fig = os.path.join(repo, "docs", "tutorials", "_generated", "tapered_shell_segment", "taper_pair_10_11.png")
    os.makedirs(os.path.dirname(fig), exist_ok=True)       # the figure is kept with the inputs
    shutil.copy(os.path.join(data, "tapered_shell_segment", os.path.basename(fig)), fig)
    shutil.rmtree(run, ignore_errors=True)
    os.makedirs(run)
    env = dict(os.environ, PYTHONPATH=os.path.abspath(src))
    res, screen = {}, {}
    for key, path in files.items():          # one after the other: the times are not shared with other runs
        shutil.copy(path, run)
        name = os.path.basename(path)
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", name, key + ".npz"], cwd=run,
                           env=env, capture_output=True, text=True)
        open(os.path.join(run, key + ".log"), "w").write(p.stdout + p.stderr)
        assert p.returncode == 0, p.stderr[-2000:]
        screen[key] = p.stdout.partition(MARK + "\n")[2]
        res[key] = dict(np.load(os.path.join(run, key + ".npz")))
        print(key, res[key]["times"], flush=True)
    ref = {}
    for ln in open(os.path.join(data, "tapered_segment", "fenicsx_segment_10.txt")):
        if ln[:1] == "C":
            ref[ln.split()[0]] = float(ln.split()[1])
    fx = np.zeros((6, 6))
    for i, j in TERMS:
        fx[i, j] = fx[j, i] = ref["C%d%d" % (i + 1, j + 1)]
    sh, so = res["shell"], res["solid"]
    np.savez(os.path.join(run, "summary.npz"), shell=sh["D"], solid=so["D"], shell_left=sh["endL"],
             shell_right=sh["endR"], solid_left=res["left"]["D"], solid_right=res["right"]["D"], fenicsx=fx)
    mesh = {k: mesh_line(v) for k, v in files.items()}
    mesh.update(ring_lines(files["shell"]))
    t = {k: res[k]["times"] for k in res}
    note = ("The table lists all 21 unique terms (units N, m). A dash marks a term below 1/1000 of the largest term "
            "of the reference: these are coupling terms orders of magnitude smaller than the diagonal, and a "
            "percentage of them says little.")
    second = ("The times are those of a second call in one Python session (`opensg.run`): the first call of a "
              "session loads and compiles the JAX kernels.")
    cells = [
        md("""
# Tapered shell segment

A tapered segment of the BAR-URC blade, segments 10 and 11, span z 37.93 to 41.38 m (beam axis = mesh z), modeled
two ways: a shell model (surface elements, MITC4+ quads, the layups of
[OpenSG FEniCSx](https://github.com/wenbinyugroup/OpenSG-FEniCSx) `examples/data/Shell_3D_Taper/BAR_URC_numEl_52_segment_11.yaml`)
and a solid model (hex8, `examples/data/Solid_3DSG/bar_urc_npl_1_ar_5-segment_10.yaml` of the same repository).
Both give the Timoshenko beam 6x6 stiffness of the segment (homogenization only).

The tapered route: each end of the segment is solved first as its own cross-section, and the end solutions are
imposed on the segment. So the page compares the two ends first, then the segment.
"""),
        md("""
## Inputs

The shell segment, `tapered_shell_segment.yaml` in
[`tests/data/tutorials/tapered_shell_segment`](https://github.com/wenbinyugroup/OpenSG/tree/main/tests/data/tutorials/tapered_shell_segment)
(node and element numbers start at 1). Mesh: %s. The yaml, shortened (units N, m, Pa):

```yaml
%s
```

The solid side reuses the inputs of the {doc}`tapered_segment` tutorial, folder
[`tests/data/tutorials/tapered_segment`](https://github.com/wenbinyugroup/OpenSG/tree/main/tests/data/tutorials/tapered_segment):

| file | what | mesh |
|---|---|---|
| `tapered_segment.yaml` | solid segment | %s |
| `tapered_segment_left.yaml` | solid left end face, z = 37.93 m | %s |
| `tapered_segment_right.yaml` | solid right end face, z = 41.38 m | %s |
| `fenicsx_segment_10.txt` | OpenSG FEniCSx 6x6 of the solid segment | - |

Rows of the figure: left end solid and shell, right end solid and shell, the tapered segment solid and shell, the
solid colored by material and the shell colored by layup.

![BAR-URC segment 10/11, solid and shell](_generated/tapered_shell_segment/taper_pair_10_11.png)
""" % (mesh["shell"], short(files["shell"]), mesh["solid"], mesh["left"], mesh["right"])),
        md("""
Shell layups, plies listed from the first ply (material / thickness m / angle deg). Trailing edge = x min, leading
edge = x max.

| set | elements | location | plies | total thickness (m) |
|---|---|---|---|---|
| layup_0 | 280 | trailing edge glass_uni strip, both surfaces, x -2.41 to -1.89 m | glass_triax / 0.005 / 0<br>glass_uni / 0.01 / 0<br>glass_triax / 0.003 / 0 | 0.018 |
| layup_1 | 245 | -y surface panel, x -1.68 to -0.12 m | glass_triax / 0.005 / 0<br>medium_density_foam / 0.048 / 0<br>glass_triax / 0.003 / 0 | 0.056 |
| layup_2 | 490 | spar caps, both surfaces, x 0.05 to 0.91 m | glass_triax / 0.005 / 0<br>carbon_uni_industry_baseline / 0.04 / 0<br>glass_triax / 0.003 / 0 | 0.048 |
| layup_3 | 210 | -y surface panel next to the leading edge, x 1.07 to 2.06 m | glass_triax / 0.005 / 0<br>medium_density_foam / 0.067 / 0<br>glass_triax / 0.003 / 0 | 0.075 |
| layup_4 | 140 | leading edge glass_uni strip, both surfaces, x 1.98 to 2.11 m | glass_triax / 0.005 / 0<br>glass_uni / 0.005 / 0<br>glass_triax / 0.003 / 0 | 0.013 |
| layup_5 | 210 | +y surface panel next to the leading edge, x 1.09 to 2.07 m | glass_triax / 0.005 / 0<br>medium_density_foam / 0.038 / 0<br>glass_triax / 0.003 / 0 | 0.046 |
| layup_6 | 245 | +y surface panel, x -1.66 to -0.14 m | glass_triax / 0.005 / 0<br>medium_density_foam / 0.077 / 0<br>glass_triax / 0.003 / 0 | 0.085 |
| layup_7 | 210 | shear web at x = 0.96 m | glass_biax / 0.002 / 0<br>medium_density_foam / 0.052 / 0<br>glass_biax / 0.002 / 0 | 0.056 |
| layup_8 | 210 | shear web at x = 0.00 m | glass_biax / 0.002 / 0<br>medium_density_foam / 0.03 / 0<br>glass_biax / 0.002 / 0 | 0.034 |

Materials, the same values in the shell and the solid yaml (E and G in Pa, density in kg/m^3). Adhesive is in the
solid only, no shell layup uses it. The shell yaml also lists Gelcoat, resin and steel, which no layup uses.

| material | E1 | E2 | E3 | G12 | G13 | G23 | nu12 | nu13 | nu23 | density |
|---|---|---|---|---|---|---|---|---|---|---|
| Adhesive | 3.9e+09 | 3.9e+09 | 3.9e+09 | 1.5e+09 | 1.5e+09 | 1.5e+09 | 0.3 | 0.3 | 0.3 | 1100 |
| glass_biax | 1.10231e+10 | 1.10231e+10 | 1.60477e+10 | 1.32314e+10 | 3.48748e+09 | 3.48748e+09 | 0.688074 | 0.117173 | 0.117173 | 1940 |
| glass_triax | 2.82114e+10 | 1.62388e+10 | 1.58355e+10 | 8.24822e+09 | 3.49124e+09 | 3.49124e+09 | 0.497511 | 0.18091 | 0.27481 | 1940 |
| glass_uni | 4.37e+10 | 1.65e+10 | 1.545e+10 | 3.265e+09 | 3.495e+09 | 3.48e+09 | 0.262 | 0.264 | 0.35 | 1940 |
| medium_density_foam | 1.425e+08 | 1.425e+08 | 1.425e+08 | 5.4e+07 | 5.4e+07 | 5.4e+07 | 0.3194 | 0.3194 | 0.3194 | 130 |
| carbon_uni_industry_baseline | 1.57599e+11 | 9.1e+09 | 9.1e+09 | 4.131e+09 | 4.131e+09 | 2.689e+09 | 0.3133 | 0.3133 | 0.47066 | 1600 |

Wall area of each material at the two ends (m^2): shell = edge length x ply thickness over the end ring, solid =
area of the end face elements.

| material | left shell | left solid | left shell/solid | right shell | right solid | right shell/solid |
|---|---|---|---|---|---|---|
| Adhesive | 0 | 0.007327 | 0 | 0 | 0.006851 | 0 |
| carbon_uni_industry_baseline | 0.077251 | 0.076734 | 1.007 | 0.077255 | 0.076698 | 1.007 |
| glass_biax | 0.007914 | 0.009650 | 0.820 | 0.007507 | 0.009134 | 0.822 |
| glass_triax | 0.076424 | 0.075333 | 1.014 | 0.073363 | 0.072002 | 1.019 |
| glass_uni | 0.013408 | 0.011052 | 1.213 | 0.013390 | 0.010421 | 1.285 |
| medium_density_foam | 0.443672 | 0.416810 | 1.064 | 0.417923 | 0.389231 | 1.074 |
| total | 0.618670 | 0.596905 | 1.036 | 0.589437 | 0.564338 | 1.044 |
"""),
        md("""
## The two ends

The shell segment solves its two end sections first. Below, each shell end section against the solid end face
(`opensg tapered_segment_left.yaml`, `opensg tapered_segment_right.yaml`), %% = shell vs solid. For a cross-section
OpenSG gives the VABS result (see {doc}`airfoil_section`), and on these two end faces it agrees with OpenSG FEniCSx
to 5e-4 %%.

{note}

### Left boundary, z = 37.93 m

Mesh: solid end face %s, shell end section %s. Figure rows 1 (solid | shell).

%s

### Right boundary, z = 41.38 m

Mesh: solid end face %s, shell end section %s. Figure rows 2 (solid | shell).

%s
""".replace("{note}", note) % (mesh["left"], mesh["shell_left"],
                               pct_table(res["left"]["D"], sh["endL"], "solid", "shell"),
                               mesh["right"], mesh["shell_right"],
                               pct_table(res["right"]["D"], sh["endR"], "solid", "shell"))),
        md("""
## The tapered segment

Mesh: solid segment %s, shell segment %s. Figure row 3 (solid | shell).

The shell segment against the solid segment, %% = shell vs solid. The solid segment agrees with OpenSG FEniCSx
(`fenicsx_segment_10.txt`) to %.3f %% at most over the terms above 1/1000 of the largest.

%s

%s
""" % (mesh["solid"], mesh["shell"], max_pct(fx, so["D"]), note, pct_table(so["D"], sh["D"], "solid", "shell"))),
        md("""
## The shell and solid walls

The two models do not hold the same amount of each material in the wall (the area table above, both ends): the
shell has 21 to 29 %% more glass_uni, 6 to 7 %% more foam and 18 %% less glass_biax, and no adhesive, which takes
0.0069 to 0.0073 m^2 in the solid. Carbon and glass_triax agree within 2 %%, the total wall area is 3.6 to 4.4 %%
larger in the shell. Measured C11, shell vs solid: %+.2f %% at the left end, %+.2f %% at the right end, %+.2f %%
for the segment.
""" % tuple(100 * (a[0, 0] - b[0, 0]) / b[0, 0] for a, b in ((sh["endL"], res["left"]["D"]),
                                                           (sh["endR"], res["right"]["D"]), (sh["D"], so["D"])))),
        md("""
## Times

| run | first call (s) | second call (s) |
|---|---|---|
| shell segment, `opensg tapered_shell_segment.yaml` | %.2f | **%.2f** |
| shell end sections, both, inside the shell segment call | - | **%.2f** |
| solid segment, `opensg tapered_segment.yaml` | %.2f | **%.2f** |
| solid left end face, `opensg tapered_segment_left.yaml` | %.2f | **%.2f** |
| solid right end face, `opensg tapered_segment_right.yaml` | %.2f | **%.2f** |

%s Each run used 4 threads on one node.
""" % (t["shell"][0], t["shell"][1], sh["tend"].sum(), t["solid"][0], t["solid"][1], t["left"][0], t["left"][1],
       t["right"][0], t["right"][1], second)),
        md("""
## Run it

```console
$ opensg tapered_shell_segment.yaml
$ opensg tapered_segment.yaml
$ opensg tapered_segment_left.yaml
$ opensg tapered_segment_right.yaml
```

Each command writes `<name>.out` with the 6x6. The screen of the shell segment (second call):

```console
$ opensg tapered_shell_segment.yaml
%s
```
""" % screen["shell"].rstrip("\n")),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                      "language": "python"},
                                       "language_info": {"name": "python", "pygments_lexer": "ipython3"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(cells):
        c["id"] = "tapered-shell-%d" % i
    json.dump(nb, open(os.path.join(repo, "docs", "tutorials", "tapered_shell_segment.ipynb"), "w"), indent=1)
    np.set_printoptions(precision=4, linewidth=200)
    print(screen["shell"])


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1], sys.argv[2], sys.argv[3])
