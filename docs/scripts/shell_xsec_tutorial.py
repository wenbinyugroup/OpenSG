"""Shell cross section tutorial: BAR-URC station 11 as shell line elements, writes docs/tutorials/shell_cross_section.ipynb.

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
PAGE = "shell_cross_section"


def worker(path, npz):
    """Run one yaml twice in one Python session with opensg.sg_main.run, save the 6x6 and the two times."""
    import jax
    jax.config.update("jax_enable_x64", True)
    from opensg.sg_main import run
    times = []
    for k in range(2):
        if k:
            print(MARK, flush=True)
        t = time.perf_counter()
        D = np.array(run(path)["homo"]["const_law"])
        times.append(time.perf_counter() - t)
    np.savez(npz, D=D, times=np.array(times))


def read_yaml(path):
    """Nodes, elements (0-based), element set of each element, sections and materials of an SG yaml."""
    import yaml
    d = yaml.load(open(path), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))

    def rows(v):
        return np.array([[float(t) for t in (" ".join(map(str, r)) if isinstance(r, list) else str(r))
                          .replace(",", " ").replace("[", " ").replace("]", " ").split()] for r in v])
    X, E = rows(d["nodes"]), rows(d["elements"]).astype(int) - 1
    eset = np.empty(len(E), object)
    for st in d["sets"]["element"]:
        lab = [int(v) for v in str(st["labels"]).replace("[", " ").replace("]", " ").replace(",", " ").split()]
        eset[np.array(lab) - 1] = st["name"]
    return X, E, eset, d.get("sections", []), d["materials"]


def read_K(path):
    """Timoshenko 6x6 of a VABS .K file (order F1 F2 F3 M1 M2 M3)."""
    lines = open(path).read().splitlines()
    k = next(i for i, ln in enumerate(lines) if "Timoshenko Stiffness Matrix" in ln)
    return np.array([[float(v) for v in ln.split()] for ln in lines[k + 3:k + 9]])


def figure(shell, solid, png):
    """Shell line SG coloured by layup next to the solid section coloured by material, same axes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True, sharey=True)
    X, E, es, _, _ = shell
    names = sorted(set(es), key=lambda s: int(s.split("_")[-1]))
    cmap = plt.get_cmap("rainbow", len(names))
    for k, n in enumerate(names):
        segs = [X[e[[0, 2, 1]], :2] for e, s in zip(E, es) if s == n]
        ax[0].add_collection(LineCollection(segs, colors=[cmap(k)], linewidths=2.5, label=n))
    ax[0].plot(X[:, 0], X[:, 1], "k.", ms=3)
    Xs, Es, ms, _, _ = solid
    mats = sorted(set(ms))
    cm2 = plt.get_cmap("rainbow", len(mats))
    for k, m in enumerate(mats):
        polys = [Xs[e[np.sort(np.unique(e, return_index=True)[1])], :2] for e, s in zip(Es, ms) if s == m]
        ax[1].add_collection(PolyCollection(polys, facecolors=[cm2(k)], edgecolors="k", linewidths=0.2, label=m))
    for a, lab in zip(ax, ("shell layup", "solid material")):
        a.set_aspect("equal")
        a.autoscale()
        a.set_ylabel("x2 (m)")
        a.legend(title=lab, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    ax[1].set_xlabel("x1 (m)")
    fig.tight_layout()
    fig.savefig(png, dpi=150, bbox_inches="tight")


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


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def main(repo, src, run):
    data = os.path.join(repo, "tests", "data", "tutorials")
    case = os.path.join(data, PAGE)
    files = {"shell": os.path.join(case, "shell_cross_section.yaml"),
             "solid": os.path.join(data, "tapered_segment", "tapered_segment_left.yaml")}
    gen = os.path.join(repo, "docs", "tutorials", "_generated", PAGE)
    os.makedirs(gen, exist_ok=True)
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
    out_text = open(os.path.join(run, "shell_cross_section.out")).read()
    shutil.copy(os.path.join(run, "shell_cross_section.out"), gen)
    fx_shell = np.loadtxt(os.path.join(case, "fenicsx_shell_6x6.txt"))
    fx_time = float(open(os.path.join(case, "fenicsx_shell_6x6.txt")).read().split("time_s")[1].split()[0])
    fx_solid = np.loadtxt(os.path.join(case, "fenicsx_solid_6x6.txt"))
    kpath = os.path.join(case, "seg10_left.sg.K")
    vabs = read_K(kpath) if os.path.exists(kpath) else None
    sh, so = res["shell"]["D"], res["solid"]["D"]
    np.savez(os.path.join(run, "summary.npz"), shell=sh, solid=so, fenicsx_shell=fx_shell, fenicsx_solid=fx_solid,
             vabs=vabs if vabs is not None else np.full((6, 6), np.nan))
    shell, solid = read_yaml(files["shell"]), read_yaml(files["solid"])
    figure(shell, solid, os.path.join(gen, "shell_and_solid_sections.png"))

    X, E, es, secs, mats = shell
    rows = []
    for s in sorted(secs, key=lambda s: int(s["elementSet"].split("_")[-1])):
        on = es == s["elementSet"]
        mid = X[E[on, 2], :2]
        web = np.ptp(mid[:, 0]) < 0.05
        where = ("web at x1 = %.2f m" % mid[:, 0].mean()) if web else (
            "%s wall, x1 %.2f to %.2f m" % ("upper" if mid[:, 1].mean() > 0.05 else "lower" if mid[:, 1].mean() < -0.05
                                            else "upper and lower", mid[:, 0].min(), mid[:, 0].max()))
        plies = ", ".join("%s %.4g m %g deg" % (p[0], float(p[1]), float(p[2])) for p in s["layup"])
        rows.append("| %s | %d | %s | %s | %.4g |" % (s["elementSet"], on.sum(), where, plies,
                                                    sum(float(p[1]) for p in s["layup"])))
    layup_table = ("| set | elements | location | plies (outer to inner: material, thickness, angle) | total thickness "
                   "(m) |\n|---|---|---|---|---|\n" + "\n".join(rows))
    used = {p[0] for s in secs for p in s["layup"]} | set(solid[2])
    mrows = []
    for m in mats:
        if m["name"] not in used:
            continue
        el = m["elastic"]
        mrows.append("| %s | %s | %s | %s | %g |" % (m["name"], ", ".join("%.4g" % (v / 1e9) for v in el["E"]),
                                                      ", ".join("%.4g" % (v / 1e9) for v in el["G"]),
                                                      ", ".join("%.4g" % v for v in el["nu"]), m["density"]))
    mat_table = ("| material | E1, E2, E3 (GPa) | G12, G13, G23 (GPa) | nu12, nu13, nu23 | density (kg/m^3) |\n"
                 "|---|---|---|---|---|\n" + "\n".join(mrows))
    nl = len(E)
    mesh_shell = "%d line3 shell elements (MITC line), %d nodes" % (nl, len(X))
    mesh_solid = "%d quad4 elements, %d nodes" % (len(solid[1]), len(solid[0]))
    note = ("A dash marks a term below 1/1000 of the largest term of the reference: these are coupling terms orders "
            "of magnitude smaller than the diagonal, and a percentage of them says little. Units N, N m, N m^2.")
    ref_name, ref = ("VABS (solid)", vabs) if vabs is not None else ("OpenSG FEniCSx solid", fx_solid)
    tsh, tso = res["shell"]["times"], res["solid"]["times"]
    cells = [
        md("""
# Shell cross section

The cross section of the BAR-URC wind turbine blade at station 11 (x3 = 37.931 m from the root, the left end of the
tapered segment tutorials). The walls are modeled as shells: each wall is a line of shell elements (MITC line
elements) on the outer mold line (OML), and each line element carries the layup of its wall. The SG is homogenized
to the Timoshenko beam model (6x6 stiffness). The reference is the same section meshed with 2-D solid elements, one
element through each ply, run with OpenSG and with
[OpenSG FEniCSx](https://github.com/wenbinyugroup/OpenSG-FEniCSx). For a cross section OpenSG gives the VABS result
(see the airfoil section tutorial). The shell input comes from OpenSG FEniCSx
`examples/data/Shell_1DSG/1Dshell_11.yaml`, the solid section is `examples/data/Solid_2DSG/2Dsolid_10.yaml` there
(the two files share the section x3 = 37.931 m).

Inputs, in `tests/data/tutorials/shell_cross_section/`:

- `shell_cross_section.yaml`: the shell line SG (%s). The source file has 2-node line elements. Each element is
  given a straight mid node (line3), the geometry is unchanged. `reference: 0` puts the node line on the OML and
  stacks the plies inward, as OpenSG FEniCSx does. On 18 outer-wall elements the source file gives e3 pointing out
  of the section: their e2 and e3 are reversed so that the plies of the whole outer wall lie inside the OML.
- the solid section: `tests/data/tutorials/tapered_segment/tapered_segment_left.yaml` (%s).
- reference results: `fenicsx_solid_6x6.txt` (OpenSG FEniCSx solid),
  `fenicsx_shell_6x6.txt` (OpenSG FEniCSx shell on `1Dshell_11.yaml`).

All results use the same axes: origin at x1 = x2 = 0 of the blade section, beam axis along x3, and the order
F1 F2 F3 M1 M2 M3 (extension, two shears, torsion, two bendings). No conversion is needed.
""" % (mesh_shell, mesh_solid)),
        md("""
## The SG

![shell line SG by layup and solid section by material](_generated/%s/shell_and_solid_sections.png)

Top: the shell line SG, coloured by layup, dots at the nodes. Bottom: the solid section, coloured by material.

%s

%s
""" % (PAGE, layup_table, mat_table)),
        md("""
## Run it

```console
$ opensg shell_cross_section.yaml
%s
```

The screen above is that of a second call in one Python session (`opensg.run`): the first call also compiles the
code. The output file `shell_cross_section.out`:

```text
%s
```
""" % (screen["shell"].rstrip("\n"), out_text.rstrip("\n"))),
        md("""
## Shell against solid

%s

%s

The shell model and the solid section do not hold the same amount of each material: against the solid, the shell
has 21 %% more glass_uni, 6 %% more foam and 18 %% less glass_biax, and no adhesive (0.0073 m^2 in the solid).
Carbon and glass_triax agree within 2 %%.
""" % (pct_table(ref, sh, ref_name, "OpenSG shell"), note)),
        md("""
## Shell against OpenSG FEniCSx shell

The same shell input run with OpenSG FEniCSx (`examples/2_get_beam_props_from_shell_cross_section.py`). It reads the
2-node line elements and the e3 of the source file as they are.

%s
""" % pct_table(fx_shell, sh, "OpenSG FEniCSx shell", "OpenSG shell")),
        md("""
## Times

| run | first call (s) | second call (s) |
|---|---|---|
| OpenSG shell, `opensg shell_cross_section.yaml` | %.2f | **%.2f** |
| OpenSG solid section, `opensg tapered_segment_left.yaml` | %.2f | **%.2f** |
| OpenSG FEniCSx shell (ABD of each layup and Timoshenko 6x6, after the imports) | %.2f | - |

The OpenSG times are those of a second call in one Python session. Each run used 4 threads on one node.
""" % (tsh[0], tsh[1], tso[0], tso[1], fx_time)),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                      "language": "python"},
                                       "language_info": {"name": "python", "pygments_lexer": "ipython3"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(cells):
        c["id"] = "shell-xsec-%d" % i
    json.dump(nb, open(os.path.join(repo, "docs", "tutorials", PAGE + ".ipynb"), "w"), indent=1)
    np.set_printoptions(precision=4, linewidth=200)
    print(screen["shell"])
    for name, a, b in (("shell vs ref", ref, sh), ("shell vs fx shell", fx_shell, sh),
                       ("vabs vs fx solid", fx_solid, vabs if vabs is not None else fx_solid),
                       ("opensg solid vs fx solid", fx_solid, so)):
        big = np.abs(a).max()
        print(name, " ".join("C%d%d %+.2f" % (i + 1, j + 1, 100 * (b[i, j] - a[i, j]) / abs(a[i, j]))
                             for i, j in TERMS if abs(a[i, j]) >= big / 1000))


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1], sys.argv[2], sys.argv[3])
