"""sg_main.py -- the opensg command: reads the arguments, runs the steps the yaml asks for, prints the results and
writes the files through sg_write, and saves the homogenization (<base>.npz, <base>_layups.npz) that
dehomogenization reads again instead of solving.  No physics here.
argv:           command-line arguments [case.yaml] or [--profile, case.yaml], None reads sys.argv (list of str)
path:           SG yaml (str)
prof:           time the homogenization as opensg --profile does (bool)
r:              msg_homo result of the yaml (dict)
sg:             SG dict of sg_utilities.read_sg of the yaml (dict)
write:          rewrite <base>_layups.npz when a layup of the yaml is missing from it or a saved one is unused (bool)
"""
import datetime
import hashlib
import json
import os
import time
import zipfile

import numpy as np
import jax

from opensg.sg_utilities import layup_sgs, profile, read_sg, stage, stage_table, stage_timing

PROFILE_ROWS = 25               # functions listed by "opensg --profile"
NPZ_TAG = "opensg homogenization npz 1"     # part of every fingerprint: a new tag makes every saved npz stale
_NOT_SG = (b"dehom", b"nonlinear", b"failure")    # top-level yaml blocks that do not change the homogenization
_LAWS = {(1, 0): ("Euler-Bernoulli Beam", "[eps11 kappa1 kappa2 kappa3]"),
         (1, 1): ("Timoshenko Beam", "[eps11 gam12 gam13 kappa1 kappa2 kappa3]"),
         (2, 0): ("Classical Plate", "[N11 N22 N12 M11 M22 M12]"),
         (2, 1): ("Reissner-Mindlin", "[N11 N22 N12 M11 M22 M12 Q1 Q2]"),
         (3, 0): ("Cauchy Continuum", "[11 22 33 23 13 12]")}
_USAGE = """opensg <case.yaml>             homogenization of the SG: <base>.out, <base>.ech and <base>.npz (the saved
                               homogenization, with <base>_layups.npz for a shell SG), with a dehom block the
                               local fields <base>_dehom.txt (and the ParaView files <base>_<case>.vtu and
                               <base>_<case>_gauss.vtu with vtu: true in the block), with a nonlinear block the
                               nonlinear classical beam <base>_nonlinear.txt
opensg --profile <case.yaml>   the same, timed by profile (first call, 3 steady calls, peak memory), the time of
                               each pipeline stage, then one more call under cProfile: the time of each OpenSG
                               function"""


def _yaml_keys(path, keys):
    """In:  path, keys top-level scalar keys.  Out: {key: str value} of the ones the file gives (line scan)."""
    out = {}
    with open(path) as f:
        for line in f:
            k, sep, v = line.partition(":")
            if sep and k in keys and k not in out:
                out[k] = v.split("#")[0].strip()
    return out


def _yaml_block(path, key):
    """In:  path, key.  Out: the top-level block key: of the yaml, parsed alone, None when the file has none."""
    import yaml
    lines, inside = [], False
    with open(path) as f:
        for line in f:
            if line.startswith(key + ":"):
                inside = True
            elif inside and line.strip() and line[0] not in " \t#-":
                break
            if inside:
                lines.append(line)
    return yaml.safe_load("".join(lines))[key] if lines else None


def _function_table(f, *args):
    """One call of f under cProfile: the PROFILE_ROWS OpenSG and fe_jax functions with the largest cumulative time."""
    import cProfile
    import pstats
    pr = cProfile.Profile()
    pr.enable()
    jax.block_until_ready(f(*args))
    pr.disable()
    rows = []
    for k, v in pstats.Stats(pr).stats.items():
        p = k[0].replace("\\", "/")
        i = max(p.rfind("/opensg/"), p.rfind("/fe_jax/"))
        if i >= 0:
            rows.append((v[3], v[2], v[1], "%s:%d %s" % (p[i + 1:], k[1], k[2])))
    rows = sorted(rows, reverse=True)[:PROFILE_ROWS]
    print("\n%10s %10s %8s  function (one call of %s, cumulative = with the functions it calls)"
          % ("cumul s", "own s", "calls", getattr(f, "__name__", "f")))
    for cum, own, calls, name in rows:
        print("%10.3f %10.3f %8d  %s" % (cum, own, calls, name))


def main(argv=None):
    """In:  argv [case.yaml] or [--profile, case.yaml], None reads sys.argv
    Out: exit code, the files of run() written next to the yaml."""
    import sys
    argv = sys.argv[1:] if argv is None else list(argv)
    prof = "--profile" in argv
    rest = [a for a in argv if a != "--profile"]
    if len(rest) != 1 or rest[0] in ("-h", "--help"):
        print(_USAGE)
        return 0 if rest[:1] in (["-h"], ["--help"]) else 2
    path = rest[0]
    if not os.path.exists(path):
        alt = os.path.splitext(path)[0] + ".yaml"
        raise SystemExit("no such file: %s%s" % (path, "\ndid you mean %s ?" % alt if os.path.exists(alt) else ""))
    try:
        run(path, prof)
    except ValueError as e:
        raise SystemExit("refused: %s" % e)
    return 0


def run(path, prof=False):
    """In:  path of the SG yaml, prof (time the homogenization as opensg --profile does)
    Out: {homo: msg_homo result, dehom: msg_dehom result or None, nonlinear: msg_nonlinear result or None}.
    msg_homo always (<base>.out, <base>.ech, <base>.npz, and <base>_layups.npz for msg: shell), msg_dehom when the
    yaml has a dehom block (<base>_dehom.txt, the .vtu pairs with vtu: true), msg_nonlinear when it has a nonlinear
    block (<base>_nonlinear.txt). The homogenization passes on in memory."""
    from opensg.sg_homo import msg_homo
    t_run = time.perf_counter()
    hdr = _yaml_keys(path, ("msg", "n_model", "refined", "solver", "dehom", "nonlinear", "cells", "mat_id",
                            "elements", "sections", "orientation"))
    n_model = int(hdr.get("n_model", 0) or 0)
    refined = 0 if n_model == 3 else int(hdr.get("refined", 0) or 0)
    shell = str(hdr.get("msg") or ("shell" if {"elements", "sections", "orientation"} <= set(hdr)
                                   and not {"cells", "mat_id"} & set(hdr) else "solid")).lower() == "shell"
    base, name = os.path.splitext(path)[0], os.path.basename(path)
    t0 = time.perf_counter()
    if prof:
        r, stats = profile(msg_homo, path)
        dt = stats["mean"]
        _function_table(msg_homo, path)
    else:
        r = msg_homo(path)
        dt = time.perf_counter() - t0
    stage_timing(prof)
    _write(r, path, base, dt, n_model, refined, hdr, shell)
    sg = layups = None
    with stage("writing"):
        save_homo(path, r)
        if shell:
            sg = read_sg(path)
            layups = shell_layups(path, sg, write=True)
    print("Homogenization saved in %s.npz%s (read again by dehomogenization while the SG is unchanged)"
          % (base, " and the wall layups in %s_layups.npz" % base if shell else ""))
    if prof:
        steady = dict(stats["stages"])
        steady.update(stage_timing(False))
        stage_table(stats["stages_first"], steady)
    out = dict(homo=r, dehom=None, nonlinear=None)
    if "dehom" in hdr:
        from opensg.sg_dehom import msg_dehom, read_dehom
        from opensg.sg_write import write_dehom, write_vtu
        cases = read_dehom(path)
        out["dehom"] = msg_dehom(path, homo=r if layups is None else dict(r, layups=layups), cases=cases)
        write_dehom(base + "_dehom.txt", cases, out["dehom"], name)
        print("Dehomogenization of %d load case%s stored in %s_dehom.txt"
              % (len(cases), "" if len(cases) == 1 else "s", base))
        if (_yaml_block(path, "dehom") or {}).get("vtu"):
            files = write_vtu(base + ".vtu", read_sg(path) if sg is None else sg, out["dehom"], cases)
            print("ParaView files of %d load case%s: %s ... %s"
                  % (len(files), "" if len(files) == 1 else "s", files[0][0], files[-1][1]))
    if "nonlinear" in hdr:
        from opensg.sg_nonlinear import msg_nonlinear
        from opensg.sg_write import write_nonlinear
        nl = msg_nonlinear(path, homo=r)
        out["nonlinear"] = nl
        write_nonlinear(base + "_nonlinear.txt", nl, name)
        print("Nonlinear classical beam at the macro strain [eps11 k1 k2 k3] = %s: %s after %d Newton iterations"
              % (nl["eps_bar"], "converged" if nl["converged"] else "NOT converged", len(nl["history"])))
        print("Stress resultants  [F1 M1 M2 M3]:")
        print(nl["F"])
        print("Tangent Stiffness Matrix  [eps11 kappa1 kappa2 kappa3]:")
        print(nl["C_T"])
        print("Nonlinear result stored in %s_nonlinear.txt" % base)
    print("Run time: %.2f sec" % (time.perf_counter() - t_run))
    return out


def _solver_used(solver, r, shell, path):
    """In:  solver key of the yaml, r, shell, path.  Out: the solver of the fluctuation solve, "auto" and "iterative"
    resolved as make_solver resolves them (an SG with the conductivity alone is solved by direct)."""
    from opensg.sg_solvers import ITERATIVE_DEFAULT, resolve_auto_solver
    if r.get("V0") is None:
        return "direct"
    if solver == "iterative":
        return ITERATIVE_DEFAULT
    if solver != "auto":
        return solver
    n = len(r["V0"])
    if resolve_auto_solver(n, not shell) == "direct":
        return "direct"
    return resolve_auto_solver(n, len({len(c) for c in read_sg(path)["cells"]}) == 1)


def _write(r, path, base, dt, n_model, refined, hdr, shell):
    """Prints the results of run r of path and writes <base>.out and <base>.ech (the stage "writing")."""
    from opensg.sg_write import write_conductivity_out, write_ech, write_sc_K
    name, cols = _LAWS.get((n_model, refined), ("", ""))
    model = "%s%s model" % ("msg-%s " % hdr["msg"] if hdr.get("msg") else "",
                            {1: "beam", 2: "plate", 3: "3D solid"}.get(n_model, ""))
    date = datetime.datetime.now().isoformat(timespec="seconds")
    solver = _solver_used(str(hdr.get("solver") or "auto"), r, shell, path)
    if r.get("const_law") is None:
        print("Effective thermal conductivity  [y1 y2 y3]:")
        print(r["k_eff"])
        with stage("writing"):
            write_conductivity_out(base + ".out", r["k_eff"], dt, model + ", conduction only", date, solver)
    else:
        print("%s Stiffness Matrix  %s:" % (name, cols))
        print(r["const_law"])
        with stage("writing"):
            write_sc_K(base + ".out", r["const_law"], dt, model, constants=n_model == 3, name=name,
                       cte=r.get("cte_eff"), thermal=r.get("thermal"), conductivity=r.get("k_eff"),
                       mass=r.get("mass"), date=date, solver=solver)
    if r.get("cte_eff") is not None:
        print("Effective CTE  [alpha11 alpha22 alpha33 2alpha23 2alpha13 2alpha12]:")
        print(r["cte_eff"])
    if r.get("const_law") is not None and r.get("k_eff") is not None:
        print("Effective thermal conductivity  [y1 y2 y3]:")
        print(r["k_eff"])
    if r.get("thermal") is not None:
        th = r["thermal"]
        print("Thermal stress resultants per unit temperature  [%s]:" % " ".join(th["resultant_labels"]))
        print(th["resultants"])
        print("Thermal strains per unit temperature  [%s]:" % " ".join(th["strain_labels"]))
        print(th["strains"])
    with stage("writing"):
        write_ech(base + ".ech", r.get("periodicity") or {}, os.path.basename(path))
    moved = sum(len(rep["adjusted"]) for rep in (r.get("periodicity") or {}).values())
    if moved:
        print("%d points adjusted, see %s.ech" % (moved, base))
    print("Homogenization stored in %s.out (solver %s)" % (base, solver))
    print("Time taken: %.2f sec" % dt)


# ---- the saved homogenization: <base>.npz and <base>_layups.npz

def sg_fingerprint(path):
    """In:  path.  Out: sha256 (hex) of the yaml lines that define the SG: every top-level key except the dehom,
    nonlinear and failure blocks, without comment lines, blank lines and trailing blanks."""
    h = hashlib.sha256(NPZ_TAG.encode())
    skip = False
    with open(path, "rb") as f:
        for line in f:
            s = line.rstrip()
            if not s or s.lstrip().startswith(b"#"):
                continue
            if s[:1] not in b" \t-":
                skip = s.split(b":", 1)[0].strip() in _NOT_SG
            if not skip:
                h.update(s + b"\n")
    return h.hexdigest()


def _pack(obj, arrays):
    """In:  obj (dict, list, tuple, array, numpy or Python scalar, str, None), arrays {name: array} filled here.
    Out: JSON tree of obj: dict {"d": [[key, value], ...]}, tuple {"t": [...]}, array {"a": name}, numpy scalar
    {"s": name}, the rest as itself (a Python float is written by repr, so it reads back bit for bit)."""
    if isinstance(obj, dict):
        return {"d": [[_pack(k, arrays), _pack(v, arrays)] for k, v in obj.items()]}
    if isinstance(obj, (list, tuple)):
        items = [_pack(v, arrays) for v in obj]
        return {"t": items} if isinstance(obj, tuple) else items
    if obj is None or (isinstance(obj, (bool, int, float, str)) and not isinstance(obj, np.generic)):
        return obj
    a = np.asarray(obj)
    if a.dtype == object:
        raise TypeError("the saved homogenization holds numbers and text only, got an object array")
    name = "a%d" % len(arrays)
    arrays[name] = a
    return {"s" if isinstance(obj, np.generic) else "a": name}


def _unpack(tree, z):
    """In:  tree of _pack, z the open npz.  Out: the object _pack was given (arrays as numpy arrays)."""
    if isinstance(tree, list):
        return [_unpack(v, z) for v in tree]
    if not isinstance(tree, dict):
        return tree
    if "d" in tree:
        return {_unpack(k, z): _unpack(v, z) for k, v in tree["d"]}
    if "t" in tree:
        return tuple(_unpack(v, z) for v in tree["t"])
    return z[tree["a"]] if "a" in tree else z[tree["s"]][()]


def _save_npz(path, obj):
    """In:  path, obj.  Out: None, obj written to path (uncompressed npz, no pickle), through a .part file so a
    stopped run leaves no half-written npz."""
    arrays = {}
    tree = json.dumps(_pack(obj, arrays))
    with open(path + ".part", "wb") as f:
        np.savez(f, tree=np.array(tree), **arrays)
    os.replace(path + ".part", path)


def _load_npz(path):
    """In:  path.  Out: the object of _save_npz, None when the file is missing or not one of ours."""
    if not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            return _unpack(json.loads(str(z["tree"])), z)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return None


def _digest(obj):
    """In:  obj (as _pack takes).  Out: sha256 (hex) of its structure and of the dtype, shape and bytes of its
    arrays."""
    arrays = {}
    h = hashlib.sha256((NPZ_TAG + json.dumps(_pack(obj, arrays))).encode())
    for a in arrays.values():
        a = np.ascontiguousarray(a)
        h.update(("%s%s" % (a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save_homo(path, r):
    """In:  path, r.  Out: None, <base>.npz holds r and the fingerprint of the SG part of the yaml."""
    _save_npz(os.path.splitext(path)[0] + ".npz", dict(fingerprint=sg_fingerprint(path), homo=r))


def load_homo(path):
    """In:  path.  Out: the msg_homo result saved in <base>.npz when its fingerprint is that of the yaml, else None."""
    saved = _load_npz(os.path.splitext(path)[0] + ".npz")
    if not isinstance(saved, dict) or saved.get("fingerprint") != sg_fingerprint(path):
        return None
    return saved["homo"]


def shell_layups(path, sg, write=False):
    """In:  path, sg (msg: shell), write.
    Out: per section the record of sg_dehom.layup_records (law, V0, V1, map) with its 1-D layup SG under "sg",
    read from <base>_layups.npz when the layup's fingerprint (a hash of its 1-D SG: plies, materials, reference) is
    there, else computed. A layup that several sections share is computed once."""
    from opensg.sg_dehom import layup_records
    from opensg.sg_homo import REFERENCE_DEFAULT
    lams = layup_sgs(sg, float(sg["header"].get("reference", REFERENCE_DEFAULT)))
    keys = [_digest(lam) for lam in lams]
    f = os.path.splitext(path)[0] + "_layups.npz"
    saved = _load_npz(f)
    saved = saved if isinstance(saved, dict) else {}
    new = [k for k, key in enumerate(keys) if key not in saved and key not in keys[:k]]
    recs = dict(saved)
    for k, rec in zip(new, layup_records([lams[k] for k in new])):
        recs[keys[k]] = dict(rec, sg=lams[k])
    if write and (new or set(saved) != set(keys)):
        _save_npz(f, {key: recs[key] for key in dict.fromkeys(keys)})
    return [recs[key] for key in keys]
