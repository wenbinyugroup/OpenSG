"""sg_main.py -- the opensg command and run(yaml).

argv:           arguments [case.yaml], [case.yaml, D], [folder] or [--profile, case.yaml], None reads sys.argv (list of str)
path:           SG yaml (str)
prof:           time the homogenization as opensg --profile does (bool)
homo:           msg_homo result of the yaml (Result)
sg:             SG of sg_utilities.read_sg of the yaml (sg_types.SG)
write:          rewrite <base>_layups.npz when a layup of the yaml is missing from it or a saved one is unused (bool)
"""
import datetime
import hashlib
import json
import os
import time
import zipfile

import warnings


import numpy as np
import jax

from opensg.sg_errors import InputError
from opensg.sg_utilities import check_header, layup_sgs, msg_batch, profile, read_sg, stage, stage_table, stage_timing

PROFILE_ROWS = 25               # functions listed by "opensg --profile"
NPZ_TAG = "opensg homogenization npz 1"     # part of every fingerprint: a new tag makes every saved npz stale
NPZ_FORMAT = 1                  # layout number stored in every saved npz: another number is recomputed, never read
_NOT_SG = (b"dehom", b"nonlinear", b"failure")    # top-level yaml blocks that do not change the homogenization
_LAWS = {(1, 0): ("Euler-Bernoulli Beam", "[eps11 kappa1 kappa2 kappa3]"),
         (1, 1): ("Timoshenko Beam", "[eps11 gam12 gam13 kappa1 kappa2 kappa3]"),
         (2, 0): ("Classical Plate", "[N11 N22 N12 M11 M22 M12]"),
         (2, 1): ("Reissner-Mindlin", "[N11 N22 N12 M11 M22 M12 Q1 Q2]"),
         (3, 0): ("Cauchy Continuum", "[11 22 33 23 13 12]")}
_USAGE = """opensg <case.yaml>             homogenization of the SG: <base>.out, <base>.ech and <base>.npz (the saved
                               homogenization, with <base>_layups.npz for a shell SG), with a nonlinear block
                               the nonlinear classical beam <base>_nonlinear.txt
opensg <case.yaml> D           dehomogenization under the load cases of the dehom block: <base>_dehom.txt
                               (and <base>_<case>.vtu, <base>_<case>_gauss.vtu with vtu: true). It reads the
                               saved homogenization while the SG is unchanged, else homogenizes first
opensg <case.yaml> F           failure analysis of the failure block (msg: solid): failure index and strength
                               ratio of its load cases <base>_failure.txt, with strengths: the first-failure
                               loads <base>_strength.txt, with envelope: the failure envelope <base>_envelope.txt
opensg <folder>                homogenization of every SG yaml of the folder, <folder>/batch_summary.txt
opensg --profile <case.yaml>   homogenization timed by profile (first call, 3 steady calls, peak memory), the
                               time of each pipeline stage, then one more call under cProfile: the time of each
                               OpenSG function"""


def _yaml_keys(path, keys):
    """Read top-level scalar keys of a yaml by a line scan.

    Parameters
    ----------
    path : str
        SG yaml.
    keys : tuple of str
        Top-level keys to look for.

    Returns
    -------
    dict
        {key: str value} of the keys the file gives, comments stripped.
    """
    found = {}
    with open(path) as f:
        for line in f:
            key, sep, value = line.partition(":")
            if sep and key in keys and key not in found:
                found[key] = value.split("#")[0].strip()
    return found


def _yaml_block(path, key):
    """Parse one top-level block of a yaml alone.

    Parameters
    ----------
    path : str
        SG yaml.
    key : str
        Top-level key of the block.

    Returns
    -------
    dict or None
        The parsed block, None when the file has none.
    """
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


def _function_table(func, *args):
    """Print the OpenSG and fe_jax functions with the largest cumulative time of one call under cProfile.

    Parameters
    ----------
    func : callable
        Function to call once.
    *args
        Its arguments.

    Returns
    -------
    None
        Prints PROFILE_ROWS rows: cumulative s, own s, calls, function.
    """
    import cProfile
    import pstats
    pr = cProfile.Profile()
    pr.enable()
    jax.block_until_ready(func(*args))
    pr.disable()
    rows = []
    for key, stat in pstats.Stats(pr).stats.items():
        fname = key[0].replace("\\", "/")
        i = max(fname.rfind("/opensg/"), fname.rfind("/fe_jax/"))
        if i >= 0:
            rows.append((stat[3], stat[2], stat[1], "%s:%d %s" % (fname[i + 1:], key[1], key[2])))
    rows = sorted(rows, reverse=True)[:PROFILE_ROWS]
    print("\n%10s %10s %8s  function (one call of %s, cumulative = with the functions it calls)"
          % ("cumul s", "own s", "calls", getattr(func, "__name__", "f")))
    for cum, own, calls, name in rows:
        print("%10.3f %10.3f %8d  %s" % (cum, own, calls, name))


def main(argv=None):
    """Entry point of the opensg command.

    Parameters
    ----------
    argv : list of str or None
        [case.yaml], [case.yaml, D], [case.yaml, F], [folder] or [--profile, case.yaml], None reads sys.argv.

    Returns
    -------
    int
        Exit code: 0 on success or help, 1 when an SG of the folder fails, 2 on wrong arguments.

    Raises
    ------
    SystemExit
        When the yaml does not exist or the input is refused (ValueError of the pipeline).
    """
    import sys
    argv = sys.argv[1:] if argv is None else list(argv)
    prof = "--profile" in argv
    rest = [a for a in argv if a != "--profile"]
    mode = "H"
    if len(rest) == 2 and rest[1].upper() in ("H", "D", "F"):
        mode = rest.pop().upper()
    if len(rest) != 1 or rest[0] in ("-h", "--help") or (prof and mode != "H"):
        print(_USAGE)
        return 0 if rest[:1] in (["-h"], ["--help"]) else 2
    path = rest[0]
    if os.path.isdir(path): return 0 if all(r["status"] == "ok" for r in msg_batch(path)) else 1
    if not os.path.exists(path):
        alt = os.path.splitext(path)[0] + ".yaml"
        raise SystemExit("no such file: %s%s" % (path, "\ndid you mean %s ?" % alt if os.path.exists(alt) else ""))
    try:
        run(path, prof, mode)
    except ValueError as e:
        raise SystemExit("refused: %s" % e)
    return 0


def run(path, prof=False, mode="H"):
    """Run one step of the opensg command, print it and write its files.

    Parameters
    ----------
    path : str
        SG yaml.
    prof : bool
        Time the homogenization as opensg --profile does.
    mode : str
        "H" homogenization (with the nonlinear block when the yaml has one), "D" dehomogenization under the
        load cases of the dehom block, "F" failure analysis of the failure block. D and F use the saved
        homogenization while the SG is unchanged.

    Returns
    -------
    dict
        homo : dict or None, msg_homo result (mode "H").
        dehom : list of dict or None, msg_dehom result (mode "D").
        failure : dict or None, msg_failure result (mode "F").
        nonlinear : dict or None, msg_nonlinear result when the yaml has a nonlinear block (mode "H").

    Raises
    ------
    InputError
        mode is not "H", "D" or "F", mode "D" for a yaml without a dehom block, or mode "F" without a failure
        block.
    """
    from opensg.sg_homo import msg_homo
    mode = str(mode).upper()
    hdr = _yaml_keys(path, ("msg", "n_model", "refined", "solver", "dehom", "nonlinear", "failure", "cells", "mat_id",
                            "elements", "sections", "orientation"))
    check_header(hdr, path)
    if mode not in ("H", "D", "F"):
        raise InputError("mode %r: use H (homogenization), D (dehomogenization) or F (failure)" % mode)
    if mode == "F" and "failure" not in hdr:
        raise InputError("%s has no failure block: the failure analysis needs its criterion and load cases" % path)
    if mode == "D" and "dehom" not in hdr:
        raise InputError("%s has no dehom block: dehomogenization needs its load cases" % path)
    n_model = int(hdr.get("n_model", 0) or 0)
    refined = 0 if n_model == 3 else int(hdr.get("refined", 0) or 0)
    shell = str(hdr.get("msg") or ("shell" if {"elements", "sections", "orientation"} <= set(hdr)
                                   and not {"cells", "mat_id"} & set(hdr) else "solid")).lower() == "shell"
    base, name = os.path.splitext(path)[0], os.path.basename(path)
    stem = os.path.basename(base)
    print(_banner())
    print()
    out = dict(homo=None, dehom=None, nonlinear=None, failure=None)
    if mode == "F":
        from opensg.sg_failure import _cases, msg_failure
        from opensg.sg_write import write_envelope, write_failure, write_strength
        t1 = time.perf_counter()
        block = _yaml_block(path, "failure") or {}
        r = msg_failure(path, homo=load_homo(path))
        write_failure(base + "_failure.txt", _cases(path, block), r, name)
        if "strengths" in r:
            write_strength(base + "_strength.txt", r, str(block["strengths"]), name)
        if "envelope" in r:
            env = block["envelope"]
            write_envelope(base + "_envelope.txt", r["envelope"], env["directions"], str(env.get("kind", "force")),
                           name)
        out["failure"] = r
        print(" Failure analysis computed")
        print(" Time taken: %.2f sec" % (time.perf_counter() - t1))
        return out
    if mode == "D":
        from opensg.sg_dehom import msg_dehom, read_dehom
        from opensg.sg_write import write_dehom, write_vtu
        t1 = time.perf_counter()
        cases = read_dehom(path)
        out["dehom"] = msg_dehom(path, cases=cases)
        write_dehom(base + "_dehom.txt", cases, out["dehom"], name)
        if (_yaml_block(path, "dehom") or {}).get("vtu"):
            write_vtu(base + ".vtu", read_sg(path), out["dehom"], cases)
        print(" Dehomogenization computed")
        print(" Time taken: %.2f sec" % (time.perf_counter() - t1))
        return out
    t0 = time.perf_counter()
    if prof:
        homo, stats = profile(msg_homo, path)
        dt = stats["mean"]
        _function_table(msg_homo, path)
    else:
        homo = msg_homo(path)
        dt = time.perf_counter() - t0
    stage_timing(prof)
    _write(homo, path, base, dt, n_model, refined, hdr, shell)
    with stage("writing"):
        save_homo(path, homo)
        if shell:
            shell_layups(path, read_sg(path), write=True)
    if prof:
        steady = dict(stats["stages"])
        steady.update(stage_timing(False))
        stage_table(stats["stages_first"], steady)
    _step("Homogenization", dt, [stem + ".out"])
    out["homo"] = homo
    if "nonlinear" in hdr:
        from opensg.sg_nonlinear import msg_nonlinear
        from opensg.sg_write import write_nonlinear
        print()
        t2 = time.perf_counter()
        nl = msg_nonlinear(path, homo=homo)
        out["nonlinear"] = nl
        write_nonlinear(base + "_nonlinear.txt", nl, name)
        if not nl["converged"]:
            warnings.warn("the nonlinear analysis did not converge in %d Newton iterations" % len(nl["history"]))
        _step("Nonlinear analysis", time.perf_counter() - t2, [stem + "_nonlinear.txt"])
    return out


_WIDTH = 78
_ABOUT = ("OpenSG is a multiscale modeling code for composite structures and materials, developed by the Multiscale "
          "Structural Mechanics Laboratory at Purdue University. From a Structure Genome (SG) meshed with solid "
          "elements (1-D, 2-D or 3-D) or shell elements (line or surface), it computes the constitutive law of a "
          "beam, plate or solid model (homogenization) and the local strain and stress fields in the SG "
          "(dehomogenization).")
_LICENSE = "Open source under the Apache License 2.0: free to use, modify and share."


def _justify(text, width):
    """Lines of one paragraph filled to width, every line but the last justified on both edges.

    Parameters
    ----------
    text : str
        One paragraph.
    width : int
        Line width in characters.

    Returns
    -------
    list of str
    """
    import textwrap
    lines = textwrap.wrap(text, width)
    out = []
    for line in lines[:-1]:
        words = line.split()
        gap, extra = divmod(width - sum(len(w) for w in words), len(words) - 1)
        out.append("".join(w + " " * (gap + (k < extra)) for k, w in enumerate(words[:-1])) + words[-1])
    return out + lines[-1:]


def _banner():
    """Banner the command prints: name and version, the justified description and the licence, between rules.

    Returns
    -------
    str
    """
    from opensg import __version__
    rule = "=" * _WIDTH
    title = ("OpenSG %s" % __version__).center(_WIDTH).rstrip()
    body = ["  " + ln for ln in _justify(_ABOUT, _WIDTH - 4)]
    return "\n".join([rule, title, "-" * _WIDTH] + body + ["", "  " + _LICENSE, rule])


def _step(name, seconds, files):
    """Print that a step is computed, its time and the files it wrote.

    Parameters
    ----------
    name : str
        Step, such as "Homogenization".
    seconds : float
        Time of the step in s.
    files : list of str
        File names the step wrote, without the folder.

    Returns
    -------
    None
    """
    print(" %s computed" % name)
    print(" Time taken: %.2f sec" % seconds)
    print(" Output: %s" % ", ".join(files))


def _solver_used(solver, homo, shell, path):
    """Name the solver of the fluctuation solve, "auto" and "iterative" resolved as make_solver resolves them.

    Parameters
    ----------
    solver : str
        Solver key of the yaml.
    homo : dict
        msg_homo result.
    shell : bool
        msg: shell SG.
    path : str
        SG yaml.

    Returns
    -------
    str
        Solver name, "direct" for an SG with the conductivity alone.
    """
    from opensg.sg_solvers import ITERATIVE_DEFAULT, resolve_auto_solver
    if homo.get("V0") is None:
        return "direct"
    if solver == "iterative":
        return ITERATIVE_DEFAULT
    if solver != "auto":
        return solver
    n_dof = len(homo["V0"])
    if resolve_auto_solver(n_dof, not shell) == "direct":
        return "direct"
    return resolve_auto_solver(n_dof, len({len(c) for c in read_sg(path).cells}) == 1)


def _write(homo, path, base, dt, n_model, refined, hdr, shell):
    """Write <base>.out and <base>.ech (stage "writing").

    Parameters
    ----------
    homo : dict
        msg_homo result.
    path : str
        SG yaml.
    base : str
        Path without the .yaml extension.
    dt : float
        Run time of msg_homo in s.
    n_model : int
        Macro model, 1 beam, 2 plate, 3 solid.
    refined : int
        0 classical, 1 refined.
    hdr : dict
        Top-level scalar keys of the yaml (_yaml_keys).
    shell : bool
        msg: shell SG.

    Returns
    -------
    None
    """
    from opensg.sg_write import write_conductivity_out, write_ech, write_sc_K
    name, cols = _LAWS.get((n_model, refined), ("", ""))
    model = "%s%s model" % ("msg-%s " % hdr["msg"] if hdr.get("msg") else "",
                            {1: "beam", 2: "plate", 3: "3D solid"}.get(n_model, ""))
    date = datetime.datetime.now().isoformat(timespec="seconds")
    solver = _solver_used(str(hdr.get("solver") or "auto"), homo, shell, path)
    if homo.get("const_law") is None:
        with stage("writing"):
            write_conductivity_out(base + ".out", homo["k_eff"], dt, model + ", conduction only", date, solver)
    else:
        with stage("writing"):
            write_sc_K(base + ".out", homo["const_law"], dt, model, constants=n_model == 3, name=name,
                       cte=homo.get("cte_eff"), thermal=homo.get("thermal"), conductivity=homo.get("k_eff"),
                       mass=homo.get("mass"), date=date, solver=solver)
    with stage("writing"):
        write_ech(base + ".ech", homo.get("periodicity") or {}, os.path.basename(path))


# ---- the saved homogenization: <base>.npz and <base>_layups.npz

def sg_fingerprint(path):
    """Hash the yaml lines that define the SG.

    Every top-level key except the dehom, nonlinear and failure blocks counts, without comment lines, blank lines
    and trailing blanks.

    Parameters
    ----------
    path : str
        SG yaml.

    Returns
    -------
    str
        sha256 hex digest.
    """
    digest = hashlib.sha256(NPZ_TAG.encode())
    skip = False
    with open(path, "rb") as f:
        for line in f:
            s = line.rstrip()
            if not s or s.lstrip().startswith(b"#"):
                continue
            if s[:1] not in b" \t-":
                skip = s.split(b":", 1)[0].strip() in _NOT_SG
            if not skip:
                digest.update(s + b"\n")
    return digest.hexdigest()


def _pack(obj, arrays):
    """Turn an object into a JSON tree whose arrays are stored apart.

    Parameters
    ----------
    obj : dict, list, tuple, ndarray, numpy or Python scalar, str or None
        Object to store.
    arrays : dict
        {name: ndarray}, filled here.

    Returns
    -------
    object
        JSON tree: dict as {"d": [[key, value], ...]}, tuple as {"t": [...]}, array as {"a": name}, numpy scalar as
        {"s": name}, the rest as itself.

    Raises
    ------
    TypeError
        For an object array.
    """
    if isinstance(obj, dict):
        return {"d": [[_pack(k, arrays), _pack(v, arrays)] for k, v in obj.items()]}
    if isinstance(obj, (list, tuple)):
        items = [_pack(v, arrays) for v in obj]
        return {"t": items} if isinstance(obj, tuple) else items
    if obj is None or (isinstance(obj, (bool, int, float, str)) and not isinstance(obj, np.generic)):
        return obj
    arr = np.asarray(obj)
    if arr.dtype == object:
        raise TypeError("the saved homogenization holds numbers and text only, got an object array")
    name = "a%d" % len(arrays)
    arrays[name] = arr
    return {"s" if isinstance(obj, np.generic) else "a": name}


def _unpack(tree, npz):
    """Rebuild the object of a _pack tree.

    Parameters
    ----------
    tree : object
        JSON tree of _pack.
    npz : numpy.lib.npyio.NpzFile
        The open npz with the arrays.

    Returns
    -------
    object
        The object _pack was given, arrays as ndarray.
    """
    if isinstance(tree, list):
        return [_unpack(v, npz) for v in tree]
    if not isinstance(tree, dict):
        return tree
    if "d" in tree:
        return {_unpack(k, npz): _unpack(v, npz) for k, v in tree["d"]}
    if "t" in tree:
        return tuple(_unpack(v, npz) for v in tree["t"])
    return npz[tree["a"]] if "a" in tree else npz[tree["s"]][()]


def _save_npz(path, obj):
    """Write an object to an uncompressed npz without pickle, through a .part file.

    Parameters
    ----------
    path : str
        Output npz.
    obj : object
        As _pack takes.

    Returns
    -------
    None
        The npz holds the tree, the format number NPZ_FORMAT and the arrays.
    """
    arrays = {}
    tree = json.dumps(_pack(obj, arrays))
    with open(path + ".part", "wb") as f:
        np.savez(f, tree=np.array(tree), npz_format=np.array(NPZ_FORMAT), **arrays)
    os.replace(path + ".part", path)


def _load_npz(path):
    """Read an object written by _save_npz.

    Parameters
    ----------
    path : str
        Saved npz.

    Returns
    -------
    object or None
        The object, None when the file is missing, not one of ours or of another format number.
    """
    if not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as npz:
            if "npz_format" not in npz.files or int(npz["npz_format"]) != NPZ_FORMAT:
                return None
            return _unpack(json.loads(str(npz["tree"])), npz)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return None


def _digest(obj):
    """Hash the structure of an object and the dtype, shape and bytes of its arrays.

    Parameters
    ----------
    obj : object
        As _pack takes.

    Returns
    -------
    str
        sha256 hex digest.
    """
    arrays = {}
    digest = hashlib.sha256((NPZ_TAG + json.dumps(_pack(obj, arrays))).encode())
    for arr in arrays.values():
        arr = np.ascontiguousarray(arr)
        digest.update(("%s%s" % (arr.dtype.str, arr.shape)).encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def save_homo(path, r):
    """Save a msg_homo result with the fingerprint of the SG part of the yaml in <base>.npz.

    Parameters
    ----------
    path : str
        SG yaml.
    r : Result or dict
        msg_homo result.

    Returns
    -------
    None
    """
    _save_npz(os.path.splitext(path)[0] + ".npz", dict(fingerprint=sg_fingerprint(path), homo=r))


def load_homo(path):
    """Read the msg_homo result saved in <base>.npz.

    Parameters
    ----------
    path : str
        SG yaml.

    Returns
    -------
    dict or None
        The saved msg_homo result when its fingerprint is that of the yaml, else None.
    """
    saved = _load_npz(os.path.splitext(path)[0] + ".npz")
    if not isinstance(saved, dict) or saved.get("fingerprint") != sg_fingerprint(path):
        return None
    return saved["homo"]


def shell_layups(path, sg, write=False):
    """Wall records of every section of a shell SG, read from <base>_layups.npz or computed.

    A layup is keyed by the hash of its 1-D SG (plies, materials, reference) and computed once.

    Parameters
    ----------
    path : str
        SG yaml.
    sg : SG
        SG of read_sg, msg: shell.
    write : bool
        Rewrite <base>_layups.npz when a layup is new or a saved one is unused.

    Returns
    -------
    list of dict
        One per section: the record of sg_dehom.layup_records (law, V0, V1, map) and sg, its 1-D layup SG.
    """
    from opensg.sg_dehom import layup_records
    lams = layup_sgs(sg, sg.reference)
    # the saved form of a layup SG, its key order sets the digest
    saved_l = [dict(dim=lam.dim, nodes=lam.nodes, cells=lam.cells, mat_id=lam.mat_id, materials=lam.materials)
               for lam in lams]
    keys = [_digest(lam) for lam in saved_l]
    fname = os.path.splitext(path)[0] + "_layups.npz"
    saved = _load_npz(fname)
    saved = saved if isinstance(saved, dict) else {}
    new = [k for k, key in enumerate(keys) if key not in saved and key not in keys[:k]]
    recs = dict(saved)
    for k, rec in zip(new, layup_records([lams[k] for k in new])):
        recs[keys[k]] = dict(rec, sg=saved_l[k])
    if write and (new or set(saved) != set(keys)):
        _save_npz(fname, {key: recs[key] for key in dict.fromkeys(keys)})
    return [recs[key] for key in keys]
