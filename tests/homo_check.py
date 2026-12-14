"""homo_check.py -- shared helper of the yaml-driven homogenization tests (tests/solid, tests/shell).

path:       manifest.json of one test tree
case:       one entry of the manifest "cases" list (case, category, yaml, point, source, benchmark, slow)
benchmark:  list of references of the case, each one of
            swiftcomp  SwiftComp .sc.k of the case (k), blocks mapped to result keys (key, title, sign, part, index), tol
            dat        saved constitutive law in a .dat test reference (file, key), tol
            text       whitespace matrix file (file, key), tol
part:       [r0, r1, c0, c1], the slice of a result matrix a .k block is compared with, or null
index:      the entries of a result vector (rows and columns of a result matrix) a .k block is compared with, or null
r:          result dict of opensg.sg_homo.msg_homo on the case yaml
"""
import struct
assert struct.calcsize("P") == 8

import json
import os
import re

import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import pytest

from conftest import read_dat

NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([EeDd][-+]?\d+)?$")


def load_manifest(path):
    """In: path of a manifest.json. Out: list of case dicts, each with "root" = the manifest folder."""
    root = os.path.dirname(os.path.abspath(path))
    with open(path) as f:
        cases = json.load(f)["cases"]
    for c in cases:
        c["root"] = root
    return cases


def run_case(case):
    """In: case dict. Out: result dict of msg_homo on the case yaml (the solver comes from the yaml key "solver")."""
    from opensg.sg_homo import msg_homo
    return msg_homo(os.path.join(case["root"], case["yaml"]))


def parse_k(path):
    """In: a SwiftComp .sc.k. Out: {title: (n, m) matrix or (n,) values of "name = value" lines}."""
    blocks, title, rows, vals = {}, None, [], []

    def close():
        if title is not None and (rows or vals):
            blocks.setdefault(title, np.array(rows, float) if rows else np.array(vals, float))

    for line in open(path):
        s = line.strip()
        if not s or set(s) <= set("-=*_ "):
            continue
        tok = s.split()
        if all(NUM.match(t) for t in tok):
            rows.append([float(t.replace("D", "E").replace("d", "e")) for t in tok])
        elif "=" in s and NUM.match(s.split("=")[-1].strip()):
            vals.append(float(s.split("=")[-1].strip()))
        else:
            close()
            title, rows, vals = s, [], []
    close()
    return blocks


def select(v, pick):
    """In: result array v, pick = (part, index), each None or as in the module header. Out: the compared part of v."""
    part, index = pick
    if part is not None:
        v = v[part[0]:part[1], part[2]:part[3]]
    if index is not None:
        v = v[np.ix_(index, index)] if v.ndim == 2 else v[np.asarray(index)]
    return v


def references(case):
    """In: case dict. Out: list of (label, key, reference array, (part, index), tol). Skips while a SwiftComp .k is
    missing."""
    out = []
    for b in case["benchmark"]:
        path = os.path.join(case["root"], b.get("k") or b["file"])
        if b["kind"] == "swiftcomp":
            if not os.path.exists(path):
                pytest.skip("waiting for SwiftComp .k: %s" % os.path.relpath(path, case["root"]))
            if not b["blocks"]:
                pytest.skip("no SwiftComp block maps onto this constitutive law: %s" % os.path.basename(path))
            K = parse_k(path)
            for m in b["blocks"]:
                t = [k for k in K if k.startswith(m["title"])]
                assert t, "%s: no block %r" % (os.path.basename(path), m["title"])
                out.append((os.path.basename(path), m["key"], m["sign"] * K[t[0]],
                            (m.get("part"), m.get("index")), b["tol"]))
        elif b["kind"] == "dat":
            out.append((os.path.basename(path), b["key"], read_dat(path)[b["key"]], (None, None), b["tol"]))
        else:
            out.append((os.path.basename(path), b["key"], np.loadtxt(path), (None, None), b["tol"]))
    return out


def _get(r, key):
    v = r
    for k in key.split("."):
        if not isinstance(v, dict) or v.get(k) is None:
            return None
        v = v[k]
    return np.asarray(v, float)


def scaled_diff(new, ref):
    """In: new, ref arrays of one shape. Out: max|new - ref| / sqrt(Cii Cjj) (square, positive diagonal), else / max|ref|."""
    d = np.abs(new - ref)
    if ref.ndim == 2 and ref.shape[0] == ref.shape[1] and np.all(np.diag(ref) > 0):
        g = np.sqrt(np.diag(ref))
        return float(np.max(d / np.outer(g, g)))
    s = float(np.max(np.abs(ref)))
    return float(np.max(d)) / s if s > 0 else float(np.max(d, initial=0.0))


def assert_benchmark(r, refs):
    """In: result dict r, references(case). Out: None, fails if an entry misses its tolerance."""
    bad = []
    for label, key, ref, pick, tol in refs:
        v = _get(r, key)
        if v is None:
            bad.append("%s: result has no %s" % (label, key))
            continue
        v = select(v, pick)
        v = v.reshape(ref.shape) if v.size == ref.size else v
        if v.shape != ref.shape:
            bad.append("%s: %s shape %s, reference %s" % (label, key, v.shape, ref.shape))
            continue
        err = scaled_diff(v, ref)
        if not err <= tol:
            bad.append("%s: %s differs by %.3e > %.1e" % (label, key, err, tol))
    assert not bad, "\n".join(bad)
