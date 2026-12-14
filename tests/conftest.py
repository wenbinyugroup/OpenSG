"""conftest.py -- the .dat reader of the OpenSG tests (tests/unit, tests/solid, tests/shell, tests/dehom). The slow
marker is registered once, in pyproject.toml.

path:  a .dat test reference (read_dat)
"""
import numpy as np
import scipy.sparse as sp


def read_dat(path):
    """In: path of a .dat test reference: per array a header line "# name  shape  dtype  [row-col-value]  words",
    then its values, one matrix row per line (a sparse matrix as "row col value" lines).
    Out: {name: array} with the shape and dtype of each header, a sparse matrix as a scipy csr matrix."""
    arrays, blocks = {}, []
    with open(path) as f:
        for line in f:
            if line.startswith("##") or not line.strip():
                continue
            if line.startswith("# "):
                blocks.append((line[2:].split(), []))
            else:
                blocks[-1][1].extend(line.split())
    for head, tok in blocks:
        name, shape, dtype = head[0], head[1], np.dtype(head[2])
        shape = () if shape == "scalar" else tuple(int(n) for n in shape.split("x"))
        if len(head) > 3 and head[3] == "row-col-value":
            t = np.array(tok, dtype=object).reshape(-1, 3)
            rows, cols = t[:, 0].astype(np.int64), t[:, 1].astype(np.int64)
            vals = np.array([float(v) for v in t[:, 2]], dtype)
            arrays[name] = sp.csr_matrix((vals, (rows, cols)), shape=shape)
            continue
        conv = float if dtype.kind in "fc" else int
        arrays[name] = np.array([conv(v) for v in tok], dtype).reshape(shape)
    return arrays
