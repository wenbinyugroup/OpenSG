"""Tests of the Timoshenko law of a line-element shell SG (n_model 1, refined 1) and of sg_constraints.lagrange_parts.

The tube: thin isotropic circular tube, 3-node line elements, wall reference 0.5 (mid-surface), against the thin-wall
values EA = 2 pi R t E, GJ = 2 pi R^3 t G, EI = pi R^3 t E and GA = pi R t G (shear area half the wall area).
"""
import struct
assert struct.calcsize("P") == 8

import numpy as np                                # noqa: E402
import scipy.sparse as sp                         # noqa: E402

import jax                                        # noqa: E402

from opensg import sg_constraints as SC           # noqa: E402
from opensg.sg_homo import homo_shell             # noqa: E402
from opensg.sg_types import SG                    # noqa: E402

jax.config.update("jax_enable_x64", True)

R, T, E, NU = 1.0, 0.01, 70e9, 0.3
G = E / (2 * (1 + NU))


def tube(n_el, nl=3, ref=0.5):
    q = n_el * (nl - 1)
    th = 2 * np.pi * np.arange(q) / q
    nodes = np.stack([R * np.cos(th), R * np.sin(th), 0 * th], 1)
    cells, orient = [], []
    for e in range(n_el):
        run = [(e * (nl - 1) + k) % q for k in range(nl)]
        cells.append([run[0], run[-1]] + run[1:-1])
        tm = 2 * np.pi * (e + 0.5) / n_el
        e3 = np.array([np.cos(tm), np.sin(tm), 0.0])
        e1 = np.array([0.0, 0.0, 1.0])
        orient.append(np.concatenate([e1, np.cross(e3, e1), e3]))
    return SG(msg="shell", header=dict(n_model=1, refined=1, reference=ref), nodes=nodes, cells=cells,
                orientation=np.array(orient),
                sections=[{"type": "shell", "elementSet": "wall", "layup": [["iso", T, 0.0]]}],
                materials=[{"name": "iso", "elastic": {"E": [E] * 3, "G": [G] * 3, "nu": [NU] * 3}}],
                sets={"element": [{"name": "wall", "labels": list(range(1, n_el + 1))}]})


def test_lagrange_parts():
    rng = np.random.default_rng(0)
    C = sp.random(60, 7, density=0.3, random_state=1, format="csc") + sp.eye(60, 7, format="csc")
    mult, lift = SC.lagrange_parts(C)
    g = rng.standard_normal((7, 3))
    lam = rng.standard_normal((7, 3))
    assert np.abs(C.T @ lift(g) - g).max() < 1e-12 * np.abs(g).max()
    assert np.abs(mult(C @ lam) - lam).max() < 1e-12 * np.abs(lam).max()


def test_tube_timoshenko_thin_wall():
    law = homo_shell(tube(48), 1, 1, "direct")["const_law"]
    assert np.abs(law - law.T).max() < 1e-12 * np.abs(law).max()
    assert np.linalg.eigvalsh(law).min() > 0.0
    ref = np.array([2 * np.pi * R * T * E, np.pi * R * T * G, np.pi * R * T * G, 2 * np.pi * R ** 3 * T * G,
                    np.pi * R ** 3 * T * E, np.pi * R ** 3 * T * E])
    err = np.abs(np.diag(law) / ref - 1.0)
    assert err.max() < 1e-4, err
    off = law - np.diag(np.diag(law))
    assert np.abs(off).max() < 1e-6 * np.abs(law).max()
