"""test_assembly.py -- sg_assembly and sg_mesh against reference arrays saved from the old code (OpenSG 2.2.3).

Inputs
  tests/unit/data/assembly/<case>.dat   mesh tables, C_ess, temp_ess, V and the old outputs (old_*, oldb_*)
  tests/unit/data/assembly/tables.dat    old fe_tables, basix orders and mixed batches
  tests/unit/data/assembly_shell/<case>.dat   inputs and old blocks of msg: shell SGs (line beam, line solid, mixed surface)
"""
import os
import struct

import numpy as np
import pytest

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from opensg import sg_assembly as S
from opensg import sg_mesh as M
from conftest import read_dat

assert struct.calcsize("P") == 8
DATA = os.path.join(os.path.dirname(__file__), "data", "assembly")


def load(case):
    return read_dat(os.path.join(DATA, case + ".dat"))


def rel(new, old):
    new, old = np.asarray(new, float), np.asarray(old, float)
    assert new.shape == old.shape
    return float(np.max(np.abs(new - old)) / max(np.max(np.abs(old)), 1e-300))


def base(d):
    return tuple(jnp.asarray(d[k]) for k in ("x_end", "dphi", "phi", "W", "C"))


@pytest.mark.parametrize("case", ["p1_int3", "p2_quad4", "s2_tri3", "b3_hex8"])
def test_kernel_and_direct(case):
    d = load(case)
    nm, ns, n = int(d["n_model"]), int(d["n_sg"]), int(d["n_unique"])
    b = base(d)
    rhs, Ke = S.calculate_RHS_and_Ke_batch_periodic(*b, jnp.asarray(d["pc"]), jnp.zeros(n), nm, ns)
    assert rel(rhs, d["old_rhs"]) <= 1e-14
    assert rel(Ke, d["old_Ke"]) <= 1e-13
    _, Ke2 = S.calculate_RHS_and_Ke_batch_periodic(*b, jnp.asarray(d["pc"]), jnp.zeros(n), nm, ns,
                                                   ke="jacfwd")
    assert rel(Ke2, d["old_Ke"]) <= 1e-14  # roundoff: BLAS of the machine
    Db, om = S.compute_homogenized_constants(*b, nm, ns)
    assert rel(Db, d["old_Dbar"]) <= 1e-14 and float(om) == float(d["old_omega"])  # roundoff: jax, numpy builds
    Dhe = S.kernel_columns(*b, d["pc"], n, nm, ns, eps="macro")
    assert rel(Dhe[3:], d["old_rhs"][3:]) <= 1e-12


@pytest.mark.parametrize("case", ["p1_int3", "p2_quad4"])
def test_plate_l_blocks(case):
    d = load(case)
    ns, n = int(d["n_sg"]), int(d["n_unique"])
    hb = tuple(jnp.asarray(d[k]) for k in ("x_end", "dphi_hi", "phi_hi", "W_hi", "C")) \
        + (d["pc"], n, 2, ns)
    V = d["V"]
    kc = S.kernel_columns
    checks = [(kc(*hb, eps="macro"), "old_he"), (kc(*hb, eps="macro", test="1"), "old_l1e"),
              (kc(*hb, eps="macro", test="2"), "old_l2e"),
              (kc(*hb, U=V, trial="1"), "old_hl1V"), (kc(*hb, U=V, test="1"), "old_hl1TV"),
              (kc(*hb, U=V, trial="2"), "old_hl2V"), (kc(*hb, U=V, test="2"), "old_hl2TV"),
              (kc(*hb, U=V, trial="1", test="1"), "old_l1l1V"),
              (kc(*hb, U=V, trial="2", test="1"), "old_l1l2V"),
              (kc(*hb, U=V, trial="2", test="2"), "old_l2l2V")]
    for new, key in checks:
        assert rel(new, d[key]) <= 1e-12, key


@pytest.mark.parametrize("case", ["p2_quad4", "s2_tri3"])
def test_thermal(case):
    d = load(case)
    nm, ns, n = int(d["n_model"]), int(d["n_sg"]), int(d["n_unique"])
    b = base(d)
    Dha = S.kernel_columns(*b, d["pc"], n, nm, ns, eps=d["a"])[:, 0]
    assert rel(Dha[3:], d["old_Dha"][3:]) <= 1e-12
    Dea, Daa = S.thermal_direct(*b, d["a"], nm, ns)
    assert rel(Dea, d["old_Dea"]) <= 1e-12 and rel(Daa, d["old_Daa"]) <= 1e-12


def test_beam_blocks():
    d = load("b3_hex8")
    b = base(d)
    bb = b + (d["red"], int(d["n_primal"]), 1, 3)
    V, kc = d["Vb"], S.kernel_columns
    checks = [(kc(*bb, eps="macro"), "oldb_Dhe"), (kc(*bb, eps="macro", test="1"), "oldb_Dle"),
              (kc(*bb, U=V), "oldb_DhhV"), (kc(*bb, U=V, trial="1"), "oldb_DhlV"),
              (kc(*bb, U=V, test="1"), "oldb_DhlTV"),
              (kc(*bb, U=V, trial="1", test="1"), "oldb_DllV"),
              (kc(*bb, eps=d["a"])[:, 0], "oldb_Dha"),
              (S.thermal_direct(*b, d["a"], 1, 3)[0], "oldb_Dea")]
    for new, key in checks:
        assert rel(new, d[key]) <= 1e-12, key
    t = S.element_tables(*b[:4], 1, 3)
    for k in ("dphi_dx", "Ge", "dV_q"):
        assert rel(t[k], d["oldb_" + k]) <= 1e-14, k


def test_mesh_tables_and_batches():
    tb = read_dat(os.path.join(DATA, "tables.dat"))
    for n_sg, nn in [(1, 2), (1, 3), (1, 5), (2, 3), (2, 4), (2, 6), (2, 9), (3, 4), (3, 8), (3, 10)]:
        for hi in (False, True):
            for k, o in zip(("phi", "dphi", "W"), M.fe_tables(n_sg, nn, hi)):
                assert rel(o, tb[f"t{n_sg}_{nn}_{int(hi)}_{k}"]) <= 1e-14  # basix tables: roundoff of the machine
        cells = jnp.array(np.arange(3 * nn, dtype=np.uint64).reshape(3, nn))
        assert rel(M.to_basix_order(cells, n_sg, nn), tb[f"o{n_sg}_{nn}"]) == 0.0
    for tag, n_sg in (("mix", 2), ("mix3", 3)):
        el = [[int(v) for v in c if v >= 0] for c in tb[tag + "_cells"]]
        for k, bt in enumerate(M.build_batches(el, jnp.array(tb[tag + "_points"]), n_sg)):
            assert bt["nn"] == int(tb[f"{tag}{k}_nn"])
            for key in ("idx", "cells", "phi_qn", "dphi_dxi_qnp", "W_q", "x_end"):
                assert rel(bt[key], tb[f"{tag}{k}_{key}"]) <= 1e-14, (tag, key)


# ---- msg: shell
import scipy.sparse as sp

SHELL_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "assembly_shell")


def shell_npz(name):
    return read_dat(os.path.join(SHELL_DATA, name + ".dat"))


def shell_rel(a, b):
    a = a.toarray() if sp.issparse(a) else np.asarray(a, float)
    b = b.toarray() if sp.issparse(b) else np.asarray(b, float)
    assert a.shape == b.shape
    return float(np.abs(a - b).max() / np.abs(b).max())


def shell_K(J_euu, pc, n):
    """Assembled csr of the element matrices (test helper)."""
    pc = np.asarray(pc, np.int64)
    E, N = pc.shape
    g = (6 * pc[:, :, None] + np.arange(6)).reshape(E, 6 * N)
    return sp.csr_matrix((np.asarray(J_euu).ravel(), (np.repeat(g, 6 * N, axis=1).ravel(),
                                                      np.tile(g, (1, 6 * N)).ravel())), shape=(n, n))


def shell_line_inputs(z, n_model):
    """Strip inputs of a line-element SG, periodic nodes of the old code (test helper)."""
    ax, cross = int(z["ax"]), [int(c) for c in z["cross"]]
    x_end, qn, h = M.line_strip(z["rx"], z["cells"], ax)
    nm = np.arange(len(z["rx"])) if n_model == 1 else z["node_master"]
    tab = M.shell_tables(4)
    return dict(x_end=x_end, e3=jnp.asarray(z["re3"]), tab=tab, bas=(tab["dphi_dxi_qnp"], tab["phi_qn"], tab["W_q"]),
                pc=jnp.asarray(nm[qn]),
                C=S.shell_C_ess(z["D_by"], z["G_by"], z["sec"], len(z["cells"]), h), h=h, nm=nm,
                n=6 * (int(nm.max()) + 1), perm=(ax, cross[0], cross[1]))


def shell_surface_inputs(z):
    """Element batches of the mixed surface SG, quads first (test helper)."""
    cells = [None] * len(z["e3"])
    for idx, el in ((z["quad_idx"], z["quads"]), (z["tri_idx"], z["tris"])):
        for i, c in zip(idx, el):
            cells[i] = [int(v) for v in c]
    bt = M.shell_batches(cells, z["points"])
    for b in bt:
        b.update(pc=jnp.asarray(z["node_master"][b["cells"]]), e3=jnp.asarray(z["e3"][b["idx"]]),
                 bas=(b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"]),
                 C=S.shell_C_ess(z["D_by"], z["G_by"], None, len(b["idx"])),
                 shear="mitc4p" if b["nn"] == 4 else "mitc3p")
    return bt, 6 * (int(z["node_master"].max()) + 1)


def test_shell_tables_and_mesh():
    for nn, Q, tie in ((4, 4, S._M4P_TIE), (3, 7, S._M3P_TIE), (8, 9, S._TYING_9[1]), (9, 9, S._TYING_9[1]),
                       (6, 6, None)):
        t = M.shell_tables(nn)
        assert t["phi_qn"].shape == (Q, nn) and t["dphi_dxi_qnp"].shape == (Q, nn, 2)
        assert np.allclose(np.sum(t["phi_qn"], 1), 1.0) and np.allclose(np.sum(t["dphi_dxi_qnp"], 1), 0.0)
        # basis is one at its own node, zero at the others
        assert np.allclose(M.shell_basis(nn, np.array(S._REF_NODES[nn]))[0], np.eye(nn), atol=1e-15)
        if tie is not None:                     # tying points: basis sums to one, its derivatives to zero
            phi_t, dphi_t = M.shell_basis(nn, np.array(tie))
            assert np.allclose(np.sum(phi_t, 1), 1.0) and np.allclose(np.sum(dphi_t, 1), 0.0)
        xi_q = np.asarray(t["phi_qn"]) @ np.array(S._REF_NODES[nn])
        assert np.allclose(M.shell_basis(nn, xi_q)[0], t["phi_qn"], atol=1e-15)
        assert float(np.sum(t["W_q"])) == pytest.approx(4.0 if nn in (4, 8, 9) else 0.5)
    with pytest.raises(ValueError):
        M.check_element_edges(np.array([[0., 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0]]), [[0, 1, 2, 3]], [0])
    x_end, qn, h = M.line_strip(np.array([[0., 0, 0], [1, 0, 0], [1, 2, 0]]), np.array([[0, 1], [1, 2]]), 2)
    assert h == 1.5 and np.array_equal(qn, [[0, 1, 1, 0], [1, 2, 2, 1]])
    assert np.allclose(x_end[1], [[1, 0, 0], [1, 2, 0], [1, 2, 1.5], [1, 0, 1.5]])


def test_shell_line_beam_blocks():
    z = shell_npz("line_beam_iea_s10")
    I = shell_line_inputs(z, 1)
    a = (I["x_end"],) + I["bas"] + (I["C"], I["e3"])
    rhs, J = S.calculate_RHS_and_Ke_batch_periodic_shell(*a, I["pc"], jnp.zeros(I["n"]), 1, I["perm"],
                                                         "mitc_line")
    assert shell_rel(shell_K(J, I["pc"], I["n"]), z["K"]) <= 1e-12
    assert shell_rel(rhs, z["Dhe"]) <= 1e-12
    assert shell_rel(S.compute_homogenized_constants_shell(*a, 1, I["perm"])[0], z["Dee"]) <= 1e-12
    V = np.random.default_rng(0).standard_normal((I["n"], 3))
    kc = lambda **kw: S.shell_kernel_columns(*a, I["pc"], I["n"], 1, perm=I["perm"], shear="mitc_line", **kw)
    Dhl, Dll = z["Dhl"], z["Dll"]
    for new, old in ((kc(U=V, trial="1"), Dhl @ V), (kc(U=V, test="1"), Dhl.T @ V),
                     (kc(U=V, trial="1", test="1"), Dll @ V), (kc(eps="macro", test="1"), z["Dle"])):
        assert shell_rel(new, old) <= 1e-12


def test_shell_line_solid_blocks():
    z = shell_npz("line_solid_deo_square")
    I = shell_line_inputs(z, 3)
    assert np.array_equal(I["nm"], z["node_master"])
    a = (I["x_end"],) + I["bas"] + (I["C"], I["e3"])
    rhs, J = S.calculate_RHS_and_Ke_batch_periodic_shell(*a, I["pc"], jnp.zeros(I["n"]), 3, I["perm"],
                                                         "mitc_line")
    assert shell_rel(shell_K(J, I["pc"], I["n"]), z["K"]) <= 1e-12
    # uniform wall strain cancels at the nodes: entries are 2e5 x smaller than the element terms they sum
    assert shell_rel(rhs, z["Dhe"]) <= 1e-9
    assert shell_rel(S.compute_homogenized_constants_shell(*a, 3, I["perm"])[0], z["Dee"]) <= 1e-12


def test_shell_surface_blocks_mixed():
    """MITC4+ quads and MITC3+ triangles (bubble condensed): the element matrices equal the kernel products K V,
    K is symmetric, the macro columns equal the kernel columns, the area equals the old area."""
    z = shell_npz("surface_cross_mixed")
    bt, n = shell_surface_inputs(z)
    K, rhs, area = 0.0, 0.0, 0.0
    for b in bt:
        a = (b["x_end"],) + b["bas"] + (b["C"], b["e3"])
        r, J = S.calculate_RHS_and_Ke_batch_periodic_shell(*a, b["pc"], jnp.zeros(n), 3, (0, 1, 2), b["shear"])
        K, rhs = K + shell_K(J, b["pc"], n), rhs + np.asarray(r)
        area = area + float(S.compute_homogenized_constants_shell(*a, 3, shear=b["shear"])[1])
    assert abs(area - float(z["area"])) <= 1e-12 * float(z["area"])
    assert shell_rel(K, K.T) <= 1e-13
    V = np.random.default_rng(1).standard_normal((n, 2))
    KV = sum(S.shell_kernel_columns(b["x_end"], *b["bas"], b["C"], b["e3"], b["pc"], n, 3, U=V, shear=b["shear"])
             for b in bt)
    assert shell_rel(KV, K @ V) <= 1e-12
    Dhe = sum(S.shell_kernel_columns(b["x_end"], *b["bas"], b["C"], b["e3"], b["pc"], n, 3, eps="macro",
                                     shear=b["shear"]) for b in bt)
    assert shell_rel(Dhe, rhs) <= 1e-12


def _rigid(x, th, c):
    """Nodal values (N, 6) of the rigid motion w = th x x + c, om = th."""
    x = np.asarray(x)
    return np.hstack([np.cross(th, x) + c, np.tile(th, (len(x), 1))])


def _flat_or_curved(nn, warp):
    """One surface element with nn nodes: corners of a skewed quad or triangle, mid-edge and centre nodes at the
    parametric positions, x3 = warp (r^2 - s^2 + r s) (curved, warped)."""
    ref = np.array(S._REF_NODES[nn])
    r, s = ref[:, 0], ref[:, 1]
    x = np.stack([r + 0.1 * s, 0.9 * s + 0.05 * r * r, warp * (r * r - s * s + r * s)], 1)
    return jnp.asarray(x)


@pytest.mark.parametrize("nn, shear", [(4, "mitc4p"), (3, "mitc3p"), (8, "mitc9"), (9, "mitc9"), (6, "none")])
def test_shell_element_rigid_motion(nn, shear):
    """Every row of every element (membrane, bending, tied shear, MITC4+ membrane, MITC9 in-plane, MITC3+ bubble)
    gives zero strain under a rigid motion on a flat and on a curved warped element, an unknown rule stops, and the
    tied rotation columns of the quads carry no drilling part."""
    t = M.shell_tables(nn)
    phi, dphi = t["phi_qn"], t["dphi_dxi_qnp"]
    e3 = jnp.array([0.0, 0.0, 1.0])
    rng = np.random.default_rng(nn)
    for warp in (0.0, 0.2):
        x = _flat_or_curved(nn, warp)
        pts = S._shell_points(x, e3, phi, dphi, (0, 1, 2))
        B = np.asarray(S._shell_B(None, pts, x, e3, phi, (0, 1, 2), shear))
        u = _rigid(x, rng.standard_normal(3), rng.standard_normal(3)).ravel()
        assert np.abs(B @ u).max() <= 1e-13 * np.abs(B).max() * np.abs(u).max()
        if shear in ("mitc4p", "mitc9"):
            c = B[:, 6:].reshape(len(phi), 2, nn, 6)[..., 3:]
            assert np.abs(np.einsum("qiak,qk->qia", c, np.asarray(pts[5]))).max() <= 1e-14 * np.abs(c).max()
    if shear == "mitc3p":
        Bq = np.asarray(S._mitc3p_bubble(pts, x, e3, phi, (0, 1, 2)))
        assert Bq.shape == (7, 8, 2) and np.abs(Bq[:, :3]).max() == 0.0
    with pytest.raises(ValueError):
        S._shell_tied_shear(x, e3, phi, (0, 1, 2), "mitc4", pts[7])


def test_one_compile_per_shape():
    """Every trial/test of kernel_columns and shell_kernel_columns runs on one compiled program per shape."""
    d = load("p2_quad4")
    hb = tuple(jnp.asarray(d[k]) for k in ("x_end", "dphi_hi", "phi_hi", "W_hi", "C")) + (d["pc"], int(d["n_unique"]), 2,
                                                                                        int(d["n_sg"]))
    V = np.asarray(d["V"])[:, :1]
    S.kernel_columns(*hb, U=V)
    k = S._kernel_columns._cache_size()
    for t in "h12":
        for s in "h12":
            S.kernel_columns(*hb, U=V, trial=t, test=s)
    assert S._kernel_columns._cache_size() == k
    I = shell_line_inputs(shell_npz("line_beam_iea_s10"), 1)
    a = (I["x_end"],) + I["bas"] + (I["C"], I["e3"])
    W = np.ones((I["n"], 1))
    S.shell_kernel_columns(*a, I["pc"], I["n"], 1, U=W, perm=I["perm"], shear="mitc_line")
    k = S._shell_kernel_columns._cache_size()
    for t in "h1":
        for s in "h1":
            S.shell_kernel_columns(*a, I["pc"], I["n"], 1, U=W, trial=t, test=s, perm=I["perm"], shear="mitc_line")
    assert S._shell_kernel_columns._cache_size() == k


def test_persistent_cache_on():
    """opensg turns the JAX persistent compilation cache on."""
    d = jax.config.jax_compilation_cache_dir
    assert d and (d == os.environ.get("JAX_COMPILATION_CACHE_DIR") or d.endswith("opensg_jax"))
    assert jax.config.jax_persistent_cache_min_compile_time_secs == 0.0
