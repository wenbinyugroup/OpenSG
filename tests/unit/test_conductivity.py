"""Effective thermal conductivity of the solid model: the yaml key `conductivity` of the material blocks is the request.

The formulation is the mechanics of structure genome for the temperature field of Liu, Peng and Yu, Int. J. Heat Mass
Transfer 179 (2021) 121673, equations 8 to 14: one unknown per node, three unit temperature gradients as the loads,
K_eff = (D_gg + V0^T D_hg) / omega. Each test writes its own small SG into tmp_path and runs the engine through
plate_homo_2d, one test also through the `opensg <yaml>` command. The expected values are closed forms computed here
with numpy alone: one material (the rotated tensor itself), a laminate as a 1-D SG and as a layered 3-D SG (constant
normal flux through the plies), layers in a 2-D SG (parallel and series rules), and the square two-phase SG
(symmetry, the out-of-plane average, the Wiener bounds). Exact checks pass at 1e-12 relative to the largest entry.

Benchmark inputs: the conductivities are those of Liu (2021), the T700S fiber (10.2 along the fiber, 1.256 across,
W/(m K)) and the epoxy (0.18). The elastic constants are the stated inputs of test_cte.py (book Example 3.2 lamina,
the two isotropic phases). The conduction result does not depend on them."""
import difflib
import os
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

assert struct.calcsize("P") == 8

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

EXACT = 1e-12

# elastic inputs, as in test_cte.py
L_ENG = [140.0e9, 10.0e9, 10.0e9, 7.0e9, 7.0e9, 3.36e9, 0.3, 0.3, 0.49]
P1 = (73.0e9, 0.22, 5.0e-6)
P2 = (3.5e9, 0.35, 60.0e-6)
L_CTE = [-0.43e-6, 13.6e-6, 13.6e-6]

# conductivity inputs, W/(m K): Liu, Peng and Yu (2021)
FIBER_K = [10.2, 1.256, 1.256]          # T700S fiber, material axis 1 along the fiber
EPOXY_K = 0.18                          # epoxy matrix
FIBER_KT = 1.256                        # the fiber's transverse value, used as an isotropic phase


# ---------------------------------------------------------------- closed forms (numpy only)
def q_ply(t):
    """The ply rotation about y3 by t [deg]: K' = Q K Q^T."""
    th = np.deg2rad(t)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot_y1(t):
    th = np.deg2rad(t)
    c, s = np.cos(th), np.sin(th)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_y2(t):
    th = np.deg2rad(t)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def k_tensor(v):
    """The 3x3 tensor of 1, 3 or 6 values [k11 k22 k33 k23 k13 k12]."""
    v = np.atleast_1d(np.asarray(v, float))
    if v.size == 1:
        return v[0] * np.eye(3)
    if v.size == 3:
        return np.diag(v)
    k11, k22, k33, k23, k13, k12 = v
    return np.array([[k11, k12, k13], [k12, k22, k23], [k13, k23, k33]])


def six(K):
    """The six values [k11 k22 k33 k23 k13 k12] of a symmetric 3x3 tensor."""
    return [float(K[0, 0]), float(K[1, 1]), float(K[2, 2]), float(K[1, 2]), float(K[0, 2]), float(K[0, 1])]


# the T700S fiber with its axis turned 30 degrees about y2, then 20 degrees about y1: every entry not zero,
# K13 and K23 included
_R_TILT = _rot_y1(20.0) @ _rot_y2(30.0)
K_TILT = _R_TILT @ np.diag(FIBER_K) @ _R_TILT.T
K_TILT6 = six(K_TILT)


def laminate_k(K_list, h_list):
    """Plies stacked along y3 (constant normal flux, zero average fluctuation gradient):
    K33 = 1/<1/K33>, Ka3 = K33 <Ka3/K33>, Kab = <Kab - Ka3 K3b/K33> + Ka3 K3b/K33 (the barred terms)."""
    w = np.asarray(h_list, float) / np.sum(h_list)
    K33 = 1.0 / sum(wi / K[2, 2] for wi, K in zip(w, K_list))
    Ka3 = K33 * sum(wi * K[:2, 2] / K[2, 2] for wi, K in zip(w, K_list))
    Kab = sum(wi * (K[:2, :2] - np.outer(K[:2, 2], K[2, :2]) / K[2, 2]) for wi, K in zip(w, K_list))
    Kab = Kab + np.outer(Ka3, Ka3) / K33
    out = np.zeros((3, 3))
    out[:2, :2], out[:2, 2], out[2, :2], out[2, 2] = Kab, Ka3, Ka3, K33
    return out


def close(got, want, rtol=EXACT):
    got, want = np.asarray(got, float), np.asarray(want, float)
    assert got.shape == want.shape, (got.shape, want.shape)
    scale = np.abs(want).max()
    err = np.abs(got - want).max()
    assert err <= rtol * scale, "max error %.3e against %.3e x %.3e\n got  %s\n want %s" % (
        err, rtol, scale, got, want)


# ---------------------------------------------------------------- yaml writers (as in test_cte.py)
def _y(v):
    if isinstance(v, dict):
        return "{" + ", ".join("%s: %s" % (k, _y(x)) for k, x in v.items()) + "}"
    if isinstance(v, (list, tuple, np.ndarray)):
        return "[" + ", ".join(_y(x) for x in v) + "]"
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "%.17e" % float(v)
    return str(v)


def write_yaml(tmp_path, name, n_model, nodes, conn, mat_id, materials, frames=None, mesh=False):
    """Canonical spelling (cells 0-based, materials dict) or, with mesh=True, the mesh spelling
    (elements 1-based, materials list)."""
    lines = ["msg: solid", "n_model: %d" % n_model, "refined: 0", "nodes:"]
    lines += ["- " + _y([float(x) for x in nd]) for nd in nodes]
    if mesh:
        lines.append("elements:")
        lines += ["- " + _y([int(i) + 1 for i in c]) for c in conn]
    else:
        lines.append("cells:")
        lines += ["- " + _y([int(i) for i in c]) for c in conn]
    lines.append("mat_id: " + _y([int(m) for m in mat_id]))
    lines.append("materials:")
    if mesh:
        lines += ["- " + _y(m) for m in materials]
    else:
        lines += ["  %d: %s" % (k, _y(m)) for k, m in materials.items()]
    if frames is not None:
        lines.append("orientation:")
        lines += ["- " + _y([float(x) for x in f]) for f in frames]
    p = os.path.join(str(tmp_path), name + ".yaml")
    with open(p, "w") as f:
        f.write("\n".join(lines) + "\n")
    return p


def _with_header(path, line):
    """The yaml at path with one more header line above the mesh blocks."""
    with open(path) as f:
        text = f.read()
    with open(path, "w") as f:
        f.write(text.replace("refined: 0\n", "refined: 0\n" + line + "\n", 1))
    return path


def grid2d(n):
    """n x n quads on the unit square, z = 0, and the element centroids (x, y)."""
    cells = []
    for j in range(n):
        for i in range(n):
            k = j * (n + 1) + i
            cells.append([k, k + 1, k + n + 2, k + n + 1])
    nodes = [[i / n, j / n, 0.0] for j in range(n + 1) for i in range(n + 1)]
    cen = [((i + 0.5) / n, (j + 0.5) / n) for j in range(n) for i in range(n)]
    return nodes, cells, cen


def grid3d(n):
    """n x n x n hexahedra on the unit cube, and the element centroids (x, y, z)."""
    def nid(i, j, k):
        return (k * (n + 1) + j) * (n + 1) + i
    nodes = [[i / n, j / n, k / n] for k in range(n + 1) for j in range(n + 1) for i in range(n + 1)]
    cells, cen = [], []
    for k in range(n):
        for j in range(n):
            for i in range(n):
                cells.append([nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                              nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1),
                              nid(i, j + 1, k + 1)])
                cen.append(((i + 0.5) / n, (j + 0.5) / n, (k + 0.5) / n))
    return nodes, cells, cen


def line1d(h_list):
    """One linear element per ply, plies stacked from 0 along y3."""
    z = np.concatenate([[0.0], np.cumsum(h_list)])
    return [[float(v)] for v in z], [[k, k + 1] for k in range(len(h_list))]


def fiber_block(k=FIBER_K, angle=0.0, cte=None):
    """Lamina elastic constants (type 1) with a conductivity in material axes."""
    m = {"type": 1, "engineering": L_ENG}
    if angle:
        m["angle"] = float(angle)
    if cte is not None:
        m["cte"] = cte
    if k is not None:
        m["conductivity"] = k
    return m


def iso_block(E, nu, k, cte=None):
    m = {"type": 0, "E": E, "nu": nu}
    if cte is not None:
        m["cte"] = cte
    if k is not None:
        m["conductivity"] = k
    return m


def mesh_block(name, k, angle=0.0):
    """A material of the mesh spelling (list entry with a name), lamina elastic constants."""
    m = {"name": name, "elastic": {"E": L_ENG[0:3], "G": L_ENG[3:6], "nu": L_ENG[6:9]}}
    if angle:
        m["angle"] = float(angle)
    if k is not None:
        m["conductivity"] = k
    return m


def run(path, tmp_path, n_model=3, refined=0):
    from opensg_solid.sg_homo import plate_homo_2d
    return plate_homo_2d(path, n_model=n_model, refined=refined, plot=False, workdir=str(tmp_path),
                         recovery=False, solver="direct")


def out_of(path, tmp_path):
    return os.path.join(str(tmp_path), os.path.splitext(os.path.basename(path))[0] + ".out")


def k_of(r):
    assert "k_eff" in r, "no k_eff in the result: %s" % sorted(r)
    K = np.asarray(r["k_eff"], float)
    assert K.shape == (3, 3), K.shape
    return K


def _knum_value(v):
    return float("%.7E" % v)


ROW30 = [np.sin(np.deg2rad(30.0)), 0.0, np.cos(np.deg2rad(30.0)),
         np.cos(np.deg2rad(30.0)), 0.0, -np.sin(np.deg2rad(30.0)), 0.0, 1.0, 0.0]   # = the ply angle 30


def _one_material_mesh(kind):
    if kind == "1d":
        nodes, cells = line1d([0.25, 0.25, 0.25, 0.25])
    elif kind == "2d":
        nodes, cells, _ = grid2d(4)
    else:
        nodes, cells, _ = grid3d(2)
    return nodes, cells


# ---------------------------------------------------------------- the design's API (sg_thermal)
def test_api_values_tensor_and_rotation():
    from opensg_solid import sg_thermal as st
    assert np.array_equal(st.thermal_values(0.18, "m", "conductivity"), [0.18, 0.18, 0.18, 0, 0, 0])
    assert np.array_equal(st.thermal_values(FIBER_K, "m", "conductivity"), FIBER_K + [0, 0, 0])
    assert np.array_equal(st.thermal_values(K_TILT6, "m", "conductivity"), K_TILT6)
    close(st.sym_tensor(np.asarray(K_TILT6), "conductivity"), K_TILT, rtol=0.0)
    close(st.voigt(K_TILT, "conductivity"), K_TILT6, rtol=0.0)
    close(st.rotate_tensor(K_TILT, 30.0), q_ply(30.0) @ K_TILT @ q_ply(30.0).T, rtol=1e-15)
    rng = np.random.default_rng(11)
    M, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    M = M * np.sign(np.linalg.det(M))
    close(st.rotate_tensor(K_TILT, 0.0, frame=M), M.T @ K_TILT @ M, rtol=1e-14)


@pytest.mark.parametrize("bad", [[1.0, 2.0], [1.0, 2.0, 3.0, 4.0], [1.0] * 5, [1.0] * 7, "0.5", float("nan")])
def test_api_refuses_naming_the_material(bad):
    from opensg_solid import sg_thermal as st
    with pytest.raises(ValueError) as e:
        st.thermal_values(bad, "resin_x", "conductivity")
    assert "resin_x" in str(e.value) and "\n" not in str(e.value)


# ---------------------------------------------------------------- one material, rotated: K_eff = Q K Q^T
@pytest.mark.parametrize("kind", ["1d", "2d", "3d"])
@pytest.mark.parametrize("route", ["angle", "frame"])
@pytest.mark.parametrize("k", ["ortho", "full"])
def test_one_material_gives_its_rotated_tensor(tmp_path, kind, route, k):
    kv = FIBER_K if k == "ortho" else K_TILT6
    nodes, cells = _one_material_mesh(kind)
    if route == "angle":
        p = write_yaml(tmp_path, "one", 3, nodes, cells, [1] * len(cells), {1: fiber_block(kv, angle=30.0)})
    else:
        p = write_yaml(tmp_path, "one", 3, nodes, cells, [1] * len(cells), {1: fiber_block(kv)},
                       frames=[ROW30] * len(cells))
    r = run(p, tmp_path)
    close(k_of(r), q_ply(30.0) @ k_tensor(kv) @ q_ply(30.0).T)


@pytest.mark.parametrize("kind", ["1d", "2d", "3d"])
def test_one_material_unrotated(tmp_path, kind):
    nodes, cells = _one_material_mesh(kind)
    p = write_yaml(tmp_path, "one0", 3, nodes, cells, [1] * len(cells), {1: fiber_block(K_TILT6)})
    close(k_of(run(p, tmp_path)), K_TILT)


def test_random_element_frame_keeps_the_spectrum(tmp_path):
    """Any proper rotation frame: K_eff is symmetric with the eigenvalues and the trace of K."""
    rng = np.random.default_rng(5)
    R, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    R = R * np.sign(np.linalg.det(R))
    nodes, cells, _ = grid3d(2)
    p = write_yaml(tmp_path, "frame_rand", 3, nodes, cells, [1] * len(cells), {1: fiber_block(K_TILT6)},
                   frames=[R.ravel()] * len(cells))
    K = k_of(run(p, tmp_path))
    close(K, K.T)
    close(np.linalg.eigvalsh(K), np.linalg.eigvalsh(K_TILT))
    close([np.trace(K)], [np.trace(K_TILT)])


# ---------------------------------------------------------------- laminates: constant normal flux
def test_laminate_1d_sg_with_off_axis_plies(tmp_path):
    angles, h = [0.0, 30.0, -45.0, 90.0, 0.0], [0.1e-3, 0.2e-3, 0.15e-3, 0.25e-3, 0.3e-3]
    kv = [K_TILT6, K_TILT6, FIBER_K, K_TILT6, EPOXY_K]
    nodes, cells = line1d(h)
    mats = [mesh_block("ply%d" % (j + 1), kv[j], angles[j]) for j in range(5)]
    p = write_yaml(tmp_path, "lam", 3, nodes, cells, [1, 2, 3, 4, 5], mats, mesh=True)
    K_list = [q_ply(t) @ k_tensor(v) @ q_ply(t).T for t, v in zip(angles, kv)]
    assert abs(K_list[1][0, 2]) > 0.1 and abs(K_list[1][1, 2]) > 0.1      # the off-axis plies couple y3
    close(k_of(run(p, tmp_path)), laminate_k(K_list, h))


def test_laminate_as_a_layered_3d_sg(tmp_path):
    """Two layers along y3 (the mesh z) in a 3-D SG: the same closed form as the 1-D SG."""
    nodes, cells, cen = grid3d(2)
    mat = [1 if c[2] < 0.5 else 2 for c in cen]
    p = write_yaml(tmp_path, "lam3d", 3, nodes, cells, mat,
                   {1: fiber_block(K_TILT6, angle=30.0), 2: fiber_block(FIBER_K, angle=-60.0)})
    K_list = [q_ply(30.0) @ K_TILT @ q_ply(30.0).T, q_ply(-60.0) @ k_tensor(FIBER_K) @ q_ply(-60.0).T]
    close(k_of(run(p, tmp_path)), laminate_k(K_list, [0.5, 0.5]))


# ---------------------------------------------------------------- 2-D SG: layers, the square two-phase SG
def _layers_2d(tmp_path, name, mixed=False):
    """A 2-D SG (the mesh x, y = y2, y3), the fiber material where x < 0.25, epoxy elsewhere: layers normal to y2,
    continuous along y1 and y3. mixed=True splits the first quad into two triangles."""
    n = 4
    nodes, cells, cen = grid2d(n)
    mat = [1 if c[0] < 0.25 else 2 for c in cen]
    if mixed:
        cells = [[0, 1, n + 2], [0, n + 2, n + 1]] + cells[1:]
        mat = [mat[0], mat[0]] + mat[1:]
    return write_yaml(tmp_path, name, 3, nodes, cells, mat,
                      {1: fiber_block(FIBER_K), 2: iso_block(P2[0], P2[1], EPOXY_K)})


def _layers_2d_want():
    v = 0.25
    k11 = v * FIBER_K[0] + (1 - v) * EPOXY_K                       # along the fiber, out of the SG plane
    k22 = 1.0 / (v / FIBER_K[1] + (1 - v) / EPOXY_K)               # across the layers: series
    k33 = v * FIBER_K[2] + (1 - v) * EPOXY_K                       # along the layers in the plane: parallel
    return np.diag([k11, k22, k33])


@pytest.mark.parametrize("mixed", [False, True])
def test_layers_in_a_2d_sg(tmp_path, mixed):
    K = k_of(run(_layers_2d(tmp_path, "layers", mixed), tmp_path))
    close(K, _layers_2d_want())


def _square(tmp_path, name, cte=False, k=True):
    """The unit square, 4 x 4 quads, the inner 2 x 2 block isotropic phase 1 (the fiber's transverse value),
    the rest epoxy. Volume fraction of phase 1: 0.25."""
    nodes, cells, cen = grid2d(4)
    mat = [1 if (0.25 < c[0] < 0.75 and 0.25 < c[1] < 0.75) else 2 for c in cen]
    mats = {1: iso_block(P1[0], P1[1], FIBER_KT if k else None, P1[2] if cte else None),
            2: iso_block(P2[0], P2[1], EPOXY_K if k else None, P2[2] if cte else None)}
    return write_yaml(tmp_path, name, 3, nodes, cells, mat, mats)


V_SQ = 0.25
K_PAR = V_SQ * FIBER_KT + (1 - V_SQ) * EPOXY_K
K_SER = 1.0 / (V_SQ / FIBER_KT + (1 - V_SQ) / EPOXY_K)


def _check_square(K, periodic=None):
    close(K, K.T)
    assert abs(K[0, 0] - K_PAR) <= EXACT * K_PAR, (K[0, 0], K_PAR)         # out of the plane: the average
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert abs(K[i, j]) <= 1e-10 * K_PAR, K
    assert abs(K[1, 1] - K[2, 2]) <= 1e-10 * K_PAR, K                       # square symmetry in the plane
    for d in (1, 2):
        assert K_SER < K[d, d] < K_PAR, (K[d, d], K_SER, K_PAR)             # the Wiener bounds
        if periodic is not None:
            assert K[d, d] >= periodic[d, d] * (1 - 1e-12), (K[d, d], periodic[d, d])


def test_square_two_phase_sg(tmp_path):
    _check_square(k_of(run(_square(tmp_path, "square"), tmp_path)))


# ---------------------------------------------------------------- the aperiodic mode, `omega:`
def test_aperiodic_mode(tmp_path):
    nodes, cells, _ = grid2d(4)
    p = write_yaml(tmp_path, "aper_one", 3, nodes, cells, [1] * len(cells), {1: fiber_block(K_TILT6, angle=30.0)})
    close(k_of(run(_with_header(p, "aperiodic: 1"), tmp_path)), q_ply(30.0) @ K_TILT @ q_ply(30.0).T)
    Kp = k_of(run(_square(tmp_path, "sq_per"), tmp_path))
    Ka = k_of(run(_with_header(_square(tmp_path, "sq_aper"), "aperiodic: 1"), tmp_path))
    _check_square(Ka, periodic=Kp)          # w = 0 on the boundary: a stiffer bound, still below the average


def test_omega_key_scales_the_conductivity(tmp_path):
    K0 = k_of(run(_square(tmp_path, "sq"), tmp_path))
    K1 = k_of(run(_with_header(_square(tmp_path, "sq_omega"), "omega: 2.0"), tmp_path))
    close(2.0 * K1, K0)


def test_mixed_triangles_and_quads_one_material(tmp_path):
    n = 4
    nodes, cells, _ = grid2d(n)
    cells = [[0, 1, n + 2], [0, n + 2, n + 1]] + cells[1:]
    p = write_yaml(tmp_path, "mixed_one", 3, nodes, cells, [1] * len(cells), {1: fiber_block(K_TILT6, angle=30.0)})
    close(k_of(run(p, tmp_path)), q_ply(30.0) @ K_TILT @ q_ply(30.0).T)


# ---------------------------------------------------------------- the yaml reader
@pytest.mark.parametrize("mesh", [False, True])
@pytest.mark.parametrize("kv", [EPOXY_K, FIBER_K, K_TILT6])
def test_reader_one_three_six_values(tmp_path, kv, mesh):
    nodes, cells, _ = grid2d(2)
    mats = [mesh_block("lam", kv)] if mesh else {1: fiber_block(kv)}
    p = write_yaml(tmp_path, "reader", 3, nodes, cells, [1] * len(cells), mats, mesh=mesh)
    close(k_of(run(p, tmp_path)), k_tensor(kv))


BAD = {"two": [1.0, 2.0], "four": [1.0, 2.0, 3.0, 4.0], "five": [1.0] * 5, "seven": [1.0] * 7,
       "quoted": "'0.5'", "quoted_in_list": ["'0.5'", 0.6, 0.7], "nan": ".nan", "nan_in_list": [0.5, ".nan", 0.7]}


@pytest.mark.parametrize("mesh", [False, True])
@pytest.mark.parametrize("bad", sorted(BAD))
def test_reader_refuses_in_one_line(tmp_path, bad, mesh):
    nodes, cells, _ = grid2d(2)
    mats = [mesh_block("resin_x", BAD[bad])] if mesh else {1: fiber_block(BAD[bad])}
    p = write_yaml(tmp_path, "bad", 3, nodes, cells, [1] * len(cells), mats, mesh=mesh)
    with pytest.raises(ValueError) as e:
        run(p, tmp_path)
    msg = str(e.value)
    assert "conductivity" in msg and "\n" not in msg, msg
    if mesh:
        assert "resin_x" in msg, msg


@pytest.mark.parametrize("mesh", [False, True])
def test_reader_refuses_a_material_without_the_key(tmp_path, mesh):
    nodes, cells, cen = grid2d(2)
    mat = [1 if c[0] < 0.5 else 2 for c in cen]
    if mesh:
        mats = [mesh_block("fiber_a", FIBER_K), mesh_block("matrix_b", None)]
    else:
        mats = {1: fiber_block(FIBER_K), 2: iso_block(P2[0], P2[1], None)}
    p = write_yaml(tmp_path, "missing", 3, nodes, cells, mat, mats, mesh=mesh)
    with pytest.raises(ValueError) as e:
        run(p, tmp_path)
    msg = str(e.value)
    assert "conductivity" in msg and "\n" not in msg, msg
    if mesh:
        assert "matrix_b" in msg and "fiber_a" not in msg, msg


# ---------------------------------------------------------------- no key, the .out block, cte and conductivity
def _out_lines(path):
    with open(path) as f:
        return [s for s in f.read().splitlines() if not s.strip().startswith("Time taken")]


def _drop_block(lines, title):
    """The lines without the block that starts at the line holding title: the title, the lines after it up to the
    next blank line, and the one blank line before it."""
    h = [i for i, s in enumerate(lines) if title in s]
    assert len(h) == 1, (title, h)
    i0, i1 = h[0], h[0] + 1
    while i1 < len(lines) and lines[i1].strip():
        i1 += 1
    if i0 > 0 and not lines[i0 - 1].strip():
        i0 -= 1
    return lines[:i0] + lines[i1:]


def test_no_key_no_block_and_the_rest_of_the_out_unchanged(tmp_path):
    from opensg_solid.io.k_file import read_k_blocks
    da, db = tmp_path / "without", tmp_path / "with"
    da.mkdir()
    db.mkdir()
    pa, pb = _square(da, "sq", k=False), _square(db, "sq", k=True)
    ra, rb = run(pa, da), run(pb, db)
    assert "k_eff" not in ra
    with open(out_of(pa, da)) as f:
        assert "conductivity" not in f.read().lower()
    assert "conductivity" not in read_k_blocks(out_of(pa, da))
    close(rb["C_eff"], ra["C_eff"], rtol=1e-13)
    la, lb = _out_lines(out_of(pa, da)), _out_lines(out_of(pb, db))
    rest = _drop_block(lb, "The Effective Thermal Conductivity")
    assert rest == la, "\n".join(difflib.unified_diff(la, rest, lineterm=""))


def test_out_block_reads_back(tmp_path):
    from opensg_solid.io.k_file import read_k_blocks
    p = _layers_2d(tmp_path, "layers_rb")
    K = k_of(run(p, tmp_path))
    k = read_k_blocks(out_of(p, tmp_path))
    assert "conductivity" in k
    got = np.asarray(k["conductivity"])
    assert got.shape == (3, 3)
    assert np.array_equal(got, np.vectorize(_knum_value)(K))


def test_cte_and_conductivity_in_one_yaml(tmp_path):
    from opensg_solid.io.k_file import read_k_blocks
    dc, dk, db = tmp_path / "cte", tmp_path / "k", tmp_path / "both"
    for d in (dc, dk, db):
        d.mkdir()
    pc, pk, pb = _square(dc, "sq", cte=True, k=False), _square(dk, "sq", k=True), _square(db, "sq", cte=True, k=True)
    rc, rk, rb = run(pc, dc), run(pk, dk), run(pb, db)
    for key in ("C_eff", "cte_eff", "beta_eff"):
        close(rb[key], rc[key], rtol=1e-13)
    close(k_of(rb), k_of(rk))
    kb = read_k_blocks(out_of(pb, db))
    assert np.array_equal(kb["cte"], read_k_blocks(out_of(pc, dc))["cte"])
    assert np.asarray(kb["conductivity"]).shape == (3, 3)
    lb = _out_lines(out_of(pb, db))
    i_cte = [i for i, s in enumerate(lb) if "Thermal Expansion" in s]
    i_k = [i for i, s in enumerate(lb) if "The Effective Thermal Conductivity" in s]
    assert len(i_cte) == 1 and len(i_k) == 1 and i_cte[0] < i_k[0], (i_cte, i_k)
    assert _drop_block(lb, "The Effective Thermal Conductivity") == _out_lines(out_of(pc, dc))


@pytest.mark.parametrize("n_model", [1, 2])
def test_plate_and_beam_note_and_no_block(tmp_path, capsys, n_model):
    nodes, cells, _ = grid2d(4)
    p = write_yaml(tmp_path, "pb_%d" % n_model, n_model, nodes, cells, [1] * len(cells),
                   {1: iso_block(P1[0], P1[1], FIBER_KT)})
    capsys.readouterr()
    r = run(p, tmp_path, n_model=n_model)
    printed = capsys.readouterr().out
    notes = [s for s in printed.splitlines() if "NOTE" in s and "conductivity" in s.lower()]
    assert len(notes) == 1, printed
    assert "k_eff" not in r
    with open(out_of(p, tmp_path)) as f:
        assert "conductivity" not in f.read().lower()


# ---------------------------------------------------------------- the opensg command
def test_opensg_command_writes_the_block(tmp_path):
    from opensg_solid.io.k_file import read_k_blocks
    d = tmp_path / "cli"
    d.mkdir()
    p = _layers_2d(d, "layers_cli")
    exe = shutil.which("opensg")
    cmd = [exe, os.path.basename(p)] if exe else [
        sys.executable, "-c", "import sys; from opensg_solid.cli import main; main(sys.argv[1:])",
        os.path.basename(p)]
    out = subprocess.run(cmd, cwd=str(d), capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout + out.stderr
    k = read_k_blocks(os.path.join(str(d), "layers_cli.out"))
    close(k["conductivity"], _layers_2d_want(), rtol=1e-7)     # 8 printed digits
