"""Thermal coefficients of the solid, plate and beam models: the yaml key `cte` of the material blocks is the request.

Each test writes its own small SG into tmp_path and runs the engine. The expected values are closed forms computed
here with numpy alone: one material (the CTE column itself), the ply rotation of the strain column, the laminate
as a 1-D SG (book Eq. 4.74 and 4.77 with 4.69), and the two-phase identity between the effective stiffness and the
effective thermal stress coefficients. The plate and beam models: the free expansion of one material, the thermal
stress resultants of a laminate (classical lamination theory, book Eq. 5.60 to 5.62) and of a beam section of two
materials with zero Poisson ratios. Exact checks pass at 1e-8 relative to the largest entry, the iterative routes at
1e-5."""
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

EXACT = 1e-8
ROUTE = 1e-5

# lamina L: book Example 3.2 constants, Example 3.6 CTEs with a3 = a2
L_ENG = [140.0e9, 10.0e9, 10.0e9, 7.0e9, 7.0e9, 3.36e9, 0.3, 0.3, 0.49]
L_CTE = [-0.43e-6, 13.6e-6, 13.6e-6]
# the two phases of the two-phase checks
P1 = (73.0e9, 0.22, 5.0e-6)
P2 = (3.5e9, 0.35, 60.0e-6)


# ---------------------------------------------------------------- closed forms (numpy only)
def r_eps(t):
    """Voigt strain rotation for the ply angle t [deg] about y3, order [11 22 33 23 13 12], engineering shears."""
    th = np.deg2rad(t)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c * c, s * s, 0, 0, 0, -s * c],
                     [s * s, c * c, 0, 0, 0, s * c],
                     [0, 0, 1, 0, 0, 0],
                     [0, 0, 0, c, s, 0],
                     [0, 0, 0, -s, c, 0],
                     [2 * s * c, -2 * s * c, 0, 0, 0, c * c - s * s]])


def r_sig(t):
    """Voigt stress rotation that goes with r_eps: R_sig = R_eps^-T."""
    return np.linalg.inv(r_eps(t)).T


def c_ortho(eng):
    """6x6 stiffness from E1 E2 E3 G12 G13 G23 nu12 nu13 nu23."""
    E1, E2, E3, G12, G13, G23, n12, n13, n23 = eng
    S = np.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / E1, 1 / E2, 1 / E3
    S[0, 1] = S[1, 0] = -n12 / E1
    S[0, 2] = S[2, 0] = -n13 / E1
    S[1, 2] = S[2, 1] = -n23 / E2
    S[3, 3], S[4, 4], S[5, 5] = 1 / G23, 1 / G13, 1 / G12
    return np.linalg.inv(S)


def c_iso(E, nu):
    G = E / (2 * (1 + nu))
    return c_ortho([E, E, E, G, G, G, nu, nu, nu])


def col3(a):
    return np.array([a[0], a[1], a[2], 0.0, 0.0, 0.0])


def laminate_cte(C_list, a_list, h_list):
    """Book (4.74) and (4.77) with (4.69): e = (11, 22, 12), t = (33, 23, 13), plies along y3."""
    e, t = [0, 1, 5], [2, 3, 4]
    w = np.asarray(h_list, float) / np.sum(h_list)
    Qs, QSs, Qa, at_s, SQa = [], [], [], [], []
    for C, a in zip(C_list, a_list):
        S = np.linalg.inv(C)
        Q = np.linalg.inv(S[np.ix_(e, e)])
        Set = S[np.ix_(e, t)]
        Qs.append(Q)
        QSs.append(Q @ Set)
        Qa.append(Q @ a[e])
        at_s.append(a[t] - Set.T @ Q @ a[e])
    Qst = sum(wi * Q for wi, Q in zip(w, Qs))
    QSet = sum(wi * X for wi, X in zip(w, QSs))
    Qae = sum(wi * X for wi, X in zip(w, Qa))
    ae = np.linalg.solve(Qst, Qae)
    Set_st = np.linalg.solve(Qst, QSet)
    at = sum(wi * X for wi, X in zip(w, at_s)) + Set_st.T @ Qst @ ae
    out = np.zeros(6)
    out[e], out[t] = ae, at
    return out


def two_phase_beta(Cbar, C1, C2, b1, b2):
    """T18: beta = (Cbar - C2)(C1 - C2)^-1 b1 + (Cbar - C1)(C2 - C1)^-1 b2."""
    return ((Cbar - C2) @ np.linalg.solve(C1 - C2, b1)
            + (Cbar - C1) @ np.linalg.solve(C2 - C1, b2))


def close(got, want, rtol=EXACT):
    got, want = np.asarray(got, float), np.asarray(want, float)
    scale = np.abs(want).max()
    err = np.abs(got - want).max()
    assert err <= rtol * scale, "max error %.3e against %.3e x %.3e\n got  %s\n want %s" % (
        err, rtol, scale, got, want)


# ---------------------------------------------------------------- yaml writers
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
    if mesh:
        lines.append("materials:")
        lines += ["- " + _y(m) for m in materials]
    else:
        lines.append("materials:")
        lines += ["  %d: %s" % (k, _y(m)) for k, m in materials.items()]
    if frames is not None:
        lines.append("orientation:")
        lines += ["- " + _y([float(x) for x in f]) for f in frames]
    p = os.path.join(str(tmp_path), name + ".yaml")
    with open(p, "w") as f:
        f.write("\n".join(lines) + "\n")
    return p


def grid2d(n, hole=None):
    """n x n quads on the unit square, z = 0. hole: (i0, i1) removes the block i0 <= i, j < i1."""
    cells, inner = [], []
    for j in range(n):
        for i in range(n):
            if hole and hole[0] <= i < hole[1] and hole[0] <= j < hole[1]:
                continue
            k = j * (n + 1) + i
            cells.append([k, k + 1, k + n + 2, k + n + 1])
            inner.append(bool(n // 4 <= i < n - n // 4 and n // 4 <= j < n - n // 4))
    nodes = [[i / n, j / n, 0.0] for j in range(n + 1) for i in range(n + 1)]
    used = sorted({v for c in cells for v in c})
    new = {v: k for k, v in enumerate(used)}
    return [nodes[v] for v in used], [[new[v] for v in c] for c in cells], inner


def grid3d(n):
    """n x n x n hexahedra on the unit cube."""
    def nid(i, j, k):
        return (k * (n + 1) + j) * (n + 1) + i
    nodes = [[i / n, j / n, k / n] for k in range(n + 1) for j in range(n + 1) for i in range(n + 1)]
    cells = []
    for k in range(n):
        for j in range(n):
            for i in range(n):
                cells.append([nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                              nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1),
                              nid(i, j + 1, k + 1)])
    return nodes, cells


def line1d(h_list):
    """One linear element per ply, plies stacked from 0."""
    z = np.concatenate([[0.0], np.cumsum(h_list)])
    return [[float(v)] for v in z], [[k, k + 1] for k in range(len(h_list))]


def lam_block(angle=0.0, cte=L_CTE):
    m = {"type": 1, "engineering": L_ENG}
    if angle:
        m["angle"] = float(angle)
    if cte is not None:
        m["cte"] = cte
    return m


def iso_block(E, nu, cte):
    m = {"type": 0, "E": E, "nu": nu}
    if cte is not None:
        m["cte"] = cte
    return m


def run(path, tmp_path, n_model=3, solver="direct", refined=0):
    from opensg_solid.sg_homo import plate_homo_2d
    return plate_homo_2d(path, n_model=n_model, refined=refined, plot=False, workdir=str(tmp_path),
                         recovery=False, solver=solver)


def out_of(path, tmp_path):
    return os.path.join(str(tmp_path), os.path.splitext(os.path.basename(path))[0] + ".out")


def check_reciprocity(r):
    assert r["cte_reciprocity"] < 1e-10, r["cte_reciprocity"]


# ---------------------------------------------------------------- 1: one material, a = cte
def _one_material_sg(kind, tmp_path, block):
    if kind == "1d":
        nodes, cells = line1d([0.25, 0.25, 0.25, 0.25])
    elif kind == "2d":
        nodes, cells, _ = grid2d(4)
    elif kind == "2d_hole":
        nodes, cells, _ = grid2d(4, hole=(1, 3))
    else:
        nodes, cells = grid3d(2)
    return write_yaml(tmp_path, "one_" + kind, 3, nodes, cells, [1] * len(cells), {1: block})


@pytest.mark.parametrize("kind", ["1d", "2d", "2d_hole", "3d"])
def test_one_material_gives_its_own_cte(tmp_path, kind):
    r = run(_one_material_sg(kind, tmp_path, lam_block()), tmp_path)
    close(r["cte_eff"], col3(L_CTE))
    close(r["beta_eff"], np.asarray(r["C_eff"]) @ col3(L_CTE))
    check_reciprocity(r)


# ---------------------------------------------------------------- 2, 3: ply angle and element frames
A30 = np.array([3.0775e-6, 10.0925e-6, 13.6e-6, 0.0, 0.0, -12.1503e-6])


def test_ply_angle_30_rotates_the_cte_as_a_strain(tmp_path):
    want = r_eps(30.0) @ col3(L_CTE)
    close(want, A30, rtol=1e-5)                    # the printed numbers of the specification, 5 digits
    r = run(_one_material_sg("2d", tmp_path, lam_block(angle=30.0)), tmp_path)
    close(r["cte_eff"], want)
    check_reciprocity(r)


def test_element_frames_equal_to_the_ply_angle(tmp_path):
    t = np.deg2rad(30.0)
    row = [np.sin(t), 0.0, np.cos(t), np.cos(t), 0.0, -np.sin(t), 0.0, 1.0, 0.0]
    nodes, cells, _ = grid2d(4)
    pa = write_yaml(tmp_path, "angle30", 3, nodes, cells, [1] * len(cells), {1: lam_block(angle=30.0)})
    pf = write_yaml(tmp_path, "frame30", 3, nodes, cells, [1] * len(cells), {1: lam_block()},
                    frames=[row] * len(cells))
    ra, rf = run(pa, tmp_path), run(pf, tmp_path)
    close(rf["C_eff"], ra["C_eff"])                # the frame rows are the 30 degree ply angle
    close(rf["cte_eff"], ra["cte_eff"])
    close(rf["cte_eff"], r_eps(30.0) @ col3(L_CTE))
    check_reciprocity(rf)


# ---------------------------------------------------------------- 4: laminate as a 1-D SG
def test_laminate_1d_sg_book_4_74_4_77(tmp_path):
    angles, h = [0.0, 30.0, -30.0, 90.0], [0.125e-3] * 4
    nodes, cells = line1d(h)
    mats = []
    for k, t in enumerate(angles):
        m = {"name": "ply%d" % (k + 1),
             "elastic": {"E": L_ENG[0:3], "G": L_ENG[3:6], "nu": L_ENG[6:9]},
             "cte": L_CTE}
        if t:
            m["angle"] = t
        mats.append(m)
    p = write_yaml(tmp_path, "lam", 3, nodes, cells, [1, 2, 3, 4], mats, mesh=True)
    r = run(p, tmp_path)
    C_list = [r_sig(t) @ c_ortho(L_ENG) @ r_sig(t).T for t in angles]
    a_list = [r_eps(t) @ col3(L_CTE) for t in angles]
    close(r["cte_eff"], laminate_cte(C_list, a_list, h))
    check_reciprocity(r)


# ---------------------------------------------------------------- 5, 10: two phases
def _two_phase(tmp_path, dim, cte2=True, n=4, name=None):
    if dim == 2:
        nodes, cells, inner = grid2d(n)
        mat_id = [1 if x else 2 for x in inner]
    else:
        nodes, cells = grid3d(2)
        mat_id = [1] + [2] * (len(cells) - 1)
    mats = {1: iso_block(P1[0], P1[1], P1[2]), 2: iso_block(P2[0], P2[1], P2[2] if cte2 else None)}
    return write_yaml(tmp_path, name or "two_%dd" % dim, 3, nodes, cells, mat_id, mats)


@pytest.mark.parametrize("dim", [2, 3])
def test_two_phase_identity(tmp_path, dim):
    r = run(_two_phase(tmp_path, dim), tmp_path)
    C1, C2 = c_iso(P1[0], P1[1]), c_iso(P2[0], P2[1])
    b1, b2 = C1 @ (P1[2] * col3([1, 1, 1])), C2 @ (P2[2] * col3([1, 1, 1]))
    Cbar = np.asarray(r["C_eff"])
    close(r["beta_eff"], two_phase_beta(Cbar, C1, C2, b1, b2))
    close(r["cte_eff"], np.linalg.solve(Cbar, r["beta_eff"]))
    check_reciprocity(r)


def test_material_without_cte_counts_as_zero(tmp_path):
    r = run(_two_phase(tmp_path, 2, cte2=False), tmp_path)
    C1, C2 = c_iso(P1[0], P1[1]), c_iso(P2[0], P2[1])
    b1 = C1 @ (P1[2] * col3([1, 1, 1]))
    close(r["beta_eff"], two_phase_beta(np.asarray(r["C_eff"]), C1, C2, b1, np.zeros(6)))
    check_reciprocity(r)


# ---------------------------------------------------------------- the aperiodic mode, `omega:`, a mixed mesh
def _with_header(path, line):
    """The yaml at path with one more header line above the mesh blocks."""
    with open(path) as f:
        text = f.read()
    with open(path, "w") as f:
        f.write(text.replace("refined: 0\n", "refined: 0\n" + line + "\n", 1))
    return path


def _two_phase_columns():
    C1, C2 = c_iso(P1[0], P1[1]), c_iso(P2[0], P2[1])
    return C1, C2, C1 @ (P1[2] * col3([1, 1, 1])), C2 @ (P2[2] * col3([1, 1, 1]))


def test_aperiodic_mode(tmp_path):
    nodes, cells, _ = grid2d(4)
    p = write_yaml(tmp_path, "aper_one", 3, nodes, cells, [1] * len(cells), {1: lam_block(angle=30.0)})
    r = run(_with_header(p, "aperiodic: true"), tmp_path)
    close(r["cte_eff"], r_eps(30.0) @ col3(L_CTE))
    check_reciprocity(r)
    r = run(_with_header(_two_phase(tmp_path, 2, name="aper_two"), "aperiodic: true"), tmp_path)
    C1, C2, b1, b2 = _two_phase_columns()
    close(r["beta_eff"], two_phase_beta(np.asarray(r["C_eff"]), C1, C2, b1, b2))
    check_reciprocity(r)


def test_omega_key_scales_beta_and_keeps_the_cte(tmp_path):
    r0 = run(_two_phase(tmp_path, 2), tmp_path)
    r1 = run(_with_header(_two_phase(tmp_path, 2, name="two_2d_omega"), "omega: 2.0"), tmp_path)
    close(r1["cte_eff"], r0["cte_eff"])
    close(2.0 * np.asarray(r1["beta_eff"]), r0["beta_eff"])
    close(2.0 * np.asarray(r1["C_eff"]), r0["C_eff"])


def test_mixed_triangles_and_quads_two_phase_identity(tmp_path):
    n = 4
    nodes, cells, inner = grid2d(n)
    mat_id = [1 if x else 2 for x in inner]
    cells = [[0, 1, n + 2], [0, n + 2, n + 1]] + cells[1:]      # the first quad as two triangles
    mat_id = [mat_id[0], mat_id[0]] + mat_id[1:]
    r = run(write_yaml(tmp_path, "two_2d_mixed", 3, nodes, cells, mat_id,
                       {1: iso_block(*P1), 2: iso_block(*P2)}), tmp_path)
    C1, C2, b1, b2 = _two_phase_columns()
    close(r["beta_eff"], two_phase_beta(np.asarray(r["C_eff"]), C1, C2, b1, b2))
    check_reciprocity(r)


# ---------------------------------------------------------------- 6: the rotations of step 1
def test_rotations_keep_the_strain_energy():
    from opensg_solid.sg_materials import (_rotate_C_np, _rotate_cte_np, rotate_C_with_matrix,
                                           rotate_cte_with_matrix)
    rng = np.random.default_rng(7)
    X = rng.standard_normal((6, 6))
    C = X @ X.T + 6 * np.eye(6)
    I6 = np.eye(6)
    # ply angle: R_eps from the engine's strain rotation, column by column
    Re = np.stack([_rotate_cte_np(I6[:, k], 30.0) for k in range(6)], axis=1)
    close(Re, r_eps(30.0), rtol=1e-14)
    close(Re.T @ _rotate_C_np(C, 30.0) @ Re, C, rtol=1e-12)
    # element frame: a random proper rotation
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    Q = Q * np.sign(np.linalg.det(Q))
    Rf = np.stack([np.asarray(rotate_cte_with_matrix(I6[:, k], Q.ravel())) for k in range(6)], axis=1)
    Cf = np.asarray(rotate_C_with_matrix(C, Q.ravel()))
    close(Rf.T @ Cf @ Rf, C, rtol=1e-12)


# ---------------------------------------------------------------- 9: the other routes, gamg refused
@pytest.mark.parametrize("solver", ["cg", "amg", "stream"])
def test_routes_agree_with_direct(tmp_path, solver):
    if solver == "amg":
        pytest.importorskip("pyamg")
    n = 24
    nodes, cells, inner = grid2d(n)
    mats = {1: lam_block(angle=30.0), 2: iso_block(P2[0], P2[1], P2[2])}
    p = write_yaml(tmp_path, "route", 3, nodes, cells, [1 if x else 2 for x in inner], mats)
    rd = run(p, tmp_path)
    check_reciprocity(rd)
    rs = run(p, tmp_path, solver=solver)
    close(rs["C_eff"], rd["C_eff"], rtol=ROUTE)
    close(rs["cte_eff"], rd["cte_eff"], rtol=ROUTE)


def test_gamg_with_cte_is_refused_in_one_line(tmp_path):
    p = _two_phase(tmp_path, 2)
    with pytest.raises(ValueError) as e:
        run(p, tmp_path, solver="gamg")
    assert "gamg" in str(e.value) and "\n" not in str(e.value)


# ---------------------------------------------------------------- the yaml reader
@pytest.mark.parametrize("mesh", [False, True])
@pytest.mark.parametrize("cte", [7.0e-6, [1.0e-6, 2.0e-6, 3.0e-6],
                                 [1.0e-6, 2.0e-6, 3.0e-6, 0.4e-6, -0.5e-6, 0.6e-6]])
def test_reader_one_three_six_values(tmp_path, cte, mesh):
    nodes, cells, _ = grid2d(2)
    if mesh:
        mats = [{"name": "iso", "elastic": {"E": [P1[0]] * 3, "G": [P1[0] / (2 + 2 * P1[1])] * 3,
                                            "nu": [P1[1]] * 3}, "cte": cte}]
    else:
        mats = {1: iso_block(P1[0], P1[1], cte)}
    p = write_yaml(tmp_path, "reader", 3, nodes, cells, [1] * len(cells), mats, mesh=mesh)
    r = run(p, tmp_path)
    v = np.atleast_1d(np.asarray(cte, float))
    want = np.array([v[0]] * 3 + [0.0] * 3) if v.size == 1 else (col3(v) if v.size == 3 else v)
    close(r["cte_eff"], want)
    check_reciprocity(r)


@pytest.mark.parametrize("mesh", [False, True])
def test_reader_refuses_a_wrong_count(tmp_path, mesh):
    nodes, cells, _ = grid2d(2)
    if mesh:
        mats = [{"name": "iso", "elastic": {"E": [P1[0]] * 3, "G": [P1[0] / (2 + 2 * P1[1])] * 3,
                                            "nu": [P1[1]] * 3}, "cte": [1.0e-6, 2.0e-6]}]
    else:
        mats = {1: iso_block(P1[0], P1[1], [1.0e-6, 2.0e-6])}
    p = write_yaml(tmp_path, "bad", 3, nodes, cells, [1] * len(cells), mats, mesh=mesh)
    with pytest.raises(ValueError, match="cte"):
        run(p, tmp_path)


# ---------------------------------------------------------------- no cte, all zeros, plate model
def _has_cte_block(out):
    with open(out) as f:
        return "Thermal Expansion" in f.read()


def test_no_cte_no_block(tmp_path):
    nodes, cells, _ = grid2d(4)
    p = write_yaml(tmp_path, "nocte", 3, nodes, cells, [1] * len(cells), {1: lam_block(cte=None)})
    r = run(p, tmp_path)
    assert "cte_eff" not in r and "beta_eff" not in r and "cte_reciprocity" not in r
    assert not _has_cte_block(out_of(p, tmp_path))


def test_all_zero_cte_prints_six_zeros(tmp_path):
    from opensg_solid.io.k_file import read_k_blocks
    nodes, cells, _ = grid2d(4)
    p0 = write_yaml(tmp_path, "nocte", 3, nodes, cells, [1] * len(cells), {1: lam_block(angle=30.0, cte=None)})
    pz = write_yaml(tmp_path, "zero", 3, nodes, cells, [1] * len(cells), {1: lam_block(angle=30.0, cte=0.0)})
    r0, rz = run(p0, tmp_path), run(pz, tmp_path)
    assert np.all(np.asarray(rz["cte_eff"]) == 0.0) and np.asarray(rz["cte_eff"]).shape == (6,)
    assert np.all(np.asarray(rz["beta_eff"]) == 0.0) and np.asarray(rz["beta_eff"]).shape == (6,)
    close(rz["C_eff"], r0["C_eff"], rtol=1e-12)
    k = read_k_blocks(out_of(pz, tmp_path))
    assert "cte" in k and np.all(k["cte"] == 0.0) and k["cte"].shape == (6,)


# ---------------------------------------------------------------- plate and beam models
def plate_thermal_clt(C_list, a_list, z_list):
    """Book (5.60) to (5.62), a laminate as a 1-D SG: per ply Q alpha_e = b_e - C_et C_tt^-1 b_t (b = C a, plane
    stress), N^T = sum Q alpha_e (z1 - z0), M^T = sum Q alpha_e (z1^2 - z0^2) / 2, y3 measured from the node origin."""
    e, t = [0, 1, 5], [2, 3, 4]
    NT, MT = np.zeros(3), np.zeros(3)
    for C, a, (z0, z1) in zip(C_list, a_list, z_list):
        b = C @ a
        qa = b[e] - C[np.ix_(e, t)] @ np.linalg.solve(C[np.ix_(t, t)], b[t])
        NT += qa * (z1 - z0)
        MT += qa * (z1 ** 2 - z0 ** 2) / 2.0
    return np.concatenate([NT, MT])


def _plate_sg(kind, tmp_path, name, block):
    if kind == "1d":
        nodes, cells = line1d([0.25, 0.25, 0.25, 0.25])
    else:                                   # 2-D plate SG: x in the plane (periodic), y through the thickness
        nodes, cells, _ = grid2d(4)
    return write_yaml(tmp_path, name, 2, nodes, cells, [1] * len(cells), {1: block})


@pytest.mark.parametrize("kind", ["1d", "2d"])
def test_plate_one_material_expands_freely(tmp_path, kind):
    E, nu, a = P1
    r = run(_plate_sg(kind, tmp_path, "plate_one_" + kind, iso_block(E, nu, a)), tmp_path, n_model=2)
    th = r["thermal"]
    assert th["model"] == "plate" and th["resultant_labels"][0] == "N11T"
    free = np.array([a, a, 0.0, 0.0, 0.0, 0.0])
    close(th["strains"], free)
    close(th["resultants"], np.asarray(r["C_eff"]) @ free)
    assert th["reciprocity"] < 1e-10, th["reciprocity"]


def test_plate_laminate_thermal_resultants_clt(tmp_path):
    angles, h = [0.0, 30.0, -30.0, 90.0], 0.25
    nodes, cells = line1d([h] * 4)
    p = write_yaml(tmp_path, "plate_lam", 2, nodes, cells, [1, 2, 3, 4],
                   {k + 1: lam_block(angle=t) for k, t in enumerate(angles)})
    r = run(p, tmp_path, n_model=2)
    C0 = c_ortho(L_ENG)
    want = plate_thermal_clt([r_sig(t) @ C0 @ r_sig(t).T for t in angles],
                             [r_eps(t) @ col3(L_CTE) for t in angles],
                             [(k * h, (k + 1) * h) for k in range(4)])
    th = r["thermal"]
    close(th["resultants"], want)
    close(th["strains"], np.linalg.solve(np.asarray(r["C_eff"]), want))
    assert th["reciprocity"] < 1e-10, th["reciprocity"]


def test_plate_reissner_mindlin_adds_zero_shear_entries(tmp_path):
    angles, h = [0.0, 30.0, -30.0, 90.0], 0.25
    nodes, cells = line1d([h] * 4)
    p = write_yaml(tmp_path, "plate_rm", 2, nodes, cells, [1, 2, 3, 4],
                   {k + 1: lam_block(angle=t) for k, t in enumerate(angles)})
    r = run(p, tmp_path, n_model=2, refined=1)
    th, tc = r["thermal"], r["thermal_classical"]
    assert th["model"] == "plate_rm" and len(th["resultants"]) == 8
    assert np.all(th["resultants"][6:] == 0.0)
    assert np.array_equal(th["resultants"][:6], tc["resultants"])
    close(th["strains"], np.linalg.solve(np.asarray(r["ABDG"]), th["resultants"]))


@pytest.mark.parametrize("refined", [0, 1])
def test_beam_one_material_expands_freely(tmp_path, refined):
    E, nu, a = P1
    nodes, cells, _ = grid2d(4)
    p = write_yaml(tmp_path, "beam_one", 1, nodes, cells, [1] * len(cells), {1: iso_block(E, nu, a)})
    r = run(p, tmp_path, n_model=1, refined=refined)
    tc, th = r["thermal_classical"], r["thermal"]
    close(tc["strains"], [a, 0.0, 0.0, 0.0])
    close(tc["resultants"], np.asarray(r["C_eff_EB"]) @ np.array([a, 0.0, 0.0, 0.0]))
    assert tc["reciprocity"] < 1e-10, tc["reciprocity"]
    if refined:
        assert th["model"] == "beam_timo" and th["resultant_labels"] == ("F1T", "F2T", "F3T", "M1T", "M2T", "M3T")
        close(th["strains"], [a, 0.0, 0.0, 0.0, 0.0, 0.0])
    else:
        assert th is tc


def _beam_two_materials(tmp_path, name):
    """A unit square section, material 1 on the left half (y2 < 0.5), zero Poisson ratios."""
    nodes, cells, _ = grid2d(4)
    xy = np.asarray(nodes)[:, :2]
    cen = np.array([xy[c].mean(0) for c in cells])
    mat = [1 if y2 < 0.5 else 2 for y2 in cen[:, 0]]
    mats = {1: iso_block(P1[0], 0.0, P1[2]), 2: iso_block(P2[0], 0.0, P2[2])}
    return write_yaml(tmp_path, name, 1, nodes, cells, mat, mats), cen, np.asarray(mat)


@pytest.mark.parametrize("solver", ["direct", "cg"])
def test_beam_two_materials_zero_poisson_closed_form(tmp_path, solver):
    p, cen, mat = _beam_two_materials(tmp_path, "beam_two_" + solver)
    r = run(p, tmp_path, n_model=1, solver=solver)
    Ea = np.where(mat == 1, P1[0] * P1[2], P2[0] * P2[2]) / 16.0      # E alpha dA of each element
    want = np.array([Ea.sum(), 0.0, (Ea * cen[:, 1]).sum(), -(Ea * cen[:, 0]).sum()])
    close(r["thermal"]["resultants"], want, rtol=EXACT if solver == "direct" else ROUTE)


@pytest.mark.parametrize("n_model", [1, 2])
def test_plate_and_beam_all_zero_cte(tmp_path, n_model):
    nodes, cells, _ = grid2d(4)
    p = write_yaml(tmp_path, "zero_%d" % n_model, n_model, nodes, cells, [1] * len(cells),
                   {1: iso_block(P1[0], P1[1], 0.0)})
    r = run(p, tmp_path, n_model=n_model)
    assert np.all(r["thermal"]["resultants"] == 0.0) and np.all(r["thermal"]["strains"] == 0.0)


@pytest.mark.parametrize("n_model", [1, 2])
def test_plate_and_beam_blocks_read_back(tmp_path, n_model):
    from opensg_solid.io.k_file import read_k_blocks
    E, nu, a = P1
    nodes, cells, _ = grid2d(4)
    mat = [1 if k % 3 else 2 for k in range(len(cells))]
    p = write_yaml(tmp_path, "rb_%d" % n_model, n_model, nodes, cells, mat,
                   {1: iso_block(E, nu, a), 2: iso_block(P2[0], P2[1], P2[2])})
    r = run(p, tmp_path, n_model=n_model)
    k = read_k_blocks(out_of(p, tmp_path))
    th = r["thermal"]
    assert list(k["thermal_resultants"]) == list(th["resultant_labels"])
    assert list(k["thermal_strains"]) == list(th["strain_labels"])
    assert np.array_equal(list(k["thermal_resultants"].values()), [_knum_value(v) for v in th["resultants"]])
    assert np.array_equal(list(k["thermal_strains"].values()), [_knum_value(v) for v in th["strains"]])


@pytest.mark.parametrize("n_model", [1, 2])
def test_plate_and_beam_without_cte_have_no_thermal_block(tmp_path, n_model):
    nodes, cells, _ = grid2d(4)
    p = write_yaml(tmp_path, "none_%d" % n_model, n_model, nodes, cells, [1] * len(cells),
                   {1: iso_block(P1[0], P1[1], None)})
    r = run(p, tmp_path, n_model=n_model)
    assert "thermal" not in r
    with open(out_of(p, tmp_path)) as f:
        assert "Thermal" not in f.read()


@pytest.mark.parametrize("solver", ["cg", "stream"])
def test_plate_routes_agree_with_direct(tmp_path, solver):
    nodes, cells, inner = grid2d(8)
    mat = [1 if x else 2 for x in inner]
    mats = {1: lam_block(angle=30.0), 2: iso_block(P2[0], P2[1], P2[2])}
    p = write_yaml(tmp_path, "proute", 2, nodes, cells, mat, mats)
    rd = run(p, tmp_path, n_model=2)
    rs = run(p, tmp_path, n_model=2, solver=solver)
    close(rs["thermal"]["resultants"], rd["thermal"]["resultants"], rtol=ROUTE)


# ---------------------------------------------------------------- the .out block, the API and the command
def _knum_value(v):
    return float("%.7E" % v)


def test_out_block_reads_back(tmp_path):
    from opensg_solid.io.k_file import read_k_blocks
    p = _two_phase(tmp_path, 2)
    r = run(p, tmp_path)
    k = read_k_blocks(out_of(p, tmp_path))
    assert np.array_equal(k["cte"], np.array([_knum_value(v) for v in r["cte_eff"]]))


def test_opensg_command_writes_the_block(tmp_path):
    from opensg_solid.io.k_file import read_k_blocks
    d = tmp_path / "cli"
    d.mkdir()
    p = _two_phase(d, 2)
    exe = shutil.which("opensg")
    cmd = [exe, os.path.basename(p)] if exe else [
        sys.executable, "-c", "import sys; from opensg_solid.cli import main; main(sys.argv[1:])",
        os.path.basename(p)]
    out = subprocess.run(cmd, cwd=str(d), capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "Effective CTE" in out.stdout
    k = read_k_blocks(os.path.join(str(d), "two_2d.out"))
    C1, C2 = c_iso(P1[0], P1[1]), c_iso(P2[0], P2[1])
    b1, b2 = C1 @ (P1[2] * col3([1, 1, 1])), C2 @ (P2[2] * col3([1, 1, 1]))
    r = run(_two_phase(tmp_path, 2, name="api"), tmp_path)
    want = np.linalg.solve(np.asarray(r["C_eff"]), two_phase_beta(np.asarray(r["C_eff"]), C1, C2, b1, b2))
    close(k["cte"], want, rtol=1e-7)               # 8 printed digits
