"""sg_homo.py -- linear homogenization of one SG: its constitutive law, read from one yaml.

yaml_path:      SG input, msg: solid or msg: shell, with n_model, refined and solver (default auto) (str)
sg:             SG of sg_utilities.read_sg, layup_sgs or a boundary face of an aperiodic SG (sg_types.SG)
n_model:        macro model, 1 beam, 2 plate, 3 solid (int)
refined:        0 classical, 1 refined (Timoshenko beam, Reissner-Mindlin plate) (int)
solver:         linear solver of sg_solvers, "auto" is resolved there (str)
"""
from dataclasses import replace

import numpy as np
import scipy.sparse as sp
import jax.numpy as jnp

from opensg.sg_assembly import (conduction_system, gamma_l_columns, shell_C_ess, shell_system, shell_system_columns,
                                solid_system, thermal_columns)
from opensg.sg_constitutive import (_STRAIN_LENGTH, classical,conductivity_law, mass_law, rm_first_order_rhs, rm_H_blocks,
                                    rm_plate_law, scale_back, tapered_timoshenko, thermal_entries, timoshenko,
                                    timoshenko_from_blocks, timoshenko_rhs, unit_scale)
from opensg.sg_constraints import (boundary_values, detect_periodicity, dirichlet_lift, expand_columns, macro_axes,
                                   lagrange_parts, periodic_remap, reduced_node_map, restore_dirichlet,
                                   rigid_body_rows, rigid_link_rows, shell_constraint_rows)
from opensg.sg_errors import InputError, MeshError
from opensg.sg_mesh import (build_batches, is_line_mesh, line_junctions, line_order, line_strip, segment_axis,
                            segment_end_strips, sg_measure, shell_batches, solid_end_faces, strip_tables,
                            surface_e1, type_groups)
from opensg.sg_solvers import make_solver
from opensg.sg_solvers.direct import assemble_csr
from opensg.sg_types import SG, Result
from opensg.sg_utilities import element_sections, layup_sgs, material_arrays, periodic_beam_points, read_sg, stage

_BEAM_AXES = (2, 0, 1)          # solver (x1, x2, x3) of a 3-D beam SG = mesh (z, x, y)
_ROW_LENGTH_SHELL = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])     # w1 w2 w3 are lengths, om1 om2 om3 are not

def msg_homo(yaml_path):
    """Constitutive law of the SG of one yaml.

    Parameters
    ----------
    yaml_path : str
        SG input, msg: solid or msg: shell.

    Returns
    -------
    Result
        The result of homo_solid or homo_shell.

    Raises
    ------
    InputError
        n_model is not 1, 2 or 3, or refined is not 0 or 1.
    """
    with stage("reading and materials"):
        sg = read_sg(yaml_path)
    n_model = sg.n_model
    refined = 0 if n_model == 3 else sg.refined
    if n_model not in (1, 2, 3) or refined not in (0, 1):
        raise InputError("the SG yaml needs n_model: 1 (beam), 2 (plate) or 3 (solid), and refined: 0 or 1 with "
                         "n_model 1 and 2, it gives n_model %r, refined %r" % (n_model, sg.refined))
    homo = homo_solid if sg.msg == "solid" else homo_shell
    return homo(sg, int(n_model), int(refined), sg.solver)


# ---- msg: solid

def homo_solid(sg, n_model, refined, solver):
    """Constitutive law of a solid SG (msg: solid), periodic or with an aperiodic x1 pair.

    Parameters
    ----------
    sg : SG
        SG of read_sg, layup_sgs or a boundary face.
    n_model : int
        1 beam, 2 plate, 3 solid.
    refined : int
        0 classical, 1 refined.
    solver : str
        Linear solver of sg_solvers.

    Returns
    -------
    Result
        const_law (ndarray, (H, H)), V0 (ndarray, (n, H)), V1 (ndarray, (n, H) beam or (n, 2H) plate, or None),
        periodicity (dict, the report of detect_periodicity), mass (dict of mass_law), and when the materials ask
        beta_eff, cte_eff (ndarray, (6,)) or thermal (dict), k_eff (ndarray, (3, 3) or fewer).

    Raises
    ------
    InputError
        An aperiodic SG asks for thermal, conductivity or the refined plate law.
    MeshError
        The SG is aperiodic along another pair than x1.
    """
    n_sg = int(sg.dim)
    with stage("reading and materials"):
        C_ess, temp_ess, k_ess = material_arrays(sg, n_model)
        E = 1.0 if C_ess is None else unit_scale(jnp.max(jnp.abs(C_ess)))
        C_ess = None if C_ess is None else C_ess / E
    beam3 = n_model == 1 and n_sg == 3
    axes = macro_axes(n_model, n_sg)
    points = periodic_beam_points(sg) if beam3 else np.array(sg.nodes, float)[:, :n_sg]
    with stage("periodicity"):
        report = detect_periodicity(points, type_groups(sg.cells), axes, 3, sg.aperiodic,
                                    mesh_axes=_BEAM_AXES if beam3 else None, verbose=bool(axes))
    L = float(np.ptp(points, axis=0).max()) or 1.0
    pts_vd = points / L
    with stage("mesh tables"):
        batches = build_batches(sg.cells, pts_vd, n_sg)
    with stage("periodicity"):
        periodic_cells, dof_map, n, _, _ = periodic_remap(points, [np.asarray(b["cells"], np.int64) for b in batches],
                                                          n_model, report=report)
    with stage("assembly"):
        system = solid_system(batches, periodic_cells, n, C_ess, n_model, n_sg, n_model == 2 and refined == 1)
    omega = sg_measure(points, axes)
    if n_model == 3 and sg.omega is not None:
        omega = float(sg.omega)
    with stage("mass"):
        res = dict(periodicity=report, mass=mass_law(n_model, omega, sg, points, sg.cells))
    omega = omega / L ** len(axes)
    open_pairs = [a for a, rep in report.items() if rep["decision"] == "aperiodic"]
    if open_pairs and (temp_ess is not None or k_ess is not None):
        raise InputError("an SG with an aperiodic direction pair gives the elastic law only: remove cte and "
                         "conductivity from the materials of this SG")
    if open_pairs not in ([], [0]):
        raise MeshError("the SG is aperiodic along %s: the boundary faces are solved for the x1 pair only (mesh x, "
                        "the beam axis mesh z), make x1 the only aperiodic direction"
                        % " and ".join(report[a]["name"] for a in open_pairs))
    if open_pairs and n_model != 1 and refined:
        raise InputError("an aperiodic plate SG runs the classical model (refined 0)")
    Psi_ur = C_ur = dep_u = None
    if not open_pairs:              # Lagrange rows: beam <w1> <w2> <w3> and twist, plate and solid <w1> <w2> <w3>
        with stage("constraint rows"):
            rows_b = [rigid_body_rows(pts_vd, dof_map, b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"],
                                      b["periodic_cells"]) for b in batches]
            Psi_ur, C_ur = rows_b[-1][0], sum(rows[1] for rows in rows_b)
            if n_model != 1:
                C_ur = C_ur[:, :3]
    if C_ess is not None:
        with stage("periodicity"):
            faces = [face for a in open_pairs for face in solid_end_faces(points, sg.cells, a, report[a]["lo"],
                                                                           report[a]["hi"])]
        end_results = [homo_solid(SG(dim=2, nodes=face["points"] / L, cells=face["cells"], materials=sg.materials,
                                     mat_id=np.asarray(sg.mat_id)[face["parent"]],
                                     orientation=None if sg.orientation is None else
                                     np.asarray(sg.orientation)[face["parent"]]), n_model, refined, solver)
                       for face in faces]
        if faces:
            with stage("constraint rows"):
                dep_u, v0_uh = boundary_values([expand_columns(end["V0"], len(face["nodes"]), end["periodicity"])
                                                for end, face in zip(end_results, faces)],
                                               [face["nodes"] for face in faces], 3, reduced_node_map(dof_map))
        with stage("thermal"):
            thermal = None if temp_ess is None else thermal_columns(system, n_model, temp_ess)
        with stage("solve"):
            solve = make_solver(solver, J_euu=system["J"], n_unique=n, C=C_ur, pin_dofs=dep_u,
                                modes=None if Psi_ur is None else Psi_ur[:, :C_ur.shape[1]])
            B_uh = -system["Dhe"] if thermal is None or thermal["Dha"] is None else \
                np.hstack([-system["Dhe"], -thermal["Dha"]])
            if faces:
                K_csr = assemble_csr(system["J"], n)
                X_uh = restore_dirichlet(solve(dirichlet_lift(K_csr, B_uh, dep_u, v0_uh)), dep_u, v0_uh)
            else:
                X_uh = solve(B_uh)
        V0_uh = X_uh[:, :system["Dhe"].shape[1]]
        with stage("law"):
            law_hh = np.asarray(classical(system["D_bar"], system["Dhe"], V0_uh, omega))
            if faces:                   # K V0 = -Dhe holds on the free rows only
                law_hh = 0.5 * (law_hh + law_hh.T)
        res.update(const_law=law_hh, V0=V0_uh, V1=None)
        if refined and n_model == 1 and faces:
            with stage("assembly"):
                gamma_cols = gamma_l_columns(system, 1, V0_uh)
            with stage("constraint rows"):
                v1_uh = boundary_values([expand_columns(end["V1"], len(face["nodes"]), end["periodicity"])
                                         for end, face in zip(end_results, faces)], [face["nodes"] for face in faces],
                                        3, reduced_node_map(dof_map))[1]
            with stage("solve"):
                V1_uh = restore_dirichlet(solve(dirichlet_lift(K_csr, gamma_cols["Dhl1TV0"] + gamma_cols["Dl1e"]
                                                               - gamma_cols["Dhl1V0"], dep_u, v1_uh)), dep_u, v1_uh)
            with stage("law"):
                res.update(const_law=np.asarray(tapered_timoshenko(
                    law_hh, V0_uh, V1_uh, gamma_cols["Dhl1V0"], gamma_cols["Dhl1TV0"] + gamma_cols["Dl1e"],
                    V0_uh.T @ gamma_cols["Dl11V0"], omega)), V1=V1_uh)
        elif refined and n_model == 1:
            with stage("assembly"):
                gamma_cols = gamma_l_columns(system, 1, V0_uh)
            with stage("law"):
                rhs_uh, DhlTV0Dle_uh = timoshenko_rhs(gamma_cols["Dhl1V0"], gamma_cols["Dhl1TV0"], gamma_cols["Dl1e"],
                                                      jnp.asarray(Psi_ur), jnp.asarray(C_ur))
            with stage("solve"):
                V1s_uh = jnp.asarray(solve(np.asarray(rhs_uh)))
            with stage("law"):
                Lb = omega if n_sg == 3 else 1.0
                D6_hh, _, _, V1_uh = timoshenko(V1s_uh, jnp.asarray(V0_uh), jnp.asarray(law_hh),
                                                V0_uh.T @ gamma_cols["Dl11V0"] / Lb, gamma_cols["Dhl1V0"] / Lb,
                                                DhlTV0Dle_uh / Lb, jnp.asarray(Psi_ur), jnp.asarray(C_ur))
                res.update(const_law=np.asarray(D6_hh), V1=np.asarray(V1_uh))
        elif refined:
            with stage("assembly"):
                gamma_cols = gamma_l_columns(system, 2, V0_uh)
            with stage("law"):
                D1bar_uh, D2bar_uh = rm_first_order_rhs(gamma_cols["Dhl1V0"], gamma_cols["Dhl1TV0"],
                                                        gamma_cols["Dl1e"], gamma_cols["Dhl2V0"],
                                                        gamma_cols["Dhl2TV0"], gamma_cols["Dl2e"])
            with stage("solve"):
                V1_uh = solve(-np.hstack([D1bar_uh, D2bar_uh]))
            with stage("law"):
                blocks = rm_H_blocks(V0_uh, gamma_cols["Dl11V0"] / omega, gamma_cols["Dl12V0"] / omega,
                                     gamma_cols["Dl22V0"] / omega, D1bar_uh / omega, D2bar_uh / omega,
                                     V1_uh[:, :6], V1_uh[:, 6:])
                ABDG_hh, V1_uh = rm_plate_law(law_hh, *blocks, V1_uh[:, :6], V1_uh[:, 6:])
                res.update(const_law=ABDG_hh, V1=V1_uh)
        if thermal is not None:
            with stage("thermal"):
                res.update(thermal_entries(n_model, refined, res["const_law"], system["Dhe"], X_uh, thermal, omega))
        scale_back(res, n_model, L, E)
    if k_ess is not None:           # k_eff has the units of k: lengths cancel for the solid model
        with stage("conduction"):
            J_euu, Dhg_ug, Dgg_gg = conduction_system(system, k_ess)
            solve_t = make_solver("direct", J_euu=J_euu, n_unique=n // 3, ndof=1, C=C_ur[0::3, :1])   # <theta> = 0
            res["k_eff"] = conductivity_law(Dgg_gg, Dhg_ug, solve_t(-Dhg_ug), omega)
    return Result(res)


# ---- msg: shell

def homo_shell(sg, n_model, refined, solver):
    """Constitutive law of a Reissner-Mindlin shell SG (msg: shell) of line or surface elements.

    Parameters
    ----------
    sg : SG
        SG of read_sg.
    n_model : int
        1 beam, 3 solid (line elements), 1 beam (surface segment) or 3 solid (surface elements).
    refined : int
        0 classical, 1 refined (Timoshenko beam).
    solver : str
        Linear solver of sg_solvers.

    Returns
    -------
    Result
        const_law (ndarray, (H, H)), V0 (ndarray, (n, H)), V1 (ndarray, (n, H) or None), periodicity (dict, the
        report of detect_periodicity), mass (dict of mass_law).

    Raises
    ------
    InputError
        reference outside 0 to 1, or an n_model the shell route does not take.
    MeshError
        An element type the shell route does not take, or an SG of the solid model that is not periodic.
    """
    ref = sg.reference
    if not 0.0 <= ref <= 1.0:
        raise InputError("reference is a number from 0 (OML) to 1 (IML), the yaml gives %r" % ref)
    with stage("reading and materials"):
        layups = layup_sgs(sg, ref)
    wall_laws = [homo_solid(layup, 2, 1, "direct")["const_law"] for layup in layups]
    with stage("reading and materials"):
        D_by, G_by = np.array([w[:6, :6] for w in wall_laws]), np.array([w[6:, 6:] for w in wall_laws])
        sec = element_sections(sg)
        e3 = np.asarray(sg.orientation, float).reshape(-1, 9)[:, 6:9]
        thick_s = np.array([sum(float(ply[1]) for ply in s["layup"]) for s in sg.sections])
        E = unit_scale(max(np.abs(D_by[k, :3, :3]).max() / thick_s[k] for k in range(len(thick_s))))
    points = np.array(sg.nodes, float)[:, :3]
    L = float(np.ptp(points, axis=0).max()) or 1.0
    len_pow_6 = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    D_by = D_by / (E * L ** (1.0 + len_pow_6[:, None] + len_pow_6[None, :]))    # wall law in the units of the solve
    G_by = G_by / (E * L)
    node_counts = {len(c) for c in sg.cells}
    line = is_line_mesh(points, sg.cells)
    C_link = None
    faces = []                      # end cross-sections of an aperiodic surface segment
    red_points_vd = None            # surface beam segment: one point of each reduced node (the rigid twist mode)
    if line:
        with stage("mesh tables"):
            cells = line_order(sg.cells)                    # refuses 2-node line elements
            nl = cells.shape[1]
            ax = int(np.argmin(np.ptp(points, axis=0)))
            cross = [k for k in range(3) if k != ax]
            omega = 1.0 if n_model == 1 else float(sg.omega) if sg.omega is not None \
                else sg_measure(points[:, cross], (0, 1))        # the input nodes, before the wall ends slide
            points, cells, ends_j2, r_jd, _ = line_junctions(points, cells, e3, (0.5 - ref) * thick_s[sec], sec)
            x_end, quad_nodes, h = line_strip(points / L, cells, ax)
        if n_model == 3:
            with stage("periodicity"):
                seg_e2 = np.concatenate([cells[:, k:k + 2] for k in range(nl - 1)])   # 2-node pieces for the face check
                report = detect_periodicity(points[:, cross], [seg_e2], (0, 1), 6, 0, cross)
                if any(rep["decision"] == "aperiodic" for rep in report.values()):
                    raise MeshError("a line-element SG of the solid model must be periodic in its plane")
                red_cells, dof_map, n, _, _ = periodic_remap(points[:, cross], [cells], 3, report=report, ndof=6)
                periodic_cells = np.concatenate([red_cells[0], red_cells[0][:, ::-1]], axis=1)
                ends_j2 = reduced_node_map(dof_map, 6)[ends_j2]
        elif n_model == 1:
            report, n, periodic_cells = {}, 6 * len(points), quad_nodes
        else:
            raise InputError("a line-element SG homogenizes to a beam (n_model 1) or a solid (n_model 3)")
        with stage("mesh tables"):
            batches = [dict(nn=2 * nl, idx=np.arange(len(cells)), x_end=x_end,
                            periodic_cells=jnp.asarray(periodic_cells), e3=jnp.asarray(e3),
                            C=shell_C_ess(D_by, G_by, sec, len(cells), h), shear="mitc_line", **strip_tables(nl))]
        perm = (ax, cross[0], cross[1])
        with stage("constraint rows"):
            C_link = rigid_link_rows(ends_j2, r_jd / L, n, perm) if len(ends_j2) else None
        omega_s = omega / L ** (0 if n_model == 1 else 2)
    elif node_counts <= {3, 4, 6, 8, 9}:
        if n_model == 2:
            raise InputError("a surface-element SG homogenizes to a beam (n_model 1, a 3-D segment periodic along "
                             "its axis) or a solid (n_model 3)")
        h, perm, cells = 1.0, (0, 1, 2), sg.cells
        if n_model == 1:            # beam: x1 along the segment axis, its two end cross-sections tied
            ax = segment_axis(points, cells)
            perm = (ax,) + tuple(k for k in range(3) if k != ax)
        with stage("periodicity"):
            report = detect_periodicity(points, type_groups(cells), perm[:1] if n_model == 1 else (0, 1, 2), 6,
                                        sg.aperiodic)
            if n_model == 3 and any(rep["decision"] == "aperiodic" for rep in report.values()):
                raise MeshError("a surface-element SG of the solid model must be periodic along x1, x2 and x3")
        with stage("mesh tables"):
            batches = shell_batches(cells, points / L)
            e1_ed = surface_e1(points, cells, sg.orientation)  # material frame: e1 on the tangent plane, e2 = n x e1
        with stage("periodicity"):
            red_cells, dof_map, n, _, _ = periodic_remap(points, [b["cells"] for b in batches], 3, report=report,
                                                         ndof=6)
        with stage("mesh tables"):
            for b, red_en in zip(batches, red_cells):
                b.update(periodic_cells=jnp.asarray(red_en), e1=jnp.asarray(e1_ed[b["idx"]]),
                         e3=jnp.asarray(e3[b["idx"]]), C=shell_C_ess(D_by, G_by, sec[b["idx"]], len(b["idx"])),
                         shear={9: "mitc9", 8: "mitc9", 6: "none", 4: "mitc4p", 3: "mitc3p"}[b["nn"]])
        if n_model == 1:            # law per unit length: the integrals over the segment over its period
            omega = float(report[ax]["extent"])
            omega_s = omega / L
            red_points_vd = np.zeros((n // 6, 3))
            red_points_vd[reduced_node_map(dof_map, 6)] = points
            if report[ax]["decision"] == "aperiodic":
                with stage("periodicity"):
                    faces = segment_end_strips(points, cells, ax)
                frames_e9 = np.asarray(sg.orientation, float).reshape(-1, 9)
                end_results = [homo_shell(replace(sg, header=dict(sg.header, aperiodic=0), nodes=face["points"],
                                                  cells=face["cells"], orientation=frames_e9[face["parent"]],
                                                  sets={"element": [dict(name=s.get("elementSet"), labels=(
                                                      np.flatnonzero(sec[face["parent"]] == k) + 1).tolist())
                                                      for k, s in enumerate(sg.sections)]}), 1, refined, solver)
                               for face in faces]
                for end in end_results:     # V0, V1 of the end strips in the units of the solve
                    scale_back(end, 1, 1.0 / L, 1.0, np.tile(_ROW_LENGTH_SHELL, len(end["V0"]) // 6))

                def end_field(key):
                    """Dirichlet dofs and values of one field of the end strips on the segment end nodes.

                    Parameters
                    ----------
                    key : str
                        V0 or V1.

                    Returns
                    -------
                    dep_u : ndarray of int64, shape (n_dep,)
                        End dofs of the segment.
                    v_uh : ndarray, shape (n_dep, H)
                        Their values.
                    """
                    return boundary_values([expand_columns(end[key], len(face["points"]), end["periodicity"],
                                                           6)[:6 * len(face["nodes"])]
                                            for end, face in zip(end_results, faces)],
                                           [face["nodes"] for face in faces], 6, reduced_node_map(dof_map, 6))
                with stage("constraint rows"):
                    dep_u, v0_uh = end_field("V0")
                    v1_uh = end_field("V1")[1] if refined else None
                    # drilling multipliers of the end nodes from the strips: mu = mu_phys / (E L^(1 + p_h)) for V0,
                    # L^(2 + p_h) for V1, so each strip value goes over with (E_s / E) (L_s / L)^(1 + p_h (+ 1))
                    p_h = np.array(_STRAIN_LENGTH[(1, 4)], float)
                    mu_end = {k: np.zeros((n // 6, 4)) for k in ("mu0", "mu1")}
                    for end, face in zip(end_results, faces):
                        if end.get("drill") is None:
                            continue
                        d, red_m = end["drill"], reduced_node_map(dof_map, 6)[face["nodes"]]
                        for k, extra in (("mu0", 1.0), ("mu1", 2.0)):
                            mu_end[k][red_m] = d[k][:len(face["nodes"])] * (d["E"] / E) * (d["L"] / L) ** (
                                extra + p_h)
        else:
            omega = float(sg.omega) if sg.omega is not None else \
                sg_measure(points, (0, 1, 2))
            omega_s = omega / L ** 3
    else:
        raise MeshError("msg: shell elements have 3 to 5 (line) or 3, 4, 6 and 8 (surface: 3, 4, 6, 8 or 9) nodes, "
                        "got %s" % sorted(node_counts))
    with stage("assembly"):
        J_euu, Dhe_uh, D_bar_hh = shell_system(batches, n, n_model, perm)
    with stage("constraint rows"):
        rows = shell_constraint_rows(*[[b[k] for b in batches] for k in ("x_end", "dphi_dxi_qnp", "phi_qn", "W_q",
                                                                          "e3", "periodic_cells")],
                                     n, n_model, perm, h,
                                     points=(points if red_points_vd is None else red_points_vd) / L, line=line,
                                     links=C_link)
        C_uk, n_drill = rows["C"], rows["n_drill"]
        g_kh = None if n_model == 3 else np.vstack([-rows["Ce"], np.zeros((C_uk.shape[1] - n_drill, 4))])
        if faces:                   # Dirichlet ends: drilling rows of the free nodes, then a unit row per end dof
            free_v = np.setdiff1d(np.arange(n // 6), dep_u // 6)
            if not len(free_v):
                raise MeshError("every node of the segment lies on an end cross-section: mesh the segment with at "
                                "least two elements along its axis")
            Cl_uk, Ce_kh = rows["Cl"][:, free_v], rows["Ce"][free_v]
            Cd_all_uk, Cl_all_uk = C_uk[:, :n // 6], rows["Cl"]    # drilling columns of every node, the ends one-sided
            C_uk = sp.hstack([C_uk[:, free_v], sp.csc_matrix((np.ones(len(dep_u)), (dep_u, np.arange(len(dep_u)))),
                                                             shape=(n, len(dep_u)))], format="csc")
            n_drill = len(free_v)
    with stage("solve"):
        if faces:
            solve = make_solver(solver, J_euu=J_euu, n_unique=n, ndof=6, C=C_uk)
            K_csr = assemble_csr(J_euu, n, (), 6)
            mult, lift = lagrange_parts(C_uk)

            def solve_ends(B_uh, t_kh, v_uh):
                """Solve K X + C lam = B with the drilling rows C_d^T X = t and X = v on the end dofs.

                Parameters
                ----------
                B_uh : ndarray, shape (n, H)
                    Right-hand side columns.
                t_kh : ndarray, shape (k, H)
                    Values of the drilling rows.
                v_uh : ndarray, shape (n_dep, H)
                    Values on the end dofs.

                Returns
                -------
                X_uh : ndarray, shape (n, H)
                    Solution columns.
                """
                Xg_uh = lift(np.vstack([t_kh - C_uk[:, :n_drill].T @ restore_dirichlet(np.zeros_like(B_uh), dep_u,
                                                                                         v_uh),
                                        np.zeros((len(dep_u), B_uh.shape[1]))]))
                return restore_dirichlet(solve(dirichlet_lift(K_csr, B_uh, dep_u, v_uh) - K_csr @ Xg_uh) + Xg_uh,
                                         dep_u, v_uh)
            # the end-node drilling rows stay out, their handed-over multipliers load the inside nodes
            B0_uh = -Dhe_uh - Cd_all_uk @ mu_end["mu0"]
            V0_uh = solve_ends(B0_uh, -Ce_kh, v0_uh)
            mu0_vh = mu_end["mu0"].copy()
            mu0_vh[free_v] = mult(B0_uh - K_csr @ V0_uh)[:n_drill]
        else:
            solve = make_solver(solver, J_euu=J_euu, n_unique=n, ndof=6, C=C_uk, g=g_kh, modes=rows.get("Psi"))
            V0_uh = solve(-Dhe_uh)
    with stage("law"):
        if n_model == 3:
            law_hh = np.asarray(classical(D_bar_hh, Dhe_uh, V0_uh, omega_s))
        else:                       # the energy of V0 itself (Dirichlet ends: K V0 = -Dhe on the free rows only)
            KV0_uh = shell_system_columns(batches, n, n_model, perm, V0_uh)
            law_hh = (D_bar_hh + V0_uh.T @ Dhe_uh + Dhe_uh.T @ V0_uh + V0_uh.T @ KV0_uh) / omega_s
    res = dict(const_law=0.5 * (law_hh + law_hh.T), V0=V0_uh, V1=None, periodicity=report)
    if n_model == 1 and refined and faces:
        # Timoshenko with Dirichlet ends: V1 solved with the end V1 values and the drilling rows C_d^T V1 = -Cl^T V0
        with stage("assembly"):
            gamma_cols = gamma_l_columns(dict(batches=batches, n=n, perm=perm), 1, V0_uh)
        with stage("solve"):
            top_uh = gamma_cols["Dhl1TV0"] + Cl_all_uk @ mu0_vh + gamma_cols["Dl1e"]
            B1_uh = top_uh - gamma_cols["Dhl1V0"] - Cd_all_uk @ mu_end["mu1"]
            V1_uh = solve_ends(B1_uh, -(Cl_uk.T @ V0_uh), v1_uh)
            mu1_vh = mu_end["mu1"].copy()
            mu1_vh[free_v] = mult(B1_uh - K_csr @ V1_uh)[:n_drill]
        with stage("law"):
            # the energy blocks of the periodic route with the multipliers of every node (inside and handed over)
            V0m_uh, V1m_uh = np.vstack([V0_uh, mu0_vh]), np.vstack([V1_uh, mu1_vh])
            top_m_uh = np.vstack([top_uh, np.zeros((n // 6, 4))])
            C_tim_hh = V0_uh.T @ gamma_cols["Dl11V0"] + V1m_uh.T @ (
                np.vstack([gamma_cols["Dhl1V0"], Cl_all_uk.T @ V0_uh]) + top_m_uh)
            B_tim_hh = top_m_uh.T @ V0m_uh / omega_s
            D6_hh = np.asarray(timoshenko_from_blocks(res["const_law"], B_tim_hh,
                                                      0.5 * (C_tim_hh + C_tim_hh.T) / omega_s))
            res.update(const_law=0.5 * (D6_hh + D6_hh.T), V1=V1_uh)
    elif n_model == 1 and refined:
        # Timoshenko: the fluctuations carry the drilling multipliers mu, V1 solved with the same rows
        with stage("solve"):
            mult, lift = lagrange_parts(C_uk)
            mu0_kh = mult(-Dhe_uh - KV0_uh)[:n_drill]
        with stage("assembly"):
            gamma_cols = gamma_l_columns(dict(batches=batches, n=n, perm=perm), 1, V0_uh)
        with stage("law"):
            z_kh = np.zeros((n_drill, 4))
            Psi_ur, Dc_ur = (jnp.asarray(np.vstack([a, z_kh])) for a in (rows["Psi"], C_uk[:, n_drill:].toarray()))
            DhlV0_uh = jnp.asarray(np.vstack([gamma_cols["Dhl1V0"], rows["Cl"].T @ V0_uh]))
            bb_uh, DhlTV0Dle_uh = timoshenko_rhs(DhlV0_uh,
                                                 jnp.asarray(np.vstack([gamma_cols["Dhl1TV0"] + rows["Cl"] @ mu0_kh,
                                                                        z_kh])),
                                                 jnp.asarray(np.vstack([gamma_cols["Dl1e"], z_kh])), Psi_ur, Dc_ur)
            bb_uh = np.asarray(bb_uh)
        with stage("solve"):
            Xg_uh = lift(np.vstack([bb_uh[n:], np.zeros((C_uk.shape[1] - n_drill, 4))]) - g_kh)   # C^T X = V1 rows
            V1_uh = solve(bb_uh[:n] - shell_system_columns(batches, n, 1, perm, Xg_uh)) + Xg_uh
            mu1_kh = mult(bb_uh[:n] - shell_system_columns(batches, n, 1, perm, V1_uh))[:n_drill]
        with stage("law"):
            D6_hh, _, _, V1_uh = timoshenko(jnp.asarray(np.vstack([V1_uh, mu1_kh])),
                                            jnp.asarray(np.vstack([V0_uh, mu0_kh])), jnp.asarray(res["const_law"]),
                                            V0_uh.T @ gamma_cols["Dl11V0"] / omega_s, DhlV0_uh / omega_s,
                                            DhlTV0Dle_uh / omega_s, Psi_ur, Dc_ur)
            D6_hh = np.asarray(D6_hh)
            res.update(const_law=0.5 * (D6_hh + D6_hh.T), V1=np.asarray(V1_uh)[:n])
    if n_model == 1 and not line and not faces:     # drilling multipliers of each input node, units L and E
        if not refined:
            mu0_kh = lagrange_parts(C_uk)[0](-Dhe_uh - KV0_uh)[:n_drill]
            mu1_kh = np.zeros_like(mu0_kh)
        red_v = reduced_node_map(dof_map, 6)
        res["drill"] = dict(mu0=mu0_kh[red_v], mu1=mu1_kh[red_v], L=L, E=E)
    scale_back(res, n_model, L, E, np.tile(_ROW_LENGTH_SHELL, n // 6))
    cols_3 = list(perm[1:]) if line else list(perm)        # beam model: the cross-section axes last
    points_in_vd = np.asarray(sg.nodes, float)[:, :3]   # the input mesh
    with stage("mass"):
        res["mass"] = mass_law(n_model, omega, sg, points_in_vd[:, cols_3], sg.cells, e3[:, cols_3], sec, ref)
    return Result(res)
