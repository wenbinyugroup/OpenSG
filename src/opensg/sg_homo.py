"""sg_homo.py -- linear homogenization of one SG: its constitutive law, read from one yaml.

yaml_path:      SG input, msg: solid or msg: shell, with n_model, refined and solver (default auto) (str)
sg:             SG dict of sg_utilities.read_sg, layup_sgs or a boundary face of an aperiodic SG (dict)
n_model:        macro model, 1 beam, 2 plate, 3 solid (int)
refined:        0 classical, 1 refined (Timoshenko beam, Reissner-Mindlin plate) (int)
solver:         linear solver of sg_solvers, "auto" is resolved there (str)
"""
import numpy as np
import scipy.sparse as sp
import jax.numpy as jnp

from opensg.sg_assembly import (conduction_system, gamma_l_columns, shell_C_ess, shell_system, shell_system_columns,
                                solid_system, thermal_columns)
from opensg.sg_constitutive import (classical, conductivity_law, mass_law, rm_first_order_rhs, rm_H_blocks, rm_plate_law,
                                    scale_back, tapered_timoshenko, thermal_entries, timoshenko, timoshenko_rhs,
                                    unit_scale)
from opensg.sg_constraints import (boundary_values, detect_periodicity, dirichlet_lift, expand_columns, macro_axes,
                                   lagrange_parts, periodic_remap, reduced_node_map, restore_dirichlet,
                                   rigid_body_rows, rigid_link_rows, shell_constraint_rows)
from opensg.sg_mesh import (build_batches, is_line_mesh, line_junctions, line_order, line_strip, segment_axis,
                            segment_end_sections, sg_measure, shell_batches, solid_end_faces, strip_tables, surface_e1, type_groups)
from opensg.sg_solvers import make_solver
from opensg.sg_solvers.direct import assemble_csr
from opensg.sg_utilities import element_sections, layup_sgs, material_arrays, periodic_beam_points, read_sg, stage

_BEAM_AXES = (2, 0, 1)          # solver (x1, x2, x3) of a 3-D beam SG = mesh (z, x, y)
REFERENCE_DEFAULT = 0.0     # wall reference plane: 0 OML (default), 0.5 mid-surface, 1 IML, any value in between
_ROW_LENGTH_SHELL = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])     # w1 w2 w3 are lengths, om1 om2 om3 are not


def msg_homo(yaml_path):
    """In:  yaml_path
    Out: {const_law, V0, V1, periodicity, and cte_eff, beta_eff, thermal, k_eff when the yaml asks}"""
    with stage("reading and materials"):
        sg = read_sg(yaml_path)
    hdr = sg["header"]
    n_model = hdr.get("n_model")
    refined = 0 if n_model == 3 else hdr.get("refined")
    if n_model not in (1, 2, 3) or refined not in (0, 1):
        raise ValueError("the SG yaml needs n_model: 1 (beam), 2 (plate) or 3 (solid), and refined: 0 or 1 with "
                         "n_model 1 and 2, it gives n_model %r, refined %r" % (n_model, hdr.get("refined")))
    homo = homo_solid if sg["msg"] == "solid" else homo_shell
    return homo(sg, int(n_model), int(refined), str(hdr.get("solver", "auto")).strip())


# ---- msg: solid

def homo_solid(sg, n_model, refined, solver):
    """In:  sg (msg: solid), n_model, refined, solver
    Out: {const_law, V0, V1, periodicity, and cte_eff, beta_eff, thermal, k_eff when the materials ask}.
    Each direction pair of the SG is periodic (master-slave renumbering) or not (its two faces solved by homo_solid
    as 2-D SGs, their fluctuations put on the face nodes as Dirichlet values). The solve runs with lengths over the
    SG size L (its largest extent, so the law does not depend on the length unit of the input) and stiffness over
    the largest modulus E (a power of 2), the results are scaled back to the input units."""
    hdr = sg.get("header", {})
    n_sg = int(sg["dim"])
    with stage("reading and materials"):
        C_ess, temp_ess, k_ess = material_arrays(sg, n_model)
        E = 1.0 if C_ess is None else unit_scale(jnp.max(jnp.abs(C_ess)))
        C_ess = None if C_ess is None else C_ess / E
    beam3 = n_model == 1 and n_sg == 3
    axes = macro_axes(n_model, n_sg)
    points = periodic_beam_points(sg) if beam3 else np.array(sg["nodes"], float)[:, :n_sg]
    with stage("periodicity"):
        report = detect_periodicity(points, type_groups(sg["cells"]), axes, 3, int(hdr.get("aperiodic", 0) or 0),
                                    mesh_axes=_BEAM_AXES if beam3 else None, verbose=bool(axes))
    L = float(np.ptp(points, axis=0).max()) or 1.0
    pts = points / L
    with stage("mesh tables"):
        batches = build_batches(sg["cells"], pts, n_sg)
    with stage("periodicity"):
        periodic_cells, dof_map, n, _, _ = periodic_remap(points, [np.asarray(b["cells"], np.int64) for b in batches],
                                                          n_model, report=report)
    with stage("assembly"):
        S = solid_system(batches, periodic_cells, n, C_ess, n_model, n_sg, n_model == 2 and refined == 1)
    omega = sg_measure(points, axes)
    if n_model == 3 and hdr.get("omega") is not None:
        omega = float(hdr["omega"])
    with stage("mass"):
        res = dict(periodicity=report, mass=mass_law(n_model, omega, sg, points, sg["cells"]))
    omega = omega / L ** len(axes)
    open_pairs = [a for a, r in report.items() if r["decision"] == "aperiodic"]
    if open_pairs and (temp_ess is not None or k_ess is not None):
        raise ValueError("an SG with an aperiodic direction pair gives the elastic law only: remove cte and "
                         "conductivity from the materials of this SG")
    if open_pairs not in ([], [0]):
        raise ValueError("the SG is aperiodic along %s: the boundary faces are solved for the x1 pair only (mesh x, "
                         "the beam axis mesh z), make x1 the only aperiodic direction"
                         % " and ".join(report[a]["name"] for a in open_pairs))
    if open_pairs and n_model != 1 and refined:
        raise ValueError("an aperiodic plate SG runs the classical model (refined 0)")
    Psi = C_rows = dep = None
    if not open_pairs:              # Lagrange rows: beam <w1> <w2> <w3> and twist, plate and solid <w1> <w2> <w3>
        with stage("constraint rows"):
            rows = [rigid_body_rows(pts, dof_map, b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"],
                                    b["periodic_cells"]) for b in batches]
            Psi, C_rows = rows[-1][0], sum(r[1] for r in rows)
            if n_model != 1:
                C_rows = C_rows[:, :3]
    if C_ess is not None:
        with stage("periodicity"):
            faces = [f for a in open_pairs for f in solid_end_faces(points, sg["cells"], a, report[a]["lo"],
                                                                     report[a]["hi"])]
        ends = [homo_solid(dict(header={}, dim=2, nodes=f["points"] / L, cells=f["cells"], materials=sg["materials"],
                                mat_id=np.asarray(sg["mat_id"])[f["parent"]],
                                orientation=None if sg.get("orientation") is None else
                                np.asarray(sg["orientation"])[f["parent"]]), n_model, refined, solver)
                for f in faces]
        if faces:
            with stage("constraint rows"):
                dep, v0 = boundary_values([expand_columns(e["V0"], len(f["nodes"]), e["periodicity"])
                                           for e, f in zip(ends, faces)], [f["nodes"] for f in faces], 3,
                                          reduced_node_map(dof_map))
        with stage("thermal"):
            th = None if temp_ess is None else thermal_columns(S, n_model, temp_ess)
        with stage("solve"):
            solve = make_solver(solver, J_euu=S["J"], n_unique=n, C=C_rows, pin_dofs=dep,
                                modes=None if Psi is None else Psi[:, :C_rows.shape[1]])
            B = -S["Dhe"] if th is None or th["Dha"] is None else np.hstack([-S["Dhe"], -th["Dha"]])
            if faces:
                K = assemble_csr(S["J"], n)
                X = restore_dirichlet(solve(dirichlet_lift(K, B, dep, v0)), dep, v0)
            else:
                X = solve(B)
        V0 = X[:, :S["Dhe"].shape[1]]
        with stage("law"):
            law = np.asarray(classical(S["D_bar"], S["Dhe"], V0, omega))
            if faces:                   # K V0 = -Dhe holds on the free rows only
                law = 0.5 * (law + law.T)
        res.update(const_law=law, V0=V0, V1=None)
        if refined and n_model == 1 and faces:
            with stage("assembly"):
                c = gamma_l_columns(S, 1, V0)
            with stage("constraint rows"):
                v1 = boundary_values([expand_columns(e["V1"], len(f["nodes"]), e["periodicity"])
                                      for e, f in zip(ends, faces)], [f["nodes"] for f in faces], 3,
                                     reduced_node_map(dof_map))[1]
            with stage("solve"):
                V1 = restore_dirichlet(solve(dirichlet_lift(K, c["Dhl1TV0"] + c["Dl1e"] - c["Dhl1V0"], dep, v1)),
                                       dep, v1)
            with stage("law"):
                res.update(const_law=np.asarray(tapered_timoshenko(law, V0, V1, c["Dhl1V0"], c["Dhl1TV0"] + c["Dl1e"],
                                                                   V0.T @ c["Dl11V0"], omega)), V1=V1)
        elif refined and n_model == 1:
            with stage("assembly"):
                c = gamma_l_columns(S, 1, V0)
            with stage("law"):
                rhs, DhlTV0Dle = timoshenko_rhs(c["Dhl1V0"], c["Dhl1TV0"], c["Dl1e"], jnp.asarray(Psi),
                                                jnp.asarray(C_rows))
            with stage("solve"):
                V1s = jnp.asarray(solve(np.asarray(rhs)))
            with stage("law"):
                Lb = omega if n_sg == 3 else 1.0
                D6, _, _, V1 = timoshenko(V1s, jnp.asarray(V0), jnp.asarray(law), V0.T @ c["Dl11V0"] / Lb,
                                          c["Dhl1V0"] / Lb, DhlTV0Dle / Lb, jnp.asarray(Psi), jnp.asarray(C_rows))
                res.update(const_law=np.asarray(D6), V1=np.asarray(V1))
        elif refined:
            with stage("assembly"):
                c = gamma_l_columns(S, 2, V0)
            with stage("law"):
                D1bar, D2bar = rm_first_order_rhs(c["Dhl1V0"], c["Dhl1TV0"], c["Dl1e"], c["Dhl2V0"], c["Dhl2TV0"],
                                                  c["Dl2e"])
            with stage("solve"):
                V1 = solve(-np.hstack([D1bar, D2bar]))
            with stage("law"):
                blocks = rm_H_blocks(V0, c["Dl11V0"] / omega, c["Dl12V0"] / omega, c["Dl22V0"] / omega,
                                     D1bar / omega, D2bar / omega, V1[:, :6], V1[:, 6:])
                ABDG, V1 = rm_plate_law(law, *blocks, V1[:, :6], V1[:, 6:])
                res.update(const_law=ABDG, V1=V1)
        if th is not None:
            with stage("thermal"):
                res.update(thermal_entries(n_model, refined, res["const_law"], S["Dhe"], X, th, omega))
        scale_back(res, n_model, L, E)
    if k_ess is not None:           # k_eff has the units of k: lengths cancel for the solid model
        with stage("conduction"):
            J, Dhg, Dgg = conduction_system(S, k_ess)
            res["k_eff"] = conductivity_law(Dgg, Dhg, make_solver("direct", J_euu=J, n_unique=n // 3, ndof=1,
                                                                  C=C_rows[0::3, :1])(-Dhg), omega)   # <theta> = 0
    return res


# ---- msg: shell

def homo_shell(sg, n_model, refined, solver):
    """In:  sg (msg: shell, Reissner-Mindlin wall with MITC), n_model, refined, solver
    Out: {const_law, V0, V1, periodicity}.
    Line elements: a beam cross-section (n_model 1) or a solid SG periodic in its plane (n_model 3). Surface
    elements: a 3-D segment periodic along its axis (n_model 1, the law per unit length) or a solid SG periodic along
    x1, x2, x3 (n_model 3). An aperiodic segment (tapered, or aperiodic: 1): its two end cross-sections are solved
    by homo_shell as line-element SGs, their V0 and V1 put on their nodes as Dirichlet values, the drilling rows
    kept on the other nodes.
    The solve runs with lengths over the SG size L (its largest extent) and stiffness over the largest wall modulus E
    (a power of 2), the results are scaled back to the input units."""
    ref = float(sg["header"].get("reference", REFERENCE_DEFAULT))
    if not 0.0 <= ref <= 1.0:
        raise ValueError("reference is a number from 0 (OML) to 1 (IML), the yaml gives %r" % ref)
    with stage("reading and materials"):
        lams = layup_sgs(sg, ref)
    walls = [homo_solid(lam, 2, 1, "direct")["const_law"] for lam in lams]
    with stage("reading and materials"):
        D_by, G_by = np.array([w[:6, :6] for w in walls]), np.array([w[6:, 6:] for w in walls])
        sec = element_sections(sg)
        e3 = np.asarray(sg["orientation"], float).reshape(-1, 9)[:, 6:9]
        thick = np.array([sum(float(ply[1]) for ply in s["layup"]) for s in sg["sections"]])
        E = unit_scale(max(np.abs(D_by[k, :3, :3]).max() / thick[k] for k in range(len(thick))))
    points = np.array(sg["nodes"], float)[:, :3]
    L = float(np.ptp(points, axis=0).max()) or 1.0
    p = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    D_by = D_by / (E * L ** (1.0 + p[:, None] + p[None, :]))    # wall law in the units of the solve
    G_by = G_by / (E * L)
    lens = {len(c) for c in sg["cells"]}
    line = is_line_mesh(points, sg["cells"])
    links = None
    faces = []                      # end cross-sections of an aperiodic surface segment
    nodes = None                    # surface beam segment: one point of each reduced node (the rigid twist mode)
    if line:
        with stage("mesh tables"):
            cells = line_order(sg["cells"])                    # refuses 2-node line elements
            nl = cells.shape[1]
            ax = int(np.argmin(np.ptp(points, axis=0)))
            cross = [k for k in range(3) if k != ax]
            omega = 1.0 if n_model == 1 else float(sg["header"]["omega"]) if sg["header"].get("omega") is not None \
                else sg_measure(points[:, cross], (0, 1))        # the input nodes, before the wall ends slide
            points, cells, ends, r, _ = line_junctions(points, cells, e3, (0.5 - ref) * thick[sec], sec)
            x_end, quad_nodes, h = line_strip(points / L, cells, ax)
        if n_model == 3:
            with stage("periodicity"):
                seg = np.concatenate([cells[:, k:k + 2] for k in range(nl - 1)])   # 2-node pieces for the face check
                report = detect_periodicity(points[:, cross], [seg], (0, 1), 6, 0, cross)
                if any(r["decision"] == "aperiodic" for r in report.values()):
                    raise ValueError("a line-element SG of the solid model must be periodic in its plane")
                red, dof_map, n, _, _ = periodic_remap(points[:, cross], [cells], 3, report=report, ndof=6)
                periodic_cells = np.concatenate([red[0], red[0][:, ::-1]], axis=1)
                ends = reduced_node_map(dof_map, 6)[ends]
        elif n_model == 1:
            report, n, periodic_cells = {}, 6 * len(points), quad_nodes
        else:
            raise ValueError("a line-element SG homogenizes to a beam (n_model 1) or a solid (n_model 3)")
        with stage("mesh tables"):
            batches = [dict(nn=2 * nl, idx=np.arange(len(cells)), x_end=x_end,
                            periodic_cells=jnp.asarray(periodic_cells), e3=jnp.asarray(e3),
                            C=shell_C_ess(D_by, G_by, sec, len(cells), h), shear="mitc_line", **strip_tables(nl))]
        perm = (ax, cross[0], cross[1])
        with stage("constraint rows"):
            links = rigid_link_rows(ends, r / L, n, perm) if len(ends) else None
        omega_s = omega / L ** (0 if n_model == 1 else 2)
    elif lens <= {3, 4, 6, 8, 9}:
        if n_model == 2:
            raise ValueError("a surface-element SG homogenizes to a beam (n_model 1, a 3-D segment periodic along "
                             "its axis) or a solid (n_model 3)")
        h, perm, cells = 1.0, (0, 1, 2), sg["cells"]
        if n_model == 1:            # beam: x1 along the segment axis, its two end cross-sections tied
            ax = segment_axis(points, cells)
            perm = (ax,) + tuple(k for k in range(3) if k != ax)
        with stage("periodicity"):
            report = detect_periodicity(points, type_groups(cells), perm[:1] if n_model == 1 else (0, 1, 2), 6,
                                        int(sg["header"].get("aperiodic", 0) or 0))
            if n_model == 3 and any(r["decision"] == "aperiodic" for r in report.values()):
                raise ValueError("a surface-element SG of the solid model must be periodic along x1, x2 and x3")
        with stage("mesh tables"):
            batches = shell_batches(cells, points / L)
            e1 = surface_e1(points, cells, sg["orientation"])  # material frame: e1 on the tangent plane, e2 = n x e1
        with stage("periodicity"):
            red, dof_map, n, _, _ = periodic_remap(points, [b["cells"] for b in batches], 3, report=report, ndof=6)
        with stage("mesh tables"):
            for b, rc in zip(batches, red):
                b.update(periodic_cells=jnp.asarray(rc), e1=jnp.asarray(e1[b["idx"]]),
                         e3=jnp.asarray(e3[b["idx"]]), C=shell_C_ess(D_by, G_by, sec[b["idx"]], len(b["idx"])),
                         shear={9: "mitc9", 8: "mitc9", 6: "none", 4: "mitc4p", 3: "mitc3p"}[b["nn"]])
        if n_model == 1:            # law per unit length: the integrals over the segment over its period
            omega = float(report[ax]["extent"])
            omega_s = omega / L
            nodes = np.zeros((n // 6, 3))
            nodes[reduced_node_map(dof_map, 6)] = points
            if report[ax]["decision"] == "aperiodic":
                with stage("periodicity"):
                    faces = segment_end_sections(points, cells, ax)
                frames = np.asarray(sg["orientation"], float).reshape(-1, 9)
                ends = [homo_shell(dict(sg, header=dict(sg["header"], aperiodic=0), nodes=f["points"],
                                        cells=f["cells"].tolist(), orientation=frames[f["parent"]],
                                        sets={"element": [dict(name=s.get("elementSet"), labels=(
                                            np.flatnonzero(sec[f["parent"]] == k) + 1).tolist())
                                            for k, s in enumerate(sg["sections"])]}), 1, refined, solver)
                        for f in faces]
                for e in ends:              # V0, V1 of the end cross-sections in the units of the solve
                    scale_back(e, 1, 1.0 / L, 1.0, np.tile(_ROW_LENGTH_SHELL, len(e["V0"]) // 6))
                with stage("constraint rows"):
                    dep, v0 = boundary_values([e["V0"][:6 * len(f["nodes"])] for e, f in zip(ends, faces)],
                                              [f["nodes"] for f in faces], 6, reduced_node_map(dof_map, 6))
                    v1 = None if not refined else boundary_values(
                        [e["V1"][:6 * len(f["nodes"])] for e, f in zip(ends, faces)], [f["nodes"] for f in faces], 6,
                        reduced_node_map(dof_map, 6))[1]
        else:
            omega = float(sg["header"]["omega"]) if sg["header"].get("omega") is not None else \
                sg_measure(points, (0, 1, 2))
            omega_s = omega / L ** 3
    else:
        raise ValueError("msg: shell elements have 3 to 5 (line) or 3, 4, 6 and 8 (surface: 3, 4, 6, 8 or 9) nodes, got %s"
                         % sorted(lens))
    with stage("assembly"):
        J, Dhe, D_bar = shell_system(batches, n, n_model, perm)
    with stage("constraint rows"):
        rows = shell_constraint_rows(*[[b[k] for b in batches] for k in ("x_end", "dphi_dxi_qnp", "phi_qn", "W_q",
                                                                          "e3", "periodic_cells")],
                                     n, n_model, perm, h, points=(points if nodes is None else nodes) / L, line=line,
                                     links=links)
        C, nd = rows["C"], rows["n_drill"]
        g = None if n_model == 3 else np.vstack([-rows["Ce"], np.zeros((C.shape[1] - nd, 4))])
        if faces:                   # Dirichlet ends: drilling rows of the free nodes, then a unit row per end dof
            free = np.setdiff1d(np.arange(n // 6), dep // 6)
            if not len(free):
                raise ValueError("every node of the segment lies on an end cross-section: mesh the segment with at "
                                 "least two elements along its axis")
            Cl, Ce = rows["Cl"][:, free], rows["Ce"][free]
            C = sp.hstack([C[:, free], sp.csc_matrix((np.ones(len(dep)), (dep, np.arange(len(dep)))),
                                                     shape=(n, len(dep)))], format="csc")
            nd = len(free)
    with stage("solve"):
        if faces:
            solve = make_solver(solver, J_euu=J, n_unique=n, ndof=6, C=C)
            K = assemble_csr(J, n, (), 6)
            mult, lift = lagrange_parts(C)

            def solve_ends(B, t, v):
                # K X + C lam = B, drilling rows C_d^T X = t, X = v on the end dofs
                Xg = lift(np.vstack([t - C[:, :nd].T @ restore_dirichlet(np.zeros_like(B), dep, v),
                                     np.zeros((len(dep), B.shape[1]))]))
                return restore_dirichlet(solve(dirichlet_lift(K, B, dep, v) - K @ Xg) + Xg, dep, v)
            V0 = solve_ends(-Dhe, -Ce, v0)
            mu0 = mult(-Dhe - K @ V0)[:nd]
        else:
            solve = make_solver(solver, J_euu=J, n_unique=n, ndof=6, C=C, g=g, modes=rows.get("Psi"))
            V0 = solve(-Dhe)
    with stage("law"):
        if n_model == 3:
            law = np.asarray(classical(D_bar, Dhe, V0, omega_s))
        elif faces:                 # K V0 = -Dhe holds on the free rows only
            law = (D_bar + V0.T @ Dhe + mu0.T @ Ce) / omega_s
        else:
            KV0 = shell_system_columns(batches, n, n_model, perm, V0)
            law = (D_bar + V0.T @ Dhe + Dhe.T @ V0 + V0.T @ KV0) / omega_s
    res = dict(const_law=0.5 * (law + law.T), V0=V0, V1=None, periodicity=report)
    if n_model == 1 and refined and faces:
        # Timoshenko with Dirichlet ends: V1 solved with the end V1 values and the drilling rows C_d^T V1 = -Cl^T V0
        with stage("assembly"):
            c = gamma_l_columns(dict(batches=batches, n=n, perm=perm), 1, V0)
        with stage("solve"):
            top = c["Dhl1TV0"] + Cl @ mu0 + c["Dl1e"]
            V1 = solve_ends(top - c["Dhl1V0"], -(Cl.T @ V0), v1)
            mu1 = mult(top - c["Dhl1V0"] - K @ V1)[:nd]
        with stage("law"):
            D6 = np.asarray(tapered_timoshenko(res["const_law"], np.vstack([V0, mu0]), np.vstack([V1, mu1]),
                                               np.vstack([c["Dhl1V0"], Cl.T @ V0]), np.vstack([top, np.zeros((nd, 4))]),
                                               V0.T @ c["Dl11V0"], omega_s))
            res.update(const_law=0.5 * (D6 + D6.T), V1=V1)
    elif n_model == 1 and refined:
        # Timoshenko: the fluctuations carry the drilling multipliers mu (rows Ch on w, Cl on w', Ce on the macro
        # strain), V1 solved with the same rows, the rigid rows as Dc (old ring_indep in block form)
        with stage("solve"):
            mult, lift = lagrange_parts(C)
            mu0 = mult(-Dhe - KV0)[:nd]
        with stage("assembly"):
            c = gamma_l_columns(dict(batches=batches, n=n, perm=perm), 1, V0)
        with stage("law"):
            z = np.zeros((nd, 4))
            Psi, Dc = (jnp.asarray(np.vstack([a, z])) for a in (rows["Psi"], C[:, nd:].toarray()))
            DhlV0 = jnp.asarray(np.vstack([c["Dhl1V0"], rows["Cl"].T @ V0]))
            bb, DhlTV0Dle = timoshenko_rhs(DhlV0, jnp.asarray(np.vstack([c["Dhl1TV0"] + rows["Cl"] @ mu0, z])),
                                           jnp.asarray(np.vstack([c["Dl1e"], z])), Psi, Dc)
            bb = np.asarray(bb)
        with stage("solve"):
            Xg = lift(np.vstack([bb[n:], np.zeros((C.shape[1] - nd, 4))]) - g)   # C^T (Xg + X) = rows of the V1 solve
            V1 = solve(bb[:n] - shell_system_columns(batches, n, 1, perm, Xg)) + Xg
            mu1 = mult(bb[:n] - shell_system_columns(batches, n, 1, perm, V1))[:nd]
        with stage("law"):
            D6, _, _, V1 = timoshenko(jnp.asarray(np.vstack([V1, mu1])), jnp.asarray(np.vstack([V0, mu0])),
                                      jnp.asarray(res["const_law"]), V0.T @ c["Dl11V0"] / omega_s, DhlV0 / omega_s,
                                      DhlTV0Dle / omega_s, Psi, Dc)
            D6 = np.asarray(D6)
            res.update(const_law=0.5 * (D6 + D6.T), V1=np.asarray(V1)[:n])
    scale_back(res, n_model, L, E, np.tile(_ROW_LENGTH_SHELL, n // 6))
    cols = list(perm[1:]) if line else list(perm)        # beam model: the cross-section axes last
    pts0 = np.asarray(sg["nodes"], float)[:, :3]               # the input mesh
    with stage("mass"):
        res["mass"] = mass_law(n_model, omega, sg, pts0[:, cols], sg["cells"], e3[:, cols], sec, ref)
    return res
