"""sg_dehom.py -- linear dehomogenization of one SG: the local strain and stress from the macro strains or forces.

yaml_path:   SG input with a dehom block, msg: solid or msg: shell (str)
homo:        msg_homo result of the same yaml, const_law, V0, V1, and for msg: shell optionally layups, one record of
             layup_records per section (dict)
lams:        1-D layup SGs of sg_utilities.layup_sgs, one per section (list)
cases:       load cases, each {case, kind "strain" | "force", values (H,), and d1, d2 (6,) for the refined plate,
             dT uniform temperature change, grad (3,) macro temperature gradient} (list)
case:        one load case (dict)
sg:          SG dict of sg_utilities.read_sg, or a 1-D layup SG of sg_utilities.layup_sg (dict)
n_model:     macro model, 1 beam, 2 plate, 3 solid (int)
refined:     0 classical, 1 refined (Timoshenko beam, Reissner-Mindlin plate) (int)
path:        load file, plain text: # comment lines, one header line "case kind v1 ... vH" (optional columns d1_1..d2_6,
             dT, g1 g2 g3), then one line per case, columns separated by blanks (str)
"""
import os

import numpy as np
import yaml

import jax
import jax.numpy as jnp
from functools import partial

from opensg.sg_assembly import (_gather, _shell_B, _shell_macro_Ge, _shell_points, conduction_system, element_tables,
                                solid_system, thermal_columns)
from opensg.sg_constitutive import unit_scale
from opensg.sg_constraints import detect_periodicity, macro_axes, periodic_remap, rigid_body_rows
from opensg.sg_homo import REFERENCE_DEFAULT, homo_solid, msg_homo
from opensg.sg_mesh import build_batches, is_line_mesh, line_order, line_strip, strip_basis, type_groups
from opensg.sg_solvers import make_solver
from opensg.sg_utilities import element_sections, layup_sgs, material_arrays, read_sg

_BEAM_CLASSICAL = np.array([0, 3, 4, 5])        # eps11 k1 k2 k3 in the Timoshenko order eps11 2g12 2g13 k1 k2 k3
KINDS = ("strain", "force")
LOAD_FILE = "_loads.txt"                         # default load file: <yaml base>_loads.txt next to the yaml
GRAD = ("g1", "g2", "g3")                        # load file columns of the macro temperature gradient


# ---- load cases: the dehom block of the yaml and the load file

def _case(case, kind, values, d1=None, d2=None, dT=None, grad=None):
    """In:  case id, kind, values, d1, d2, dT, grad (numbers or decimal strings).  Out: one load case, float64
    arrays, the keys d1, d2, dT, grad only when given."""
    kind = str(kind).strip()
    if kind not in KINDS:
        raise ValueError("load case %s: kind is strain or force, got %r" % (case, kind))
    out = dict(case=str(case).strip(), kind=kind, values=np.array([float(v) for v in values], np.float64))
    for k, v in (("d1", d1), ("d2", d2), ("grad", grad)):
        if v is not None:
            out[k] = np.array([float(x) for x in v], np.float64)
    if "grad" in out and out["grad"].shape != (3,):
        raise ValueError("load case %s: grad has 3 values (dT/dy1 dT/dy2 dT/dy3), got %d" % (case, out["grad"].size))
    if dT is not None:
        out["dT"] = float(dT)
    return out


def read_load_table(path):
    """In:  path.  Out: cases. Text after # is a comment, blank lines are skipped, the first other line is the header.
    Numbers are parsed by float(), which rounds every decimal string correctly, so a value written with 17
    significant digits reads back bit for bit. Named columns:
      d1_1..d1_6, d2_1..d2_6  x1 and x2 derivatives of the refined plate strains
      dT                      uniform temperature change from the reference temperature (thermal stress)
      g1 g2 g3                macro temperature gradient dT/dy1 dT/dy2 dT/dy3 (local gradient and heat flux)
    the other columns after kind are the values (none for an SG with the conductivity alone)."""
    with open(path) as f:
        rows = [ln.split("#")[0].split() for ln in f]
    rows = [r for r in rows if r]
    head = rows[0]
    if head[:2] != ["case", "kind"]:
        raise ValueError("%s: the header line starts with case kind, got %s" % (path, " ".join(head[:2])))
    d1 = [i for i, h in enumerate(head) if h.startswith("d1_")]
    d2 = [i for i, h in enumerate(head) if h.startswith("d2_")]
    dT = [i for i, h in enumerate(head) if h == "dT"]
    g = [head.index(h) for h in GRAD if h in head]
    if g and len(g) != 3:
        raise ValueError("%s: the macro temperature gradient needs the three columns g1 g2 g3" % path)
    vals = [i for i in range(2, len(head)) if i not in d1 + d2 + dT + g]
    cases = []
    for r in rows[1:]:
        if len(r) != len(head):
            raise ValueError("%s: load case %s has %d columns, the header %d" % (path, r[0], len(r), len(head)))
        cases.append(_case(r[0], r[1], [r[i] for i in vals], [r[i] for i in d1] or None, [r[i] for i in d2] or None,
                           r[dT[0]] if dT else None, [r[i] for i in g] or None))
    return cases


def read_dehom(yaml_path):
    """In:  yaml_path.  Out: cases of the top-level dehom block, its list `cases` first, then the rows of its load
    file: `table` (path from the yaml folder), or <yaml base>_loads.txt next to the yaml when the block names no
    table and that file exists. [] when the yaml has no dehom block."""
    lines, inside = [], False
    with open(yaml_path) as f:
        for line in f:
            if line.startswith("dehom:"):
                inside = True
            elif inside and line.strip() and line[0] not in " \t#":
                break
            if inside:
                lines.append(line)
    if not lines:
        return []
    block = yaml.safe_load("".join(lines))["dehom"] or {}
    unknown = set(block) - {"cases", "table", "vtu"}
    if unknown:
        raise ValueError("the dehom block has the keys cases, table and vtu, it gives %s" % ", ".join(sorted(unknown)))
    cases = [_case(c["case"], c["kind"], c.get("values", []), c.get("d1"), c.get("d2"), c.get("dT"), c.get("grad"))
             for c in block.get("cases") or []]
    if block.get("table"):
        cases += read_load_table(os.path.join(os.path.dirname(os.path.abspath(yaml_path)), str(block["table"])))
    elif os.path.exists(os.path.splitext(yaml_path)[0] + LOAD_FILE):
        cases += read_load_table(os.path.splitext(yaml_path)[0] + LOAD_FILE)
    return cases


def msg_dehom(yaml_path, homo=None, cases=None):
    """In:  yaml_path, homo (msg_homo result of this yaml, None reads <base>.npz and <base>_layups.npz when they match
         the yaml, else runs msg_homo), cases (None reads the dehom block)
    Out: one result per case, of dehom_solid (msg: solid) or dehom_shell (msg: shell)"""
    sg = read_sg(yaml_path)
    cases = read_dehom(yaml_path) if cases is None else cases
    if not cases:
        raise ValueError("%s has no load case: give a dehom block with cases or a load file" % yaml_path)
    if homo is None:
        from opensg.sg_main import load_homo, shell_layups
        homo = load_homo(yaml_path)
        homo = msg_homo(yaml_path) if homo is None else homo
        if sg["msg"] == "shell":
            homo = dict(homo, layups=shell_layups(yaml_path, sg))
    hdr = sg["header"]
    n_model = int(hdr["n_model"])
    refined = 0 if n_model == 3 else int(hdr["refined"])
    route = dehom_solid if sg["msg"] == "solid" else dehom_shell
    return route(sg, n_model, refined, homo, cases)


def macro_states(n_model, refined, const_law, case, beta=None):
    """In:  n_model, refined, const_law (H, H), case, beta (H,) thermal resultants per unit temperature (the law
         reads F = const_law eps - beta dT), needed when the case gives dT
    Out: eps (H0,) strain of V0 (H0 = 4 beam, 6 plate and solid), and the first-order drivers:
         beam Timoshenko eps1 (4,) = x1-derivative of eps from F' = [0 0 0 0 F3 -F2], plate d1, d2 (6,), else ().
    A force case with dT: eps = const_law^-1 (F + beta dT), the strain includes the free thermal strain."""
    law = np.asarray(const_law, float)
    v = np.asarray(case["values"], float).ravel()
    force = case["kind"] == "force"
    if force and "dT" in case:
        if beta is None:
            raise ValueError("load case %s gives dT: the SG needs cte in its materials" % case.get("case"))
        v = v + np.asarray(beta, float).ravel()[:v.size] * case["dT"]
    H = law.shape[0] if n_model != 2 else 6
    if v.shape != (H,):
        raise ValueError("load case %s needs %d values for this law, it gives %d" % (case.get("case"), H, v.size))
    if n_model == 2 and refined:
        law = law[:6, :6]
    if n_model == 1 and refined:
        F = v if force else law @ v
        st = np.linalg.solve(law, F) if force else v
        s1 = np.linalg.solve(law, np.array([0.0, 0.0, 0.0, 0.0, F[2], -F[1]]))
        eps = st[_BEAM_CLASSICAL] + np.array([0.0, 0.0, -s1[2], s1[1]])
        return eps, (s1[_BEAM_CLASSICAL],)
    eps = np.linalg.solve(law, v) if force else v
    if n_model == 2 and refined and ("d1" in case or "d2" in case):
        return eps, tuple(np.asarray(case.get(k, np.zeros(6)), float).ravel() for k in ("d1", "d2"))
    if "d1" in case or "d2" in case:
        raise ValueError("d1 and d2 drive the refined plate (n_model 2, refined 1) only")
    return eps, ()


# ---- msg: solid

@partial(jax.jit, static_argnames=("n_model", "n_sg"))
def _batch_fields(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, u_end, eps, n_model, n_sg):
    """In:  x_end (E, N, d), basis tables, C_ess (E, 6, 6), u_end (E, 3, N, 3) the fields under the operators h, 1, 2,
         eps (H,), n_model, n_sg
    Out: x_q (E, Q, d), dV_q (E, Q) quadrature weight times |det J|,
         strain (E, Q, 6) = Ge eps + Gamma_h u_h + Gamma_1 u_1 + Gamma_2 u_2, stress (E, Q, 6)"""
    t = element_tables(x_end, dphi_dxi_qnp, phi_qn, W_q, n_model, n_sg)
    g = t["dphi_dx"]
    z = jnp.zeros(g.shape[:-1], g.dtype)
    g = jnp.concatenate([jnp.stack([z] * (3 - n_sg), -1), g], -1) if n_sg < 3 else g
    phi = jnp.broadcast_to(phi_qn, z.shape)

    def strain(u, dx, dy, dz):            # u (E, N, 3), rows (E, Q, N)
        a = lambda d, i: jnp.einsum("eqn,en->eq", d, u[..., i])    # noqa: E731
        return jnp.stack([a(dx, 0), a(dy, 1), a(dz, 2), a(dy, 2) + a(dz, 1), a(dx, 2) + a(dz, 0),
                          a(dx, 1) + a(dy, 0)], -1)
    G = (jnp.einsum("eqip,p->eqi", t["Ge"], eps) + strain(u_end[:, 0], g[..., 0], g[..., 1], g[..., 2])
         + strain(u_end[:, 1], phi, z, z) + strain(u_end[:, 2], z, phi, z))
    return jnp.einsum("qn,end->eqd", phi_qn, x_end), t["dV_q"], G, jnp.einsum("eij,eqj->eqi", C_ess, G)


@partial(jax.jit, static_argnames=("n_sg",))
def _batch_heat(x_end, dphi_dxi_qnp, phi_qn, W_q, k_ess, t_en, grad, n_sg):
    """In:  x_end (E, N, d), basis tables, k_ess (E, 3, 3), t_en (E, N) temperature fluctuation, grad (3,) macro
         temperature gradient, n_sg
    Out: x_q (E, Q, d), dV_q (E, Q), gradient (E, Q, 3) = grad + d(t)/dy, heat flux (E, Q, 3) = -k gradient"""
    t = element_tables(x_end, dphi_dxi_qnp, phi_qn, W_q, 3, n_sg)
    g = jnp.einsum("eqnd,en->eqd", t["dphi_dx"], t_en)
    if n_sg < 3:                          # the SG axes are the last of y1 y2 y3
        g = jnp.concatenate([jnp.zeros(g.shape[:-1] + (3 - n_sg,), g.dtype), g], -1)
    g = g + grad
    return jnp.einsum("qn,end->eqd", phi_qn, x_end), t["dV_q"], g, -jnp.einsum("eij,eqj->eqi", k_ess, g)


def temperature_fluctuations(sg, n_model, refined, points, report, thermal, conduction):
    """Fluctuations of the temperature loads, solved as in sg_homo.homo_solid (lengths over the SG size L, stiffness
    over a power of 2 near the largest modulus, the rigid-body Lagrange rows), in the input units.
    In:  sg, n_model, refined, points (V, d) checked for periodicity, report of detect_periodicity, thermal,
         conduction (bool) which fluctuation to solve
    Out: {V_T (n,) displacement fluctuation per unit temperature change, V_k (n / 3, 3) temperature fluctuation
         per unit macro gradient}, the keys asked for"""
    n_sg = int(sg["dim"])
    C_ess, temp_ess, k_ess = material_arrays(sg, n_model)
    if thermal and (temp_ess is None or not float(jnp.max(jnp.abs(temp_ess)))):
        raise ValueError("a load case gives dT: give cte in the materials of this SG")
    if conduction and k_ess is None:
        raise ValueError("a load case gives a temperature gradient: give conductivity in the materials of this SG "
                         "(n_model 3)")
    E = 1.0 if C_ess is None else unit_scale(jnp.max(jnp.abs(C_ess)))
    L = float(np.ptp(points, axis=0).max()) or 1.0
    pts = points / L
    batches = build_batches(sg["cells"], pts, n_sg)
    periodic_cells, dof_map, n, _, _ = periodic_remap(points, [np.asarray(b["cells"], np.int64) for b in batches],
                                                      n_model, report=report)
    S = solid_system(batches, periodic_cells, n, None if C_ess is None else C_ess / E, n_model, n_sg,
                     n_model == 2 and refined == 1)
    rows = [rigid_body_rows(pts, dof_map, b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"], b["periodic_cells"])
            for b in batches]
    Psi, C_rows = rows[-1][0], sum(r[1] for r in rows)
    if n_model != 1:
        C_rows = C_rows[:, :3]
    out = {}
    if thermal:                           # K V_T = Dha: X = solve(-Dha) is -V_T for the strain temp_ess / a_ref
        th = thermal_columns(S, n_model, temp_ess)
        solve = make_solver(str(sg.get("header", {}).get("solver", "auto")).strip(), J_euu=S["J"], n_unique=n,
                            C=C_rows, modes=Psi[:, :C_rows.shape[1]])
        out["V_T"] = -np.asarray(solve(-th["Dha"]))[:, 0] * (th["a_ref"] * L)
    if conduction:                        # <t> = 0, as k_eff in homo_solid
        J, Dhg, _ = conduction_system(S, k_ess)
        out["V_k"] = np.asarray(make_solver("direct", J_euu=J, n_unique=n // 3, ndof=1, C=C_rows[0::3, :1])(-Dhg)) * L
    return out



def dehom_solid(sg, n_model, refined, homo, cases):
    """msg: solid SG (and the 1-D layup SG of a shell wall). The SG is meshed, renumbered and checked for periodicity
    as in sg_homo.homo_solid, once, then each load case is recovered.
    In:  sg, n_model, refined, homo, cases
    Out: per case {points (P, d) Gauss points, element (P,) element of each point, weight (P,) integration weight of
         each point (sum = SG length, area or volume), strain, stress (P, 6) in the SG axes, order xx yy zz yz xz
         xy, engineering shear, macro_strain (H,)}. A case with dT: strain is the total strain (with the thermal
         fluctuation V_T dT), stress = C (strain - a dT), a the free thermal strain per unit temperature, macro_strain
         the total macro strain. A case with grad: temperature_gradient (P, 3) = grad + d(V_k grad)/dy and heat_flux
         (P, 3) = -k temperature_gradient, in the axes y1 y2 y3. An SG with the conductivity alone gives points,
         element, weight and these two."""
    n_sg = int(sg["dim"])
    if n_model == 1 and n_sg == 3:
        raise ValueError("a 3-D beam SG gives the beam law only: recover the local fields on its 2-D section SG")
    C_ess, temp_ess, k_ess = material_arrays(sg, n_model)
    points = np.array(sg["nodes"], float)[:, :n_sg]
    report = detect_periodicity(points, type_groups(sg["cells"]), macro_axes(n_model, n_sg), 3,
                                int(sg.get("header", {}).get("aperiodic", 0) or 0), verbose=False)
    if any(r["decision"] == "aperiodic" for r in report.values()):
        raise ValueError("an SG with an aperiodic direction pair has no dehomogenization yet")
    batches = build_batches(sg["cells"], points, n_sg)
    periodic_cells = periodic_remap(points, [np.asarray(b["cells"], np.int64) for b in batches], n_model,
                                    report=report)[0]
    thermal, conduction = any("dT" in c for c in cases), any("grad" in c for c in cases)
    fl = temperature_fluctuations(sg, n_model, refined, points, report, thermal, conduction) \
        if thermal or conduction else {}
    beta = None
    if thermal:
        beta = homo["beta_eff"] if n_model == 3 else homo["thermal"]["resultants"]
        Ca_e = np.einsum("eij,ej->ei", np.asarray(C_ess), np.asarray(temp_ess))      # C a per element
    out_cases = []
    for case in cases:
        res = {}
        if "grad" in case:
            out = dict(points=[], element=[], weight=[], temperature_gradient=[], heat_flux=[])
            t_n = jnp.asarray(fl["V_k"] @ case["grad"])
            for b, rc in zip(batches, periodic_cells):
                x_q, dV, g, q = _batch_heat(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"],
                                            jnp.asarray(k_ess)[jnp.asarray(b["idx"])], t_n[jnp.asarray(rc)],
                                            jnp.asarray(case["grad"]), n_sg)
                Q = x_q.shape[1]
                out["points"].append(np.asarray(x_q).reshape(-1, n_sg))
                out["element"].append(np.repeat(b["idx"], Q))
                out["weight"].append(np.asarray(dV).ravel())
                out["temperature_gradient"].append(np.asarray(g).reshape(-1, 3))
                out["heat_flux"].append(np.asarray(q).reshape(-1, 3))
            res = {k: np.concatenate(v) for k, v in out.items()}
        if C_ess is None:
            if "dT" in case or len(case["values"]):
                raise ValueError("load case %s: an SG with the conductivity alone takes g1 g2 g3 only"
                                 % case.get("case"))
            out_cases.append(res)
            continue
        eps, first = macro_states(n_model, refined, homo["const_law"], case, beta)
        V0 = np.asarray(homo["V0"])
        V1 = homo["V1"]
        u_h, u_1, u_2 = V0 @ eps, np.zeros(len(V0)), np.zeros(len(V0))
        if "dT" in case:                        # w = V0 eps + V_T dT
            u_h = u_h + fl["V_T"] * case["dT"]
        if n_model == 1 and first:              # w = V0 eps + V1 eps', the x1-derivative V0 eps' enters by value
            u_h, u_1 = u_h + np.asarray(V1) @ first[0], V0 @ first[0]
        elif first:                             # plate: V1 = [V11bar V12bar]
            V1 = np.asarray(V1)
            u_h = u_h + V1[:, :6] @ first[0] + V1[:, 6:] @ first[1]
            u_1, u_2 = V0 @ first[0], V0 @ first[1]
        U = jnp.asarray(np.stack([u_h, u_1, u_2], 1))
        out = dict(points=[], element=[], weight=[], strain=[], stress=[])
        for b, rc in zip(batches, periodic_cells):
            x_q, dV, G, S = _batch_fields(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"],
                                          C_ess[jnp.asarray(b["idx"])], _gather(U, jnp.asarray(rc), 3),
                                          jnp.asarray(eps), n_model, n_sg)
            Q = x_q.shape[1]
            out["points"].append(np.asarray(x_q).reshape(-1, n_sg))
            out["element"].append(np.repeat(b["idx"], Q))
            out["weight"].append(np.asarray(dV).ravel())
            out["strain"].append(np.asarray(G).reshape(-1, 6))
            S = np.asarray(S).reshape(-1, 6)
            if "dT" in case:                    # thermal stress C (strain - a dT)
                S = S - np.repeat(Ca_e[b["idx"]], Q, axis=0) * case["dT"]
            out["stress"].append(S)
        res.update({k: np.concatenate(v) for k, v in out.items()})
        res["macro_strain"] = eps
        out_cases.append(res)
    return out_cases


# ---- msg: shell

def layup_records(lams):
    """In:  lams.  Out: per layup SG {law (8, 8) wall law of homo_solid (classical 6 x 6 block first, then G), V0, V1
         of the layup SG, map: the through-thickness map of the classical wall strain, {z (Z,) depth, weight (Z,),
         ply (Z,), strain, stress (Z, 6, 6) per unit wall strain e11 e22 2e12 k11 k22 2k12}}"""
    out = []
    for lam in lams:
        wall = homo_solid(lam, 2, 1, "direct")
        unit = dehom_solid(lam, 2, 0, dict(const_law=wall["const_law"][:6, :6], V0=wall["V0"], V1=None),
                           [dict(case=str(k), kind="strain", values=np.eye(6)[k]) for k in range(6)])
        out.append(dict(law=wall["const_law"], V0=wall["V0"], V1=wall["V1"],
                        map=dict(z=unit[0]["points"][:, 0], weight=unit[0]["weight"], ply=unit[0]["element"],
                                 strain=np.stack([u["strain"] for u in unit], axis=2),
                                 stress=np.stack([u["stress"] for u in unit], axis=2))))
    return out


@partial(jax.jit, static_argnames=("n_model", "perm", "shear"))
def _wall_fields(x_end, e3, phi_pn, dphi_pnp, u_end, eps, n_model, perm, shear):
    """In:  x_end (E, N, 3) strips, e3 (E, 3), basis at P points of each element, u_end (E, 2, N, 6) the fields
         under the operators h and 1, eps (H,), n_model, perm, shear
    Out: x (E, P, 3) points, dA (E, P) area Jacobian, frame (E, P, 3, 3) rows a1 a2 n, all in perm order,
         strain (E, P, 8) = Ge eps + B_h u_h + B_1 u_1, rows e11 e22 2e12 k11 k22 2k12 2g13 2g23"""
    def one(x_nd, e3_e, u):
        pts = _shell_points(x_nd, e3_e, phi_pn, dphi_pnp, perm)
        Bh = _shell_B(None, pts, x_nd, e3_e, phi_pn, perm, shear)
        B1 = _shell_B(1, pts, x_nd, e3_e, phi_pn, perm, shear)
        s = (jnp.einsum("pih,h->pi", _shell_macro_Ge(pts, n_model), eps) + jnp.einsum("pin,n->pi", Bh, u[0].ravel())
             + jnp.einsum("pin,n->pi", B1, u[1].ravel()))
        return pts[6], pts[2], jnp.stack([pts[3], pts[4], pts[5]], axis=1), s
    return jax.vmap(one)(x_end, e3, u_end)


def dehom_shell(sg, n_model, refined, homo, cases):
    """msg: shell SG of line elements (3 to 5 nodes), two steps as in the old code.
    Step 1: the wall strains and resultants at the contour Gauss points from the macro beam (n_model 1) or solid
    (n_model 3) strains or forces. Step 2: each wall's 1-D layup SG (sg_utilities.layup_sg) turns its wall strains
    into the through-thickness strain and stress (classical plate recovery, V0 of the layup SG).
    In:  sg, n_model, refined, homo, cases
    Out: per case {wall: {points (P, 2) contour Gauss points in the section axes, element (P,), weight (P,) arc
         length of each point, frame (P, 3, 3) rows a1 (beam axis) a2 (contour) n (wall normal, along e3) in the
         axes (beam axis, section 1, section 2), strain (P, 8) e11 e22 2e12 k11 k22 2k12 2g13 2g23 at the
         reference surface, resultant (P, 8) N11 N22 N12 M11 M22 M12 Q13 Q23 per unit length, macro_strain (H,)},
         points (R, 2) through-thickness points in the section axes, wall_point (R,) its wall point, depth (R,) x3
         from the reference surface along n, ply (R,), weight (R,) arc length times thickness weight, strain,
         stress (R, 6) in the wall axes (a1, a2, n), order 11 22 33 23 13 12, engineering shear}"""
    if n_model not in (1, 3):
        raise ValueError("a line-element shell SG dehomogenizes from a beam (n_model 1) or a solid (n_model 3)")
    if any("dT" in c or "grad" in c for c in cases):
        raise ValueError("msg: shell has no thermal or conduction law: dT and g1 g2 g3 run on msg: solid SGs")
    ref = float(sg["header"].get("reference", REFERENCE_DEFAULT))
    points = np.array(sg["nodes"], float)[:, :3]
    if not is_line_mesh(points, sg["cells"]):
        raise ValueError("msg: shell dehomogenization runs on line elements (3 to 5 nodes), surface elements "
                         "are not built yet")
    cells = line_order(sg["cells"])
    nl = cells.shape[1]
    ax = int(np.argmin(np.ptp(points, axis=0)))
    cross = [k for k in range(3) if k != ax]
    perm = (ax, cross[0], cross[1])
    x_end, quad_nodes, h = line_strip(points, cells, ax)
    if n_model == 3:
        seg = np.concatenate([cells[:, k:k + 2] for k in range(nl - 1)])
        report = detect_periodicity(points[:, cross], [seg], (0, 1), 6, 0, cross, verbose=False)
        if any(r["decision"] == "aperiodic" for r in report.values()):
            raise ValueError("a line-element SG of the solid model must be periodic in its plane")
        red = periodic_remap(points[:, cross], [cells], 3, report=report, ndof=6)[0]
        periodic_cells = np.concatenate([red[0], red[0][:, ::-1]], axis=1)
    else:
        periodic_cells = quad_nodes
    e3 = jnp.asarray(np.asarray(sg["orientation"], float).reshape(-1, 9)[:, 6:9])
    g, w_p = np.polynomial.legendre.leggauss(nl)               # contour Gauss points, strip middle s = 0
    phi, dphi = strip_basis(nl, np.stack([g, np.zeros(nl)], axis=1))
    phi_pn, dphi_pnp = jnp.asarray(phi), jnp.asarray(dphi)
    sec = element_sections(sg)
    # step 2 set-up: each section's layup SG, its wall law (as homo_shell) and the through-thickness maps
    layups = homo.get("layups") or layup_records(layup_sgs(sg, ref))
    laws, maps = [r["law"] for r in layups], [r["map"] for r in layups]
    C8 = np.asarray(laws)[sec]
    sec_p = np.repeat(sec, len(w_p))
    V0 = np.asarray(homo["V0"])
    out_cases = []
    for case in cases:
        # step 1: the wall strains at the contour Gauss points
        eps, first = macro_states(n_model, refined, homo["const_law"], case)
        u_h, u_1 = V0 @ eps, np.zeros(len(V0))
        if first:                              # Timoshenko: w = V0 eps + V1 eps', w' = V0 eps'
            u_h, u_1 = u_h + np.asarray(homo["V1"]) @ first[0], V0 @ first[0]
        U = jnp.asarray(np.stack([u_h, u_1], 1))
        x, dA, frame, s = _wall_fields(x_end, e3, phi_pn, dphi_pnp, _gather(U, jnp.asarray(periodic_cells), 6),
                                       jnp.asarray(eps), n_model, perm, "mitc_line")
        E, P = dA.shape
        s = np.asarray(s).reshape(-1, 8)
        wall = dict(points=np.asarray(x).reshape(-1, 3)[:, 1:], element=np.repeat(np.arange(E), P),
                    weight=(np.asarray(dA) * w_p * 2.0 / h).ravel(), frame=np.asarray(frame).reshape(-1, 3, 3),
                    strain=s, resultant=np.einsum("pij,pj->pi", np.repeat(C8, P, axis=0), s), macro_strain=eps)
        # step 2: through the thickness of each wall point
        out = dict(points=[], wall_point=[], depth=[], ply=[], weight=[], strain=[], stress=[])
        for k, m in enumerate(maps):
            j = np.flatnonzero(sec_p == k)
            Z = len(m["z"])
            n = wall["frame"][j, 2, 1:]
            out["points"].append((wall["points"][j, None, :] + m["z"][None, :, None] * n[:, None, :]).reshape(-1, 2))
            out["wall_point"].append(np.repeat(j, Z))
            out["depth"].append(np.tile(m["z"], len(j)))
            out["ply"].append(np.tile(m["ply"], len(j)))
            out["weight"].append(np.outer(wall["weight"][j], m["weight"]).ravel())
            for f in ("strain", "stress"):
                out[f].append(np.einsum("zik,jk->jzi", m[f], wall["strain"][j, :6]).reshape(-1, 6))
        res = {k: np.concatenate(v) for k, v in out.items()}
        res["wall"] = wall
        out_cases.append(res)
    return out_cases
