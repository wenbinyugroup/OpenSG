"""sg_dehom.py -- linear dehomogenization of one SG: local strain and stress from the macro strains or forces.

yaml_path:   SG input with a dehom block, msg: solid or msg: shell (str)
homo:        msg_homo result of the same yaml, const_law, V0, V1, and for msg: shell optionally layups, one record of
             layup_records per section (dict)
lams:        1-D layup SGs of sg_utilities.layup_sgs, one per section (list)
cases:       load cases, each {case, kind "strain" | "force", values (H,), and d1, d2 (6,) for the refined plate,
             dT uniform temperature change, grad (3,) macro temperature gradient} (list)
case:        one load case (dict)
sg:          SG of sg_utilities.read_sg, or a 1-D layup SG of sg_utilities.layup_sg (sg_types.SG)
n_model:     macro model, 1 beam, 2 plate, 3 solid (int)
refined:     0 classical, 1 refined (Timoshenko beam, Reissner-Mindlin plate) (int)
path:        load file, numbers only: one row per load case, the values of the model, then the optional columns of
             load_columns (d1 d2, dT, g1 g2 g3), # comment lines skipped (str)
kind:        kind of every case of a load file, "strain" or "force" (str)
"""
import itertools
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
from opensg.sg_errors import InputError, MeshError
from opensg.sg_homo import homo_solid, msg_homo
from opensg.sg_mesh import build_batches, is_line_mesh, line_order, line_strip, strip_basis, type_groups
from opensg.sg_solvers import make_solver
from opensg.sg_utilities import element_sections, layup_sgs, material_arrays, read_sg

_BEAM_CLASSICAL = np.array([0, 3, 4, 5])        # eps11 k1 k2 k3 in the Timoshenko order eps11 2g12 2g13 k1 k2 k3
KINDS = ("strain", "force")
LOAD_FILE = "_loads.txt"                         # default load file: <yaml base>_loads.txt next to the yaml
EXTRA = (("d", 12), ("dT", 1), ("grad", 3))      # optional load file columns after the values, in this order


# ---- load cases: the dehom block of the yaml and the load file

def _case(case, kind, values, d1=None, d2=None, dT=None, grad=None):
    """Build one load case with float64 arrays.

    Parameters
    ----------
    case : str or int
        Case id.
    kind : str
        "strain" or "force".
    values : sequence of float or str
        Macro strains or forces, (H,).
    d1, d2 : sequence of float or str or None
        x1 and x2 derivatives of the refined plate strains, (6,).
    dT : float or str or None
        Uniform temperature change.
    grad : sequence of float or str or None
        Macro temperature gradient, (3,).

    Returns
    -------
    dict
        case : str, kind : str, values : ndarray (H,), and d1, d2 (6,), dT float, grad (3,) only when given.

    Raises
    ------
    InputError
        For an unknown kind or a gradient without 3 values.
    """
    kind = str(kind).strip()
    if kind not in KINDS:
        raise InputError("load case %s: kind is strain or force (give kind in the dehom block), got %r" % (case, kind))
    out = dict(case=str(case).strip(), kind=kind, values=np.array([float(v) for v in values], np.float64))
    for key, vals in (("d1", d1), ("d2", d2), ("grad", grad)):
        if vals is not None:
            out[key] = np.array([float(x) for x in vals], np.float64)
    if "grad" in out and out["grad"].shape != (3,):
        raise InputError("load case %s: grad has 3 values (dT/dy1 dT/dy2 dT/dy3), got %d" % (case, out["grad"].size))
    if dT is not None:
        out["dT"] = float(dT)
    return out


def load_columns(n_model, refined):
    """Column layouts of the load file of one macro model.

    Parameters
    ----------
    n_model : int
        Macro model.
    refined : int
        0 classical, 1 refined.

    Returns
    -------
    dict
        {number of columns: (number of values, extra groups)}: the values first (4 Euler-Bernoulli beam, 6 the other
        models), then the extra groups that are given, in the order d (d1 then d2, 12 columns, refined plate only),
        dT (1), grad (g1 g2 g3, 3). A row of 3 numbers is the macro temperature gradient alone.
    """
    n_values = 4 if n_model == 1 and not refined else 6
    extra = [(g, n) for g, n in EXTRA if g != "d" or (n_model == 2 and refined)]
    out = {3: (0, ("grad",))}
    for pick in itertools.product(*[(0, n) for _, n in extra]):
        out[n_values + sum(pick)] = (n_values, tuple(g for (g, _), n in zip(extra, pick) if n))
    return out


def read_load_table(path, kind=None, n_model=3, refined=0):
    """Read the load cases of a load file.

    Parameters
    ----------
    path : str
        Load file: numbers only, one row per load case, # comment lines and blank lines skipped. Each row holds the
        values of the model, then the optional columns of load_columns.
    kind : str
        "strain" or "force", the kind of every row.
    n_model : int
        Macro model.
    refined : int
        0 classical, 1 refined.

    Returns
    -------
    list of dict
        Load cases as _case builds them, numbered by row 1, 2, ...

    Raises
    ------
    InputError
        For a missing kind or a row whose number of columns fits no layout of the model.
    """
    if kind not in KINDS:
        raise InputError("%s: give the kind of the load file in the dehom block, strain or force, got %r"
                         % (path, kind))
    n_model = int(n_model)
    layouts = load_columns(n_model, 0 if n_model == 3 else int(refined))
    size = dict(EXTRA)
    with open(path) as f:
        rows = [ln.split("#")[0].split() for ln in f]
    cases = []
    for row in [row for row in rows if row]:
        number = len(cases) + 1
        if len(row) not in layouts:
            raise InputError("%s: load case %d has %d numbers, this model takes %s" % (
                path, number, len(row), " or ".join(str(n) for n in sorted(layouts))))
        n_values, groups = layouts[len(row)]
        got, at = {}, n_values
        for g in groups:
            got[g], at = row[at:at + size[g]], at + size[g]
        d = got.get("d")
        cases.append(_case(number, kind, row[:n_values], d[:6] if d else None, d[6:] if d else None,
                           got["dT"][0] if "dT" in got else None, got.get("grad")))
    return cases


def _model(yaml_path):
    """Macro model of a yaml by a line scan of its top-level keys.

    Parameters
    ----------
    yaml_path : str
        SG yaml.

    Returns
    -------
    n_model : int
        Macro model, 3 when the file gives none.
    refined : int
        0 classical, 1 refined, 0 for n_model 3.
    """
    found = {}
    with open(yaml_path) as f:
        for line in f:
            key, sep, value = line.partition(":")
            if sep and key in ("n_model", "refined") and key not in found:
                found[key] = value.split("#")[0].strip()
    n_model = int(found.get("n_model") or 3)
    return n_model, 0 if n_model == 3 else int(found.get("refined") or 0)


def read_dehom(yaml_path):
    """Read the load cases of the dehom block of a yaml.

    Parameters
    ----------
    yaml_path : str
        SG yaml.

    Returns
    -------
    list of dict
        The cases of the block first (their kind, else the kind of the block), then the rows of its load file (loads,
        or <yaml base>_loads.txt when the block names none and that file exists) with the kind of the block, [] when
        the yaml has no dehom block.

    Raises
    ------
    InputError
        For an unknown key in the dehom block.
    """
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
    unknown = set(block) - {"kind", "loads", "cases", "vtu"}
    if unknown:
        raise InputError("the dehom block has the keys kind, loads, cases and vtu, it gives %s"
                         % ", ".join(sorted(unknown)))
    kind = block.get("kind")
    cases = [_case(c.get("case", i + 1), c.get("kind", kind), c.get("values", []), c.get("d1"), c.get("d2"),
                   c.get("dT"), c.get("grad")) for i, c in enumerate(block.get("cases") or [])]
    loads = os.path.splitext(yaml_path)[0] + LOAD_FILE
    if block.get("loads"):
        loads = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), str(block["loads"]))
    if block.get("loads") or os.path.exists(loads):
        cases += read_load_table(loads, kind, *_model(yaml_path))
    return cases


def msg_dehom(yaml_path, homo=None, cases=None):
    """Dehomogenize one SG for its load cases.

    Parameters
    ----------
    yaml_path : str
        SG yaml.
    homo : dict or None
        msg_homo result of this yaml, None reads <base>.npz and <base>_layups.npz when they match, else runs msg_homo.
    cases : list of dict or None
        Load cases, None reads the dehom block.

    Returns
    -------
    list of dict
        One result per case, of dehom_solid (msg: solid) or dehom_shell (msg: shell).

    Raises
    ------
    InputError
        When there is no load case.
    """
    sg = read_sg(yaml_path)
    cases = read_dehom(yaml_path) if cases is None else cases
    if not cases:
        raise InputError("%s has no load case: give a dehom block with cases or a load file" % yaml_path)
    if homo is None:
        from opensg.sg_main import load_homo, shell_layups
        homo = load_homo(yaml_path)
        homo = msg_homo(yaml_path) if homo is None else homo
        if sg.msg == "shell":
            homo = dict(homo, layups=shell_layups(yaml_path, sg))
    n_model = int(sg.n_model)
    refined = 0 if n_model == 3 else int(sg.refined)
    route = dehom_solid if sg.msg == "solid" else dehom_shell
    return route(sg, n_model, refined, homo, cases)


def macro_states(n_model, refined, const_law, case, beta=None):
    """Macro strain of V0 and the first-order drivers of one load case.

    Parameters
    ----------
    n_model : int
        Macro model.
    refined : int
        0 classical, 1 refined.
    const_law : ndarray, (H, H)
        Constitutive law.
    case : dict
        Load case.
    beta : ndarray or None, (H,)
        Thermal resultants per unit temperature, needed when a force case gives dT.

    Returns
    -------
    eps_h : ndarray, (H0,)
        Strain of V0, H0 = 4 beam, 6 plate and solid (with the free thermal strain for a force case with dT).
    first : tuple of ndarray
        Timoshenko beam (eps1 (4,),) the x1 derivative of the strain, refined plate (d1 (6,), d2 (6,)), else ().

    Raises
    ------
    InputError
        For dT without beta, a wrong number of values, or d1, d2 outside the refined plate.
    """
    law_hh = np.asarray(const_law, float)
    v_h = np.asarray(case["values"], float).ravel()
    force = case["kind"] == "force"
    if force and "dT" in case:
        if beta is None:
            raise InputError("load case %s gives dT: the SG needs cte in its materials" % case.get("case"))
        v_h = v_h + np.asarray(beta, float).ravel()[:v_h.size] * case["dT"]
    H = law_hh.shape[0] if n_model != 2 else 6
    if v_h.shape != (H,):
        raise InputError("load case %s needs %d values for this law, it gives %d" % (case.get("case"), H, v_h.size))
    if n_model == 2 and refined:
        law_hh = law_hh[:6, :6]
    if n_model == 1 and refined:
        F_h = v_h if force else law_hh @ v_h
        eps_t_h = np.linalg.solve(law_hh, F_h) if force else v_h
        eps1_h = np.linalg.solve(law_hh, np.array([0.0, 0.0, 0.0, 0.0, F_h[2], -F_h[1]]))
        eps_h = eps_t_h[_BEAM_CLASSICAL] + np.array([0.0, 0.0, -eps1_h[2], eps1_h[1]])
        return eps_h, (eps1_h[_BEAM_CLASSICAL],)
    eps_h = np.linalg.solve(law_hh, v_h) if force else v_h
    if n_model == 2 and refined and ("d1" in case or "d2" in case):
        return eps_h, tuple(np.asarray(case.get(k, np.zeros(6)), float).ravel() for k in ("d1", "d2"))
    if "d1" in case or "d2" in case:
        raise InputError("d1 and d2 drive the refined plate (n_model 2, refined 1) only")
    return eps_h, ()


# ---- msg: solid

@partial(jax.jit, static_argnames=("n_model", "n_sg"))
def _batch_fields(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, u_eknd, eps_h, n_model, n_sg):
    """Local strain and stress at the Gauss points of one element batch.

    Parameters
    ----------
    x_end : jax.Array, (E, N, d)
        Element node coordinates.
    dphi_dxi_qnp, phi_qn, W_q : jax.Array
        Basis tables of the batch, (Q, N, d), (Q, N), (Q,).
    C_ess : jax.Array, (E, 6, 6)
        Element stiffness in the SG axes.
    u_eknd : jax.Array, (E, 3, N, 3)
        Element node fields under the operators h, 1, 2.
    eps_h : jax.Array, (H,)
        Macro strain.
    n_model, n_sg : int
        Macro model and SG dimension.

    Returns
    -------
    x_eqd : jax.Array, (E, Q, d)
        Gauss points.
    dV_eq : jax.Array, (E, Q)
        Quadrature weight times abs(det J).
    strain_eqi : jax.Array, (E, Q, 6)
        Strain, engineering shear.
    stress_eqi : jax.Array, (E, Q, 6)
        Stress.
    """
    tab = element_tables(x_end, dphi_dxi_qnp, phi_qn, W_q, n_model, n_sg)
    dphi_eqnk = tab["dphi_dx"]
    zero_eqn = jnp.zeros(dphi_eqnk.shape[:-1], dphi_eqnk.dtype)
    dphi_eqnk = (jnp.concatenate([jnp.stack([zero_eqn] * (3 - n_sg), -1), dphi_eqnk], -1) if n_sg < 3
                 else dphi_eqnk)
    phi_eqn = jnp.broadcast_to(phi_qn, zero_eqn.shape)

    def strain(u_end, dx_eqn, dy_eqn, dz_eqn):
        def grad(d_eqn, i):
            return jnp.einsum("eqn,en->eq", d_eqn, u_end[..., i])
        return jnp.stack([grad(dx_eqn, 0), grad(dy_eqn, 1), grad(dz_eqn, 2), grad(dy_eqn, 2) + grad(dz_eqn, 1),
                          grad(dx_eqn, 2) + grad(dz_eqn, 0), grad(dx_eqn, 1) + grad(dy_eqn, 0)], -1)
    strain_eqi = (jnp.einsum("eqip,p->eqi", tab["Ge"], eps_h)
                  + strain(u_eknd[:, 0], dphi_eqnk[..., 0], dphi_eqnk[..., 1], dphi_eqnk[..., 2])
                  + strain(u_eknd[:, 1], phi_eqn, zero_eqn, zero_eqn)
                  + strain(u_eknd[:, 2], zero_eqn, phi_eqn, zero_eqn))
    return (jnp.einsum("qn,end->eqd", phi_qn, x_end), tab["dV_q"], strain_eqi,
            jnp.einsum("eij,eqj->eqi", C_ess, strain_eqi))


@partial(jax.jit, static_argnames=("n_sg",))
def _batch_heat(x_end, dphi_dxi_qnp, phi_qn, W_q, k_ess, t_en, grad_k, n_sg):
    """Local temperature gradient and heat flux at the Gauss points of one element batch.

    Parameters
    ----------
    x_end : jax.Array, (E, N, d)
        Element node coordinates.
    dphi_dxi_qnp, phi_qn, W_q : jax.Array
        Basis tables of the batch.
    k_ess : jax.Array, (E, 3, 3)
        Element conductivity.
    t_en : jax.Array, (E, N)
        Temperature fluctuation at the element nodes.
    grad_k : jax.Array, (3,)
        Macro temperature gradient.
    n_sg : int
        SG dimension.

    Returns
    -------
    x_eqd : jax.Array, (E, Q, d)
        Gauss points.
    dV_eq : jax.Array, (E, Q)
        Quadrature weight times abs(det J).
    grad_eqk : jax.Array, (E, Q, 3)
        Local temperature gradient.
    flux_eqk : jax.Array, (E, Q, 3)
        Heat flux, -k times the gradient.
    """
    tab = element_tables(x_end, dphi_dxi_qnp, phi_qn, W_q, 3, n_sg)
    grad_eqk = jnp.einsum("eqnd,en->eqd", tab["dphi_dx"], t_en)
    if n_sg < 3:                          # the SG axes are the last of y1 y2 y3
        grad_eqk = jnp.concatenate([jnp.zeros(grad_eqk.shape[:-1] + (3 - n_sg,), grad_eqk.dtype), grad_eqk], -1)
    grad_eqk = grad_eqk + grad_k
    return (jnp.einsum("qn,end->eqd", phi_qn, x_end), tab["dV_q"], grad_eqk,
            -jnp.einsum("eij,eqj->eqi", k_ess, grad_eqk))


def temperature_fluctuations(sg, n_model, refined, points, report, thermal, conduction):
    """Fluctuations of the temperature loads, solved as in sg_homo.homo_solid and returned in the input units.

    Parameters
    ----------
    sg : SG
        SG.
    n_model : int
        Macro model.
    refined : int
        0 classical, 1 refined.
    points : ndarray, (V, d)
        Node coordinates checked for periodicity.
    report : dict
        Periodicity report of detect_periodicity.
    thermal : bool
        Solve the fluctuation per unit temperature change.
    conduction : bool
        Solve the temperature fluctuation per unit macro gradient.

    Returns
    -------
    dict
        V_T : ndarray (n,), displacement fluctuation per unit temperature change, when thermal.
        V_k : ndarray (n / 3, 3), temperature fluctuation per unit macro gradient, when conduction.

    Raises
    ------
    InputError
        When the materials lack cte (thermal) or conductivity (conduction).
    """
    n_sg = int(sg.dim)
    C_ess, temp_ess, k_ess = material_arrays(sg, n_model)
    if thermal and (temp_ess is None or not float(jnp.max(jnp.abs(temp_ess)))):
        raise InputError("a load case gives dT: give cte in the materials of this SG")
    if conduction and k_ess is None:
        raise InputError("a load case gives a temperature gradient: give conductivity in the materials of this SG "
                         "(n_model 3)")
    E_ref = 1.0 if C_ess is None else unit_scale(jnp.max(jnp.abs(C_ess)))
    L_ref = float(np.ptp(points, axis=0).max()) or 1.0
    points_scaled = points / L_ref
    batches = build_batches(sg.cells, points_scaled, n_sg)
    periodic_cells, dof_map, n_dof, _, _ = periodic_remap(points, [np.asarray(b["cells"], np.int64) for b in batches],
                                                          n_model, report=report)
    system = solid_system(batches, periodic_cells, n_dof, None if C_ess is None else C_ess / E_ref, n_model, n_sg,
                          n_model == 2 and refined == 1)
    rows = [rigid_body_rows(points_scaled, dof_map, b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"],
                            b["periodic_cells"]) for b in batches]
    Psi, C_rows = rows[-1][0], sum(row[1] for row in rows)
    if n_model != 1:
        C_rows = C_rows[:, :3]
    out = {}
    if thermal:                           # K V_T = Dha: X = solve(-Dha) is -V_T for the strain temp_ess / a_ref
        th = thermal_columns(system, n_model, temp_ess)
        solve = make_solver(sg.solver, J_euu=system["J"],
                            n_unique=n_dof, C=C_rows, modes=Psi[:, :C_rows.shape[1]])
        out["V_T"] = -np.asarray(solve(-th["Dha"]))[:, 0] * (th["a_ref"] * L_ref)
    if conduction:                        # <t> = 0, as k_eff in homo_solid
        J, Dhg, _ = conduction_system(system, k_ess)
        out["V_k"] = np.asarray(make_solver("direct", J_euu=J, n_unique=n_dof // 3, ndof=1,
                                            C=C_rows[0::3, :1])(-Dhg)) * L_ref
    return out


def dehom_solid(sg, n_model, refined, homo, cases):
    """Local fields of an msg: solid SG (or of the 1-D layup SG of a shell wall) for every load case.

    Parameters
    ----------
    sg : SG
        SG.
    n_model : int
        Macro model.
    refined : int
        0 classical, 1 refined.
    homo : dict
        msg_homo result (const_law, V0, V1, and beta_eff or thermal for dT cases).
    cases : list of dict
        Load cases.

    Returns
    -------
    list of dict
        Per case: points (P, d) Gauss points, element (P,), weight (P,) integration weight, strain and stress (P, 6)
        in the SG axes (order 11 22 33 23 13 12, engineering shear), macro_strain (H,). A case with grad adds
        temperature_gradient (P, 3) and heat_flux (P, 3). An SG with the conductivity alone gives points, element,
        weight and these two.

    Raises
    ------
    InputError
        For a 3-D beam SG, an aperiodic SG, or a strain or dT load on an SG with the conductivity alone.
    """
    n_sg = int(sg.dim)
    if n_model == 1 and n_sg == 3:
        raise InputError("a 3-D beam SG gives the beam law only: recover the local fields on its 2-D section SG")
    C_ess, temp_ess, k_ess = material_arrays(sg, n_model)
    points = np.array(sg.nodes, float)[:, :n_sg]
    report = detect_periodicity(points, type_groups(sg.cells), macro_axes(n_model, n_sg), 3,
                                sg.aperiodic, verbose=False)
    if any(rep["decision"] == "aperiodic" for rep in report.values()):
        raise InputError("an SG with an aperiodic direction pair has no dehomogenization yet: dehomogenize a "
                         "periodic SG")
    batches = build_batches(sg.cells, points, n_sg)
    periodic_cells = periodic_remap(points, [np.asarray(b["cells"], np.int64) for b in batches], n_model,
                                    report=report)[0]
    thermal, conduction = any("dT" in c for c in cases), any("grad" in c for c in cases)
    fluct = temperature_fluctuations(sg, n_model, refined, points, report, thermal, conduction) \
        if thermal or conduction else {}
    beta = None
    if thermal:
        beta = homo["beta_eff"] if n_model == 3 else homo["thermal"]["resultants"]
        Ca_ei = np.einsum("eij,ej->ei", np.asarray(C_ess), np.asarray(temp_ess))      # C a per element
    out_cases = []
    for case in cases:
        res = {}
        if "grad" in case:
            out = dict(points=[], element=[], weight=[], temperature_gradient=[], heat_flux=[])
            t_n = jnp.asarray(fluct["V_k"] @ case["grad"])
            for b, cells_en in zip(batches, periodic_cells):
                x_eqd, dV_eq, grad_eqk, flux_eqk = _batch_heat(
                    b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"], jnp.asarray(k_ess)[jnp.asarray(b["idx"])],
                    t_n[jnp.asarray(cells_en)], jnp.asarray(case["grad"]), n_sg)
                n_q = x_eqd.shape[1]
                out["points"].append(np.asarray(x_eqd).reshape(-1, n_sg))
                out["element"].append(np.repeat(b["idx"], n_q))
                out["weight"].append(np.asarray(dV_eq).ravel())
                out["temperature_gradient"].append(np.asarray(grad_eqk).reshape(-1, 3))
                out["heat_flux"].append(np.asarray(flux_eqk).reshape(-1, 3))
            res = {k: np.concatenate(v) for k, v in out.items()}
        if C_ess is None:
            if "dT" in case or len(case["values"]):
                raise InputError("load case %s: an SG with the conductivity alone takes g1 g2 g3 only"
                                 % case.get("case"))
            out_cases.append(res)
            continue
        eps_h, first = macro_states(n_model, refined, homo["const_law"], case, beta)
        V0 = np.asarray(homo["V0"])
        V1 = homo["V1"]
        u_h, u_1, u_2 = V0 @ eps_h, np.zeros(len(V0)), np.zeros(len(V0))
        if "dT" in case:                        # w = V0 eps + V_T dT
            u_h = u_h + fluct["V_T"] * case["dT"]
        if n_model == 1 and first:              # w = V0 eps + V1 eps', the x1-derivative V0 eps' enters by value
            u_h, u_1 = u_h + np.asarray(V1) @ first[0], V0 @ first[0]
        elif first:                             # plate: V1 = [V11bar V12bar]
            V1 = np.asarray(V1)
            u_h = u_h + V1[:, :6] @ first[0] + V1[:, 6:] @ first[1]
            u_1, u_2 = V0 @ first[0], V0 @ first[1]
        u_nk = jnp.asarray(np.stack([u_h, u_1, u_2], 1))
        out = dict(points=[], element=[], weight=[], strain=[], stress=[])
        for b, cells_en in zip(batches, periodic_cells):
            x_eqd, dV_eq, strain_eqi, stress_eqi = _batch_fields(
                b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"], C_ess[jnp.asarray(b["idx"])],
                _gather(u_nk, jnp.asarray(cells_en), 3), jnp.asarray(eps_h), n_model, n_sg)
            n_q = x_eqd.shape[1]
            out["points"].append(np.asarray(x_eqd).reshape(-1, n_sg))
            out["element"].append(np.repeat(b["idx"], n_q))
            out["weight"].append(np.asarray(dV_eq).ravel())
            out["strain"].append(np.asarray(strain_eqi).reshape(-1, 6))
            stress_pi = np.asarray(stress_eqi).reshape(-1, 6)
            if "dT" in case:                    # thermal stress C (strain - a dT)
                stress_pi = stress_pi - np.repeat(Ca_ei[b["idx"]], n_q, axis=0) * case["dT"]
            out["stress"].append(stress_pi)
        res.update({k: np.concatenate(v) for k, v in out.items()})
        res["macro_strain"] = eps_h
        out_cases.append(res)
    return out_cases


# ---- msg: shell

def layup_records(lams):
    """Wall law, V0, V1 and through-thickness map of each 1-D layup SG.

    Parameters
    ----------
    lams : list of SG
        1-D layup SGs.

    Returns
    -------
    list of dict
        Per layup: law (8, 8) wall law of homo_solid (classical 6 x 6 block first, then G), V0, V1 of the layup SG,
        map: {z (Z,) depth, weight (Z,), ply (Z,), strain (Z, 6, 6), stress (Z, 6, 6) per unit wall strain
        e11 e22 2e12 k11 k22 2k12}.
    """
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
def _wall_fields(x_end, e3_ek, phi_pn, dphi_pnp, u_eknj, eps_h, n_model, perm, shear):
    """Wall strain at the contour Gauss points of every line element.

    Parameters
    ----------
    x_end : jax.Array, (E, N, 3)
        Strip node coordinates.
    e3_ek : jax.Array, (E, 3)
        Element e3 axis.
    phi_pn, dphi_pnp : jax.Array
        Strip basis at the P points of an element, (P, N), (P, N, 2).
    u_eknj : jax.Array, (E, 2, N, 6)
        Element node fields under the operators h and 1.
    eps_h : jax.Array, (H,)
        Macro strain.
    n_model : int
        Macro model.
    perm : tuple of int
        Axis order (beam axis, section 1, section 2).
    shear : str
        Shear treatment of sg_assembly._shell_B.

    Returns
    -------
    x_epk : jax.Array, (E, P, 3)
        Points, in perm order.
    dA_ep : jax.Array, (E, P)
        Area Jacobian.
    frame_epij : jax.Array, (E, P, 3, 3)
        Rows a1 a2 n.
    strain_epi : jax.Array, (E, P, 8)
        e11 e22 2e12 k11 k22 2k12 2g13 2g23.
    """
    def one(x_nd, e3_k, u_knj):
        pts = _shell_points(x_nd, e3_k, phi_pn, dphi_pnp, perm)
        B_h = _shell_B(None, pts, x_nd, e3_k, phi_pn, perm, shear)
        B_1 = _shell_B(1, pts, x_nd, e3_k, phi_pn, perm, shear)
        strain_pi = (jnp.einsum("pih,h->pi", _shell_macro_Ge(pts, n_model), eps_h)
                     + jnp.einsum("pin,n->pi", B_h, u_knj[0].ravel())
                     + jnp.einsum("pin,n->pi", B_1, u_knj[1].ravel()))
        return pts[6], pts[2], jnp.stack([pts[3], pts[4], pts[5]], axis=1), strain_pi
    return jax.vmap(one)(x_end, e3_ek, u_eknj)


def dehom_shell(sg, n_model, refined, homo, cases):
    """Local fields of an msg: shell SG of line elements (3 to 5 nodes) in two steps: wall, then through the thickness.

    Parameters
    ----------
    sg : SG
        SG, msg: shell.
    n_model : int
        Macro model, 1 beam or 3 solid.
    refined : int
        0 classical, 1 refined.
    homo : dict
        msg_homo result (const_law, V0, V1, optionally layups).
    cases : list of dict
        Load cases.

    Returns
    -------
    list of dict
        Per case:
        wall : dict, points (P, 2) contour Gauss points in the section axes, element (P,), weight (P,) arc length,
        frame (P, 3, 3) rows a1 a2 n in the axes (beam axis, section 1, section 2), strain (P, 8)
        e11 e22 2e12 k11 k22 2k12 2g13 2g23, resultant (P, 8) N11 N22 N12 M11 M22 M12 Q13 Q23, macro_strain (H,).
        points (R, 2), wall_point (R,), depth (R,), ply (R,), weight (R,), strain and stress (R, 6) in the wall axes
        a1 a2 n, order 11 22 33 23 13 12, engineering shear.

    Raises
    ------
    InputError
        For n_model 2, thermal or conduction loads, or surface elements.
    MeshError
        For an aperiodic solid-model SG.
    """
    if n_model not in (1, 3):
        raise InputError("a line-element shell SG dehomogenizes from a beam (n_model 1) or a solid (n_model 3)")
    if any("dT" in c or "grad" in c for c in cases):
        raise InputError("msg: shell has no thermal or conduction law: dT and g1 g2 g3 run on msg: solid SGs")
    ref = sg.reference
    points = np.array(sg.nodes, float)[:, :3]
    if not is_line_mesh(points, sg.cells):
        raise InputError("msg: shell dehomogenization runs on line elements (3 to 5 nodes), surface elements "
                         "are not built yet")
    cells_en = line_order(sg.cells)
    n_node = cells_en.shape[1]
    ax = int(np.argmin(np.ptp(points, axis=0)))
    cross = [k for k in range(3) if k != ax]
    perm = (ax, cross[0], cross[1])
    x_end, quad_nodes, h = line_strip(points, cells_en, ax)
    if n_model == 3:
        seg_e2 = np.concatenate([cells_en[:, k:k + 2] for k in range(n_node - 1)])
        report = detect_periodicity(points[:, cross], [seg_e2], (0, 1), 6, 0, cross, verbose=False)
        if any(rep["decision"] == "aperiodic" for rep in report.values()):
            raise MeshError("a line-element SG of the solid model must be periodic in its plane")
        remapped = periodic_remap(points[:, cross], [cells_en], 3, report=report, ndof=6)[0]
        periodic_cells = np.concatenate([remapped[0], remapped[0][:, ::-1]], axis=1)
    else:
        periodic_cells = quad_nodes
    e3_ek = jnp.asarray(np.asarray(sg.orientation, float).reshape(-1, 9)[:, 6:9])
    g_p, w_p = np.polynomial.legendre.leggauss(n_node)          # contour Gauss points, strip middle s = 0
    phi, dphi = strip_basis(n_node, np.stack([g_p, np.zeros(n_node)], axis=1))
    phi_pn, dphi_pnp = jnp.asarray(phi), jnp.asarray(dphi)
    sec_e = element_sections(sg)
    # step 2 set-up: each section's layup SG, its wall law (as homo_shell) and the through-thickness maps
    layups = homo.get("layups") or layup_records(layup_sgs(sg, ref))
    laws, maps = [rec["law"] for rec in layups], [rec["map"] for rec in layups]
    C8_eij = np.asarray(laws)[sec_e]
    sec_p = np.repeat(sec_e, len(w_p))
    V0 = np.asarray(homo["V0"])
    out_cases = []
    for case in cases:
        # step 1: the wall strains at the contour Gauss points
        eps_h, first = macro_states(n_model, refined, homo["const_law"], case)
        u_h, u_1 = V0 @ eps_h, np.zeros(len(V0))
        if first:                              # Timoshenko: w = V0 eps + V1 eps', w' = V0 eps'
            u_h, u_1 = u_h + np.asarray(homo["V1"]) @ first[0], V0 @ first[0]
        u_nk = jnp.asarray(np.stack([u_h, u_1], 1))
        x_epk, dA_ep, frame_epij, strain_epi = _wall_fields(
            x_end, e3_ek, phi_pn, dphi_pnp, _gather(u_nk, jnp.asarray(periodic_cells), 6), jnp.asarray(eps_h),
            n_model, perm, "mitc_line")
        n_e, n_p = dA_ep.shape
        strain_pi = np.asarray(strain_epi).reshape(-1, 8)
        wall = dict(points=np.asarray(x_epk).reshape(-1, 3)[:, 1:], element=np.repeat(np.arange(n_e), n_p),
                    weight=(np.asarray(dA_ep) * w_p * 2.0 / h).ravel(),
                    frame=np.asarray(frame_epij).reshape(-1, 3, 3), strain=strain_pi,
                    resultant=np.einsum("pij,pj->pi", np.repeat(C8_eij, n_p, axis=0), strain_pi), macro_strain=eps_h)
        # step 2: through the thickness of each wall point
        out = dict(points=[], wall_point=[], depth=[], ply=[], weight=[], strain=[], stress=[])
        for k, m in enumerate(maps):
            j_p = np.flatnonzero(sec_p == k)
            n_z = len(m["z"])
            n_pk = wall["frame"][j_p, 2, 1:]
            out["points"].append((wall["points"][j_p, None, :] + m["z"][None, :, None] * n_pk[:, None, :])
                                 .reshape(-1, 2))
            out["wall_point"].append(np.repeat(j_p, n_z))
            out["depth"].append(np.tile(m["z"], len(j_p)))
            out["ply"].append(np.tile(m["ply"], len(j_p)))
            out["weight"].append(np.outer(wall["weight"][j_p], m["weight"]).ravel())
            for field in ("strain", "stress"):
                out[field].append(np.einsum("zik,jk->jzi", m[field], wall["strain"][j_p, :6]).reshape(-1, 6))
        res = {k: np.concatenate(v) for k, v in out.items()}
        res["wall"] = wall
        out_cases.append(res)
    return out_cases
