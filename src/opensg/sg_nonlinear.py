"""sg_nonlinear.py -- geometrically nonlinear classical beam on a 2-D cross-section SG meshed with solid elements.

yaml_path:      SG input, msg: solid, n_model: 1, refined: 0, with a block "nonlinear:" (strain, steps, tol, max_iter)
sg:             SG of sg_utilities.read_sg, 2-D cross-section (sg_types.SG)
eps_bar:        macro strain [eps11 k1 k2 k3] (4,)
n_steps:        load steps, the strain grows in equal parts (int)
tol:            Newton stop, 2-norm of the equilibrium residual over the 2-norm of the load of the step (float)
max_iter:       Newton iterations allowed per step (int)
solver:         linear solver of sg_solvers for every Newton step and the tangent law (str)
homo:           msg_homo result of the same yaml, None reads <base>.npz (Result or dict)
lin:            linear classical beam law of homo_solid, const_law (4, 4) and V0 (n, 4), None solves it (dict)
"""
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp

from fe_jax.setup import transform_global_unraveled_to_element_node

from opensg.sg_assembly import _grad_rows, _scatter, _slab_map
from opensg.sg_constitutive import classical
from opensg.sg_constraints import macro_axes, periodic_remap, rigid_body_rows
from opensg.sg_errors import InputError
from opensg.sg_homo import homo_solid
from opensg.sg_mesh import build_batches, sg_measure
from opensg.sg_solvers import make_solver
from opensg.sg_utilities import material_arrays, read_sg, slab_budget

N_STEPS = 1         # load steps when the yaml gives none
TOL = 1e-9          # Newton stop when the yaml gives none (femx nonlinear_rtol)
MAX_ITER = 25       # Newton iterations per step when the yaml gives none (femx nonlinear_max_iter)
H = 4               # classical beam strains eps11 k1 k2 k3
_EYE = jnp.eye(3)


def msg_nonlinear(yaml_path, homo=None):
    """Nonlinear classical beam of a yaml at the strain and steps of its nonlinear block.

    Parameters
    ----------
    yaml_path : str
        SG yaml.
    homo : dict or None
        msg_homo result of this yaml, None reads <base>.npz when it matches the yaml, else homo_solid runs.

    Returns
    -------
    dict
        The result of homo_nonlinear.

    Raises
    ------
    InputError
        When the SG is not a 2-D msg: solid classical beam SG or the yaml has no nonlinear strain.
    """
    sg = read_sg(yaml_path)
    if sg.msg != "solid" or sg.n_model != 1 or sg.refined != 0 or int(sg.dim) != 2:
        raise InputError("the nonlinear route is the classical beam on a 2-D cross-section SG meshed with solid "
                         "elements: msg: solid, n_model: 1, refined: 0, the yaml gives msg %r, n_model %r, refined %r, "
                         "a %s-D SG" % (sg.msg, sg.n_model, sg.refined, sg.dim))
    block = nonlinear_block(yaml_path)
    if block is None or "strain" not in block:
        raise InputError("the yaml needs a block nonlinear: with strain: [eps11, k1, k2, k3] (the macro strain)")
    if homo is None:
        from opensg.sg_main import load_homo
        homo = load_homo(yaml_path)
    return homo_nonlinear(sg, block["strain"], int(block.get("steps", N_STEPS)), float(block.get("tol", TOL)),
                          int(block.get("max_iter", MAX_ITER)), sg.solver, homo)


def nonlinear_block(yaml_path):
    """Parse the top-level nonlinear block of a yaml alone (the mesh is not read).

    Parameters
    ----------
    yaml_path : str
        SG yaml.

    Returns
    -------
    dict or None
        The block, None when the file has none.
    """
    import yaml
    lines, inside = [], False
    with open(yaml_path) as f:
        for line in f:
            if line.startswith("nonlinear:"):
                inside = True
            elif inside and line.strip() and not line[0].isspace() and not line.lstrip().startswith("#"):
                break
            if inside:
                lines.append(line)
    return yaml.safe_load("".join(lines))["nonlinear"] if lines else None


# ---- the element

def _beam_residual(uh_ni_flat, eb_h, phi_qn, d2_qn, d3_qn, y_qi, C_ss, dV_q):
    """Residual, macro resultants, Green-Lagrange strain and stress of one element at a state.

    Parameters
    ----------
    uh_ni_flat : jax.Array, (3N,)
        Element fluctuation, node by node.
    eb_h : jax.Array, (4,)
        Macro strain eps11 k1 k2 k3.
    phi_qn : jax.Array, (Q, N)
        Basis at the Gauss points.
    d2_qn, d3_qn : jax.Array, (Q, N)
        Basis derivatives along y2 and y3.
    y_qi : jax.Array, (Q, 3)
        Gauss points (0, y2, y3).
    C_ss : jax.Array, (6, 6)
        Element stiffness.
    dV_q : jax.Array, (Q,)
        Quadrature weight times abs(det J).

    Returns
    -------
    R_n : jax.Array, (3N,)
        Residual, integral of Gamma_h^T S.
    F_h : jax.Array, (4,)
        Macro resultants, integral of Gamma_eps^T S.
    E_q : jax.Array, (Q, 6)
        Green-Lagrange strain, shear doubled.
    S_q : jax.Array, (Q, 6)
        Second Piola-Kirchhoff stress.
    """
    e1, e2, e3 = _EYE
    n_q, n_n = phi_qn.shape
    uh_ni = uh_ni_flat.reshape(n_n, 3)
    kappa_i = eb_h[1:4]
    p_qi = y_qi + jnp.einsum("qn,ni->qi", phi_qn, uh_ni)
    f1_qi = (1.0 + eb_h[0]) * e1 + jnp.cross(kappa_i, p_qi)
    f2_qi = e2 + jnp.einsum("qn,ni->qi", d2_qn, uh_ni)
    f3_qi = e3 + jnp.einsum("qn,ni->qi", d3_qn, uh_ni)

    def nf(a_qn, f_qc):
        return a_qn[:, :, None] * f_qc[:, None, :]

    Gh_qsn = jnp.stack([nf(phi_qn, jnp.cross(f1_qi, kappa_i)), nf(d2_qn, f2_qi), nf(d3_qn, f3_qi),
                        nf(d2_qn, f3_qi) + nf(d3_qn, f2_qi),
                        nf(phi_qn, jnp.cross(f3_qi, kappa_i)) + nf(d3_qn, f1_qi),
                        nf(phi_qn, jnp.cross(f2_qi, kappa_i)) + nf(d2_qn, f1_qi)], axis=1).reshape(n_q, 6, n_n * 3)
    D1_qch = jnp.stack([jnp.broadcast_to(e1, p_qi.shape), jnp.cross(e1, p_qi), jnp.cross(e2, p_qi),
                        jnp.cross(e3, p_qi)], axis=-1)
    zeros_qh = jnp.zeros((n_q, 4), dtype=p_qi.dtype)
    Ge_qsh = jnp.stack([jnp.einsum("qc,qch->qh", f1_qi, D1_qch), zeros_qh, zeros_qh, zeros_qh,
                        jnp.einsum("qc,qch->qh", f3_qi, D1_qch), jnp.einsum("qc,qch->qh", f2_qi, D1_qch)], axis=1)

    def dot(a, b):
        return jnp.sum(a * b, axis=-1)

    E_q = jnp.stack([0.5 * (dot(f1_qi, f1_qi) - 1.0), 0.5 * (dot(f2_qi, f2_qi) - 1.0),
                     0.5 * (dot(f3_qi, f3_qi) - 1.0), dot(f2_qi, f3_qi), dot(f1_qi, f3_qi), dot(f1_qi, f2_qi)], axis=1)
    S_q = E_q @ C_ss.T
    return (jnp.einsum("qsn,qs,q->n", Gh_qsn, S_q, dV_q), jnp.einsum("qsh,qs,q->h", Ge_qsh, S_q, dV_q), E_q, S_q)


def _element(u_nd, x_nd, C_ss, eb_h, dphi_dxi_qnp, phi_qn, W_q):
    """One element at the state (u_nd, eb_h): residuals, tangents, strain and stress.

    Parameters
    ----------
    u_nd : jax.Array, (N, 3)
        Element fluctuation.
    x_nd : jax.Array, (N, 2)
        Element node coordinates.
    C_ss : jax.Array, (6, 6)
        Element stiffness.
    eb_h : jax.Array, (4,)
        Macro strain.
    dphi_dxi_qnp, phi_qn, W_q : jax.Array
        Basis tables.

    Returns
    -------
    tuple of jax.Array
        R (3N,), F (4,), K_T (3N, 3N), K_we (3N, 4), K_ee (4, 4), E (Q, 6), S (Q, 6).
    """
    _, dy_qn, dz_qn, det_J_q, _ = _grad_rows(x_nd, dphi_dxi_qnp)
    y_qi = jnp.einsum("qn,nd->qd", phi_qn, x_nd)
    y_qi = jnp.stack([jnp.zeros_like(y_qi[:, 0]), y_qi[:, 0], y_qi[:, 1]], axis=-1)
    res = partial(_beam_residual, phi_qn=phi_qn, d2_qn=dy_qn, d3_qn=dz_qn, y_qi=y_qi, C_ss=C_ss, dV_q=det_J_q * W_q)
    u_n = u_nd.ravel()
    R, F, E, S = res(u_n, eb_h)
    (K_T, K_we), (_, K_ee) = jax.jacfwd(lambda a, b: res(a, b)[:2], argnums=(0, 1))(u_n, eb_h)
    return R, F, K_T, K_we, K_ee, E, S


@partial(jax.jit, static_argnames=("n_unique",))
def state_system(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, periodic_cells, w, eb, n_unique):
    """Residual, tangents and resultants of one element batch at the state (w, eb).

    Parameters
    ----------
    x_end : jax.Array, (E, N, 2)
        Element node coordinates.
    dphi_dxi_qnp, phi_qn, W_q : jax.Array
        Basis tables.
    C_ess : jax.Array, (E, 6, 6)
        Element stiffness.
    periodic_cells : jax.Array, (E, N)
        Element nodes after the periodic renumbering.
    w : jax.Array, (n,)
        Fluctuation.
    eb : jax.Array, (4,)
        Macro strain.
    n_unique : int
        Fluctuation size n.

    Returns
    -------
    tuple of jax.Array
        R (n,) residual, K_we (n, 4), K_ee (4, 4), F (4,) macro resultants, K_T (E, 3N, 3N) element tangents,
        E (E, Q, 6) and S (E, Q, 6).
    """
    n_e, n_n = int(x_end.shape[0]), int(x_end.shape[1])

    def one(args):
        return _element(args[0], args[1], args[2], eb, dphi_dxi_qnp, phi_qn, W_q)

    u_end = transform_global_unraveled_to_element_node(periodic_cells, w, U=3)
    chunk = max(1, int(slab_budget() / (int(W_q.shape[0]) * (n_n * 3) ** 2 * 8 * 4)))
    R_e, F_e, K_T, K_we, K_ee, E_q, S_q = _slab_map(jax.vmap(one), (u_end, x_end, C_ess), n_e, chunk)
    R = _scatter(R_e.reshape(n_e, 1, n_n, 3), periodic_cells, n_unique)[:, 0]
    K_we = _scatter(jnp.transpose(K_we.reshape(n_e, n_n, 3, H), (0, 3, 1, 2)), periodic_cells, n_unique)
    return R, K_we, jnp.sum(K_ee, 0), jnp.sum(F_e, 0), K_T, E_q, S_q


# ---- setup, state and the Newton loop

def nonlinear_setup(sg):
    """Mesh batches, periodic renumbering and Lagrange rows of a 2-D cross-section SG, as sg_homo.homo_solid.

    Parameters
    ----------
    sg : SG
        SG, 2-D cross-section.

    Returns
    -------
    dict
        batches : list of dict, element batches with periodic_cells and C added.
        n : int, fluctuation size.
        C : ndarray (n, 4), Lagrange rows.
        omega : float, SG measure.

    Raises
    ------
    InputError
        When the SG is not 2-D.
    """
    if int(sg.dim) != 2:
        raise InputError("the nonlinear beam is the classical beam on a 2-D cross-section SG, the SG is %s-D"
                         % sg.dim)
    C_ess = material_arrays(sg, 1)[0]
    points = np.array(sg.nodes, float)[:, :2]
    batches = build_batches(sg.cells, points, 2)
    periodic_cells, dof_map, n_dof, _, _ = periodic_remap(points, [np.asarray(b["cells"], np.int64) for b in batches],
                                                          1)
    for b, cells_en in zip(batches, periodic_cells):
        b["periodic_cells"] = jnp.asarray(cells_en)
        b["C"] = C_ess[jnp.asarray(b["idx"])]
    C_rows = sum(rigid_body_rows(points, dof_map, b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"],
                                 b["periodic_cells"])[1] for b in batches)
    return dict(batches=batches, n=n_dof, C=C_rows, omega=sg_measure(points, macro_axes(1, 2)))


def assemble_state(setup, w, eb):
    """Residual, tangents and resultants of the whole SG at the state (w, eb).

    Parameters
    ----------
    setup : dict
        Result of nonlinear_setup.
    w : ndarray, (n,)
        Fluctuation.
    eb : ndarray, (4,)
        Macro strain.

    Returns
    -------
    R : ndarray, (n,)
        Residual.
    K_we : ndarray, (n, 4)
        Fluctuation-strain tangent.
    K_ee : ndarray, (4, 4)
        Strain-strain tangent.
    F : ndarray, (4,)
        Macro resultants.
    J : list of tuple
        (K_T (E, 3N, 3N), periodic_cells (E, N)) per batch.
    state : list of dict
        {"E": (E, Q, 6), "S": (E, Q, 6)} per batch.
    """
    R, K_we, K_ee, F, J, state = 0.0, 0.0, 0.0, 0.0, [], []
    w, eb = jnp.asarray(w, float), jnp.asarray(eb, float)
    for b in setup["batches"]:
        o = state_system(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"], b["C"], b["periodic_cells"], w, eb,
                         n_unique=setup["n"])
        R, K_we, K_ee, F = R + np.asarray(o[0]), K_we + np.asarray(o[1]), K_ee + np.asarray(o[2]), F + np.asarray(o[3])
        J.append((o[4], b["periodic_cells"]))
        state.append({"E": o[5], "S": o[6]})
    return R, K_we, K_ee, F, J, state


def homo_nonlinear(sg, eps_bar, n_steps=N_STEPS, tol=TOL, max_iter=MAX_ITER, solver="auto", lin=None):
    """Newton-Raphson on the fluctuation of the classical beam at a macro strain, in load steps.

    Parameters
    ----------
    sg : SG
        SG, 2-D cross-section.
    eps_bar : array_like, (4,)
        Macro strain eps11 k1 k2 k3.
    n_steps : int
        Load steps.
    tol : float
        Newton stop on the relative residual.
    max_iter : int
        Newton iterations per step.
    solver : str
        Linear solver of sg_solvers.
    lin : dict or None
        Linear law of homo_solid with const_law and V0, None solves it.

    Returns
    -------
    dict
        eps_bar (4,), F (4,) macro resultants, C_T (4, 4) tangent law at the last converged state, F_lin (4,) and
        C_lin (4, 4) of the linear law, w (n,) fluctuation, V (n, 4) dw/d(eps_bar), state (list of dict per batch,
        "E" Green-Lagrange strain (E, Q, 6), "S" second Piola-Kirchhoff stress (E, Q, 6), or None), steps
        (list of dict eps_bar, F, C_T), history (list of (step, iteration, relative residual)), converged (bool).

    Raises
    ------
    InputError
        When eps_bar does not have 4 entries.
    """
    lin = homo_solid(sg, 1, 0, solver) if lin is None else lin
    setup = nonlinear_setup(sg)
    C_rows, omega = setup["C"], setup["omega"]
    eps_bar = np.asarray(eps_bar, float).ravel()
    if eps_bar.size != H:
        raise InputError("the classical beam strain has 4 entries [eps11 k1 k2 k3], the yaml gives %d" % eps_bar.size)
    CtC_inv = np.linalg.inv(C_rows.T @ C_rows)
    w, V, eb_prev = np.zeros(setup["n"]), np.asarray(lin["V0"], float), np.zeros(H)
    history, steps, converged, done = [], [], True, None
    for k in range(1, max(1, int(n_steps)) + 1):
        eb = eps_bar * k / max(1, int(n_steps))
        w = w + V @ (eb - eb_prev)                      # tangent predictor, step 1: V0 of homo_solid
        ok = False
        for it in range(int(max_iter) + 1):
            R, K_we, K_ee, F, J, state = assemble_state(setup, w, eb)
            r_free = R - C_rows @ (CtC_inv @ (C_rows.T @ R))    # the Lagrange rows carry C lam, the rest is equilibrium
            if it == 0:
                ref = float(np.linalg.norm(K_we @ (eb - eb_prev)))
            rel = float(np.linalg.norm(r_free)) / ref if ref else float(np.linalg.norm(r_free))
            history.append((k, it, rel))
            if rel <= tol:
                ok = True
                break
            if it == int(max_iter):
                break
            w = w + make_solver(solver, J_euu=J, n_unique=setup["n"], C=C_rows)(-R)
        if not ok:
            converged = False
            break
        V = make_solver(solver, J_euu=J, n_unique=setup["n"], C=C_rows)(-K_we)
        C_T = np.asarray(classical(K_ee, K_we, V, omega))
        steps.append(dict(eps_bar=eb, F=F / omega, C_T=C_T))
        done = state                                    # committed at a converged step only (femx)
        eb_prev = eb
    C_lin = np.asarray(lin["const_law"], float)
    last = steps[-1] if steps else dict(F=None, C_T=None)
    return dict(eps_bar=eps_bar, F=last["F"], C_T=last["C_T"], F_lin=C_lin @ eps_bar, C_lin=C_lin, w=w, V=V,
                state=done, steps=steps, history=history, converged=converged)
