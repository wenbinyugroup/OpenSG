"""sg_nonlinear.py -- geometric nonlinearity of the classical beam on a 2-D cross-section SG meshed with solid elements:
Newton-Raphson on the fluctuation at a given macro strain, in load steps.  Green-Lagrange strain, S = C E.

yaml_path:      SG input, msg: solid, n_model: 1, refined: 0, with a block "nonlinear:" (strain, steps, tol, max_iter)
sg:             SG dict of sg_utilities.read_sg, 2-D cross-section (dict)
eps_bar:        macro strain [eps11 k1 k2 k3] (4,)
n_steps:        load steps, the strain grows in equal parts (int)
tol:            Newton stop, 2-norm of the equilibrium residual over the 2-norm of the load of the step (float)
max_iter:       Newton iterations allowed per step (int)
solver:         linear solver of sg_solvers for every Newton step and the tangent law (str)
homo:           msg_homo result of the same yaml, None reads <base>.npz (dict)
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
    """In:  yaml_path, homo (msg_homo result of this yaml, None reads <base>.npz when it matches the yaml, else
         homo_nonlinear runs homo_solid)
    Out: dict of homo_nonlinear for the strain and steps of the yaml block nonlinear"""
    sg = read_sg(yaml_path)
    hdr = sg["header"]
    if sg["msg"] != "solid" or hdr.get("n_model") != 1 or hdr.get("refined") != 0 or int(sg["dim"]) != 2:
        raise ValueError("the nonlinear route is the classical beam on a 2-D cross-section SG meshed with solid "
                         "elements: msg: solid, n_model: 1, refined: 0, the yaml gives msg %r, n_model %r, refined %r, "
                         "a %s-D SG" % (sg["msg"], hdr.get("n_model"), hdr.get("refined"), sg["dim"]))
    blk = nonlinear_block(yaml_path)
    if blk is None or "strain" not in blk:
        raise ValueError("the yaml needs a block nonlinear: with strain: [eps11, k1, k2, k3] (the macro strain)")
    if homo is None:
        from opensg.sg_main import load_homo
        homo = load_homo(yaml_path)
    return homo_nonlinear(sg, blk["strain"], int(blk.get("steps", N_STEPS)), float(blk.get("tol", TOL)),
                          int(blk.get("max_iter", MAX_ITER)), str(hdr.get("solver", "auto")).strip(), homo)


def nonlinear_block(yaml_path):
    """In:  yaml_path.  Out: the top-level block nonlinear: of the file as a dict, None when there is none
    (the block alone is parsed, the mesh is not read twice)."""
    import yaml
    lines, on = [], False
    with open(yaml_path) as f:
        for line in f:
            if line.startswith("nonlinear:"):
                on = True
            elif on and line.strip() and not line[0].isspace() and not line.lstrip().startswith("#"):
                break
            if on:
                lines.append(line)
    return yaml.safe_load("".join(lines))["nonlinear"] if lines else None


# ---- the element

def _beam_residual(uh_flat, ue_flat, phi_qn, d2, d3, y_q, C_ss, dV_q):
    """Classical beam on a 2-D cross-section SG, ported from the geo_non worktree (feature/geo-non-beam,
    sg_assembly.assemble_system_matrices, block geo_non): p = y + w,
    f1 = (1 + eps11) e1 + kappa x p, f2 = e2 + w,2, f3 = e3 + w,3,
    E = [(f1.f1 - 1)/2, (f2.f2 - 1)/2, (f3.f3 - 1)/2, f2.f3, f1.f3, f1.f2], dE = Gamma_h dw + Gamma_eps d(eps_bar).
    Out: R (3N,) = int Gamma_h^T S dA, F (4,) = int Gamma_eps^T S dA, E (Q, 6), S (Q, 6)."""
    e1, e2, e3 = _EYE
    Q, N = phi_qn.shape
    uh = uh_flat.reshape(N, 3)
    kappa = ue_flat[1:4]
    p_q = y_q + jnp.einsum("qn,ni->qi", phi_qn, uh)
    f1 = (1.0 + ue_flat[0]) * e1 + jnp.cross(kappa, p_q)
    f2 = e2 + jnp.einsum("qn,ni->qi", d2, uh)
    f3 = e3 + jnp.einsum("qn,ni->qi", d3, uh)

    def nf(a_qn, f_qc):
        return a_qn[:, :, None] * f_qc[:, None, :]

    Gh = jnp.stack([nf(phi_qn, jnp.cross(f1, kappa)), nf(d2, f2), nf(d3, f3), nf(d2, f3) + nf(d3, f2),
                    nf(phi_qn, jnp.cross(f3, kappa)) + nf(d3, f1),
                    nf(phi_qn, jnp.cross(f2, kappa)) + nf(d2, f1)], axis=1).reshape(Q, 6, N * 3)
    D1 = jnp.stack([jnp.broadcast_to(e1, p_q.shape), jnp.cross(e1, p_q), jnp.cross(e2, p_q), jnp.cross(e3, p_q)],
                   axis=-1)
    zeros = jnp.zeros((Q, 4), dtype=p_q.dtype)
    Ge_nl = jnp.stack([jnp.einsum("qc,qch->qh", f1, D1), zeros, zeros, zeros, jnp.einsum("qc,qch->qh", f3, D1),
                       jnp.einsum("qc,qch->qh", f2, D1)], axis=1)

    def dot(a, b):
        return jnp.sum(a * b, axis=-1)

    E_q = jnp.stack([0.5 * (dot(f1, f1) - 1.0), 0.5 * (dot(f2, f2) - 1.0), 0.5 * (dot(f3, f3) - 1.0), dot(f2, f3),
                     dot(f1, f3), dot(f1, f2)], axis=1)
    S_q = E_q @ C_ss.T
    return (jnp.einsum("qsn,qs,q->n", Gh, S_q, dV_q), jnp.einsum("qsh,qs,q->h", Ge_nl, S_q, dV_q), E_q, S_q)


def _element(u_nd, x_nd, C_ss, eb, dphi_dxi_qnp, phi_qn, W_q):
    """One element at the state (u_nd (N, 3), eb (4,)).
    Out: R (3N,), F (4,), K_T (3N, 3N), K_we (3N, 4), K_ee (4, 4), E (Q, 6), S (Q, 6)."""
    _, dy, dz, det_J_q, _ = _grad_rows(x_nd, dphi_dxi_qnp)
    y_q = jnp.einsum("qn,nd->qd", phi_qn, x_nd)
    y_q = jnp.stack([jnp.zeros_like(y_q[:, 0]), y_q[:, 0], y_q[:, 1]], axis=-1)
    res = partial(_beam_residual, phi_qn=phi_qn, d2=dy, d3=dz, y_q=y_q, C_ss=C_ss, dV_q=det_J_q * W_q)
    u = u_nd.ravel()
    R, F, E, S = res(u, eb)
    (K_T, K_we), (_, K_ee) = jax.jacfwd(lambda a, b: res(a, b)[:2], argnums=(0, 1))(u, eb)
    return R, F, K_T, K_we, K_ee, E, S


@partial(jax.jit, static_argnames=("n_unique",))
def state_system(x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, periodic_cells, w, eb, n_unique):
    """In:  one element batch (x_end, tables, C_ess, periodic_cells), the state (w (n,), eb (4,)), n_unique
    Out: R (n,) residual, K_we (n, 4), K_ee (4, 4), F (4,) macro stress resultants, K_T (E, 3N, 3N) element
         tangents, E and S (E, Q, 6)"""
    E_n, N = int(x_end.shape[0]), int(x_end.shape[1])

    def one(t):
        return _element(t[0], t[1], t[2], eb, dphi_dxi_qnp, phi_qn, W_q)

    u_end = transform_global_unraveled_to_element_node(periodic_cells, w, U=3)
    chunk = max(1, int(slab_budget() / (int(W_q.shape[0]) * (N * 3) ** 2 * 8 * 4)))
    R_e, F_e, K_T, K_we, K_ee, E_q, S_q = _slab_map(jax.vmap(one), (u_end, x_end, C_ess), E_n, chunk)
    R = _scatter(R_e.reshape(E_n, 1, N, 3), periodic_cells, n_unique)[:, 0]
    K_we = _scatter(jnp.transpose(K_we.reshape(E_n, N, 3, H), (0, 3, 1, 2)), periodic_cells, n_unique)
    return R, K_we, jnp.sum(K_ee, 0), jnp.sum(F_e, 0), K_T, E_q, S_q


# ---- setup, state and the Newton loop

def nonlinear_setup(sg):
    """In:  sg (2-D cross-section)
    Out: {batches (with periodic_cells and C), n, C (n, 4) Lagrange rows, omega}, the steps of sg_homo.homo_solid"""
    if int(sg["dim"]) != 2:
        raise ValueError("the nonlinear beam is the classical beam on a 2-D cross-section SG, the SG is %s-D"
                         % sg["dim"])
    C_ess = material_arrays(sg, 1)[0]
    points = np.array(sg["nodes"], float)[:, :2]
    batches = build_batches(sg["cells"], points, 2)
    periodic_cells, dof_map, n, _, _ = periodic_remap(points, [np.asarray(b["cells"], np.int64) for b in batches], 1)
    for b, rc in zip(batches, periodic_cells):
        b["periodic_cells"] = jnp.asarray(rc)
        b["C"] = C_ess[jnp.asarray(b["idx"])]
    C = sum(rigid_body_rows(points, dof_map, b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"],
                            b["periodic_cells"])[1] for b in batches)
    return dict(batches=batches, n=n, C=C, omega=sg_measure(points, macro_axes(1, 2)))


def assemble_state(setup, w, eb):
    """In:  setup of nonlinear_setup, the state w (n,), eb (4,)
    Out: R (n,), K_we (n, 4), K_ee (4, 4), F (4,), J [(K_T, periodic_cells)] per batch, state"""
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
    """In:  sg, eps_bar, n_steps, tol, max_iter, solver, lin (linear law of homo_solid with const_law and V0, None
         solves it)
    Out: {eps_bar, F (4,) macro stress resultants, C_T (4, 4) tangent law at the last converged state, F_lin and
         C_lin of the linear law (homo_solid), w (n,) fluctuation, V (n, 4) dw/d(eps_bar), state, steps
         [{eps_bar, F, C_T}], history [(step, iteration, relative residual)], converged}
         state: femx's format, one dict per element batch {"E": Green-Lagrange strain (E, Q, 6), "S": second
         Piola-Kirchhoff stress (E, Q, 6)}, Voigt 11 22 33 23 13 12, shear strains doubled"""
    lin = homo_solid(sg, 1, 0, solver) if lin is None else lin
    setup = nonlinear_setup(sg)
    C, omega = setup["C"], setup["omega"]
    eps_bar = np.asarray(eps_bar, float).ravel()
    if eps_bar.size != H:
        raise ValueError("the classical beam strain has 4 entries [eps11 k1 k2 k3], the yaml gives %d" % eps_bar.size)
    CtC = np.linalg.inv(C.T @ C)
    w, V, eb_prev = np.zeros(setup["n"]), np.asarray(lin["V0"], float), np.zeros(H)
    history, steps, converged, done = [], [], True, None
    for k in range(1, max(1, int(n_steps)) + 1):
        eb = eps_bar * k / max(1, int(n_steps))
        w = w + V @ (eb - eb_prev)                      # tangent predictor, step 1: V0 of homo_solid
        ok = False
        for it in range(int(max_iter) + 1):
            R, K_we, K_ee, F, J, state = assemble_state(setup, w, eb)
            r = R - C @ (CtC @ (C.T @ R))               # the Lagrange rows carry C lam, the rest is equilibrium
            if it == 0:
                ref = float(np.linalg.norm(K_we @ (eb - eb_prev)))
            rel = float(np.linalg.norm(r)) / ref if ref else float(np.linalg.norm(r))
            history.append((k, it, rel))
            if rel <= tol:
                ok = True
                break
            if it == int(max_iter):
                break
            w = w + make_solver(solver, J_euu=J, n_unique=setup["n"], C=C)(-R)
        if not ok:
            converged = False
            break
        V = make_solver(solver, J_euu=J, n_unique=setup["n"], C=C)(-K_we)
        C_T = np.asarray(classical(K_ee, K_we, V, omega))
        steps.append(dict(eps_bar=eb, F=F / omega, C_T=C_T))
        done = state                                    # committed at a converged step only (femx)
        eb_prev = eb
    C_lin = np.asarray(lin["const_law"], float)
    last = steps[-1] if steps else dict(F=None, C_T=None)
    return dict(eps_bar=eps_bar, F=last["F"], C_T=last["C_T"], F_lin=C_lin @ eps_bar, C_lin=C_lin, w=w, V=V,
                state=done, steps=steps, history=history, converged=converged)
