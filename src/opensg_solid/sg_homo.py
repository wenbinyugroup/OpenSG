"""sg_homo.py -- homogenization drivers of the general SG engine: the
SSDM periodic-CG pipeline (n_model 2/3 and the shared EB 4-mode beam
masks), the Beam_solid Timoshenko/KKT beam path (n_model 1), and the
public plate_homo_2d.  Element kernels / assembly / solvers live in
sg_assembly.py, materials in sg_materials.py, input in sg_mesh.py,
recovery in sg_dehom.py.  The beam KKT path needs n_sg >= 2 (the shared
EB kernels still cover the 1-D-SG beam via
full_homogenization_pipeline).  A 3-D beam SG (n_model 1, n_sg 3) is
periodic along mesh z on the solid segment route's axes (sg_segment THE
CONTRACT): its nodes enter the KKT path permuted to (x1, x2, x3) =
(mesh z, mesh x, mesh y), its end faces must pair node for node
(check_periodic_beam_ends) and its mass is the segment route's volume
integral per unit length (periodic_beam_mass).

Voigt/order conventions: 3-D strain/stress order is the SwiftComp
(xx, yy, zz, yz, xz, xy) with y3 = the plate thickness direction being
the LAST SG coordinate; the plate law rows are
[N11 N22 N12 M11 M22 M12], the beam law rows
[eps11 gam12 gam13 kappa1 kappa2 kappa3] (Timoshenko).

# ----------------------------------------------------------------------------
# ALL VARIABLES USED IN THIS MODULE  (axis suffixes: e element, n elem-node,
# q quad point, d spatial dim, p parametric dim, H macro mode)
# ----------------------------------------------------------------------------
# inputs
#   sc_path, workdir    the .sc/.yaml input; where <base>.yaml/.msh/.png go
#   material_param      (n_mat, 9) engineering override or None
#   angles              (n_mat,) deg per material or None
#   n_model             1 beam (Timo/KKT), 2 plate, 3 solid
#   elem_rotation       (E, 9) per-element DCs or None (every model)
# working (both paths)
#   sc, n_sg, base      parsed SG dict, its dimension, the output basename
#   points              (V, d) nodes;  cells (E, N);  cell_domain_ids (E,)
#   fe_type, xi_qp, W_q, phi_qn, dphi_dxi_qnp   basis/quadrature (basix)
#   x_end               (E, N, d);  V = #nodes
#   periodic_cells_en   (E, N) master connectivity;  dof_map_np (V*3,)
# working (SSDM paths, n_model 2/3)
#   solver              "direct" (csr + pardiso, default) | "cg" (SSDM)
#                       | "amg" (iter 2, sg_amg) | "stream" (iter 3)
#                       | "gamg" (iter 4, sg_gamg -- explicit only)
#                       | "auto" (dof-banded resolve_auto_solver:
#                       direct below / amg above $OPENSG_DIRECT_WALL,
#                       default 1.2M dofs; identical on every machine)
#   shear_refined, plot RM G ladder switch (plate only); mesh-PNG switch
#   fe_hi, phi_hi, dphi_hi, W_hi   degree-2p+2 quadrature (l-blocks)
#   lad                 plate_shear_ladder dict -> r["G_msg"]/["ABDG"]/
#                       ["A6_ladder"]/["X_shear"]/["Ustar_rel"]
#   D_hh..D_l2e, w_dof, kernel, Hpsi, KKT, scl   ladder assembly (csr)
#   D1bar, D2bar, V11, V12, H11/H12/H22, S1, S2  the first-order ladder
#   _D1_SG, _D2_SG, blocks/units/Amat/X/G        the U* LS reduction
#   C_m, C_ess          (n_mat, 6, 6) / (E, 6, 6) stiffness tables
#   unique_dofs, n_unique   the solve size (#dofs);  u_0_g_full zero seed
#   Dhe, J_euu, inv_blocks, A_op/M_op/cheb_M   CG pipeline internals
#   dof_map, rows/cols/data, keep, A_csr, RHS  _homo_direct assembly
#   V0_matrix           (n_unique, H) fluctuations;  D1, D_bar (H, H)
# working (beam KKT path, n_model 1)
#   reduced_cells, num_unique, x_unique, N_primal   compressed periodics
#   C_asm, C_stress     (E, 6, 6) assembly stiffness (frame applied; the
#                       beam D route's sigma = C_asm Gamma) / pre-frame
#                       stiffness (kept in r, unused by the D route)
#   Dhh..Dle, Dee, omega, dehomo_data   sg_assembly.assemble_system_matrices
#   Psi, Dc             (N_primal, 4) rigid-body ops
#   RHS_V0, V0, D1_V0, A_augmented      the KKT V0 solve
#   C_eb                (4, 4) EB stiffness = (Dee + D1_V0)/omega
#   bb, DhlV0, DhlTV0Dle, V0DllV0       l-chain RHS pieces (Eq. 100)
#   R_aug, V_aug, V1s_raw, V1s          the second KKT solve (Eq. 85)
#   B_tim, C_tim, Q_base/Q_tim, Ginv/G_tim, Y_tim, A_tim
#                       the Timoshenko reduction blocks
#   er                  (E, 9) elem_rotation (identity tile when None)
# working (periodic 3-D beam SG, n_model 1, n_sg 3, no aperiodic)
#   BEAM_SG3D_AXES      the axes text: mesh z = x1 (beam axis), x2 = mesh x,
#                       x3 = mesh y (sg_segment THE CONTRACT)
#   PERIODIC_ATOL       1e-6, the absolute periodic tolerance (fe_jax)
#   period / L          the z span = omega, the length of one period
#   a, b, gap_ab/gap_ba (n, 2) end-face (x, y) at z_min / z_max and the
#                       nearest-partner gaps of check_periodic_beam_ends
#   points              (V, 3) nodes permuted to the solver order (x1, x2,
#                       x3) = (mesh z, mesh x, mesh y), periodic_beam_points
#   V0DllV0, DhlV0, DhlTV0Dle   divided by omega for n_sg 3 (per unit
#                       length, as C_eb) before the Timoshenko reduction
#   r["period"], r["beam_axes"]  the period and the axes text
# outputs
#   C_eff               (6, 6) macro law (Timo 6x6 for beam); C_eff_EB (4, 4)
#   C_timo / Deff_srt   (6, 6) [eps11 gam12 gam13 kap1 kap2 kap3]
#   r                   the result dict -- everything sg_dehom needs rides
#                       along (V0/V1s, dehomo_data, C_*, connectivity;
#                       beam: B_tim (4, 4) and refined; every model:
#                       elem_rotation, the resolved frames or None, and
#                       ply_angles {mat id: deg} / ply_angles_as_given,
#                       sg_materials.ply_angles_used)
# ----------------------------------------------------------------------------
"""
import os
from functools import partial
from typing import Any, Dict, Optional, Sequence

import numpy as np

import jax
import jax.numpy as jnp
from scipy.sparse import csr_matrix

from fe_jax.basis_quadrature import (FiniteElementType, ElementFamily,
                                     LagrangeVariant, QuadratureType,
                                     get_quadrature,
                                     eval_basis_and_derivatives)
from fe_jax.setup import (mesh_to_jax,
                          mesh_to_periodic_sparse_assembly_map)

from opensg_solid.sg_assembly import (
    _sparse_direct_solve, apply_block_precond,
    assemble_rhs_and_pinned_csr, assemble_rigid_body_ops,
    assemble_system_matrices,
    calculate_RHS_and_Ke_batch_periodic, cheb_ebe_ops,
    chunked_cg_columns, compress_periodic_cells_jax,
    compute_block_inv_diag, compute_homogenized_constants,
    ebe_jacobian_product_periodic, estimate_max_eigenvalue,
    plate_ladder_element_blocks, solve_fluctuation_field)
from opensg_solid.sg_materials import (build_material_C,
                                       get_heterogeneous_C_matrix,
                                       ply_angles_used)
from opensg_solid.sg_mesh import _cell_basis, load_sg_input, plot_sg_mesh
from opensg_solid import sg_progress


_CHEB_TOL = 1e-6         # the historical cg tolerance of this route
# per-ATTEMPT iteration cap of the verified solve loop below.  jax's own
# 10*n default would grind for hours on a stagnating (indefinite-M)
# solve before the residual check could catch it; a bounded attempt
# followed by an interval-widening restart converges faster than any
# single unbounded run that has the wrong interval.
_CHEB_MAXITER = 10000


@partial(jax.jit, static_argnames=['n_unique', 'n_model', 'n_sg'])
def _cheb_setup(x_end, u_0_g, dphi_dxi_qnp, phi_qn, W_q, C_ess,
                periodic_cells, unique_dofs, n_unique, n_model, n_sg):
    """Everything the cheb EBE CG needs before its first iteration.
    The eigen estimate is HOISTED out of the per-column solve: it never
    reads the column values, so one estimate serves all columns
    bitwise-identically.

    In:  as full_homogenization_pipeline
    Out: Dhe (n_unique, H) rhs; J_euu (E, N*3, N*3) element tangents;
         inv_blocks (nodes, 3, 3) block-Jacobi inverses; eig_max
         scalar."""
    Dhe, J_euu = calculate_RHS_and_Ke_batch_periodic(
        x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, periodic_cells,
        u_0_g[unique_dofs], n_model, n_sg)
    inv_blocks = compute_block_inv_diag(J_euu, periodic_cells, n_unique)
    A_op = jax.tree_util.Partial(
        ebe_jacobian_product_periodic, J_euu, periodic_cells, n_unique)
    M_op = jax.tree_util.Partial(
        apply_block_precond, inv_blocks, n_unique)
    eig_max = estimate_max_eigenvalue(A_op, M_op, -Dhe.T[0])
    return Dhe, J_euu, inv_blocks, eig_max


@partial(jax.jit, static_argnames=['n_model', 'n_sg'])
def _cheb_reduce(V0_matrix, Dhe, x_end, dphi_dxi_qnp, phi_qn, W_q,
                 C_ess, n_model, n_sg):
    """In:  V0_matrix (n_unique, H) solved columns; Dhe (n_unique, H);
         the quadrature tables and C_ess; n_model/n_sg static
    Out: C_eff (H, H); omega float SG measure."""
    D1 = jnp.einsum('ni,nj->ij', V0_matrix, Dhe)
    D_bar, omega = compute_homogenized_constants(
        x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, n_model, n_sg)
    return (D_bar + D1) / omega, omega


def full_homogenization_pipeline(
    x_end, u_0_g, dphi_dxi_qnp, phi_qn, W_q, C_ess,
    periodic_cells, unique_dofs, n_unique, n_model, n_sg, tcase=None
):
    """SSDM Chebyshev-preconditioned CG homogenization: solve the periodic
    fluctuation columns and reduce to the effective macro law (selectable
    as solver="cg").  Three stages instead of one jit -- setup, the
    column solve, the reduction -- because the solve must be able to
    return to the host between blocks for the sg_progress bar.  The
    solve is sg_assembly.chunked_cg_columns, whose carry IS
    jax.scipy.sparse.linalg.cg's; dark it makes ONE full-maxiter call,
    the same single-shot loop this route always ran.

    In:  x_end (E, N, d) element node coords; u_0_g (V*3,) zero seed;
         dphi_dxi_qnp/phi_qn/W_q quadrature basis derivatives, values,
         weights; C_ess (E, 6, 6) per-element stiffness; periodic_cells
         (E, N) master connectivity; unique_dofs (n_unique,) global dof
         ids; n_unique int solve size; n_model 1 beam / 2 plate /
         3 solid; n_sg SG dimension, tcase dict {Dha (n_unique,),
         Dea (6,)} of the temperature load case or None
    Out: C_eff (H, H) effective stiffness; V0_matrix (n_unique, H)
         fluctuation columns; omega float SG measure.  With tcase the
         column -Dha is solved with the others and tcase gains "row"
         (6,) = Dea + Dhe^T V7 and "col" (6,) = Dea + V0^T Dha."""
    # this route FUSES assembly and preconditioner setup into one
    # opaque jit, so the bar carries the indeterminate marker across
    # it (never a faked percentage) -- sg_progress
    sg_progress.stage(sg_progress.W_SETUP, "setup")
    sg_progress.busy()
    try:
        Dhe, J_euu, inv_blocks, eig_max = _cheb_setup(
            x_end, u_0_g, dphi_dxi_qnp, phi_qn, W_q, C_ess,
            periodic_cells, unique_dofs, n_unique, n_model, n_sg)
    finally:
        sg_progress.idle()
    sg_progress.stage(sg_progress.solve_window(), "solve", eta=True)
    # all V0 columns solve SIMULTANEOUSLY (vmap: batched matvecs on
    # CPU, parallel on GPU; lax.map was sequential) -- the rows of the
    # (H, n) argument ARE the columns, the historical layout.
    # SOLVE + VERIFY: jax's cg cannot signal failure, so the TRUE
    # relative residual of every column is checked, and a failed solve
    # RESTARTS (a fresh CG is digit-safe: the converged answer does
    # not depend on M) with the remedy matched to the failure
    # signature.  A LARGE residual (stagnation/NaN) means an
    # under-estimated eig_max made the degree-4 Chebyshev
    # preconditioner INDEFINITE (any eigenvalue of M^-1 A above
    # 1.04 x eig_max) -> widen the interval 4x.  A residual that is
    # small but above tol means the interval is fine and CG simply ran
    # out of iterations -> 4x the cap (widening would only slow it).
    B = -Dhe.T
    if tcase is not None:
        # the temperature load case: one more row of B, the same solve
        B = jnp.vstack([B, -jnp.asarray(tcase["Dha"], B.dtype)[None, :]])
    bnorm = jnp.maximum(jnp.linalg.norm(B, axis=1), 1e-300)
    A_op = jax.tree_util.Partial(
        ebe_jacobian_product_periodic, J_euu, periodic_cells, n_unique)
    worst, kcap = float("nan"), _CHEB_MAXITER
    for _attempt in range(4):
        V0T = chunked_cg_columns(
            cheb_ebe_ops, (J_euu, periodic_cells, inv_blocks, eig_max),
            B, n_unique, _CHEB_TOL, maxiter=kcap)
        res = jax.vmap(lambda x, b: jnp.linalg.norm(A_op(x) - b))(V0T, B)
        worst = float(jnp.max(res / bnorm))
        if np.isfinite(worst) and worst <= 10.0 * _CHEB_TOL:
            break
        if not np.isfinite(worst) or worst > 1e-2:
            eig_max = eig_max * 4.0
            what = "interval widened to eig_max %.4g" % float(eig_max)
        else:
            kcap = kcap * 4
            what = "maxiter raised to %d" % kcap
        print(" cg WARNING: worst relres %.2e (tol %.0e) -- %s,"
              " re-solving" % (worst, _CHEB_TOL, what))
    else:
        raise RuntimeError(
            "iter1 cg did not converge (worst relres %.2e, tol %.0e)"
            " after 4 attempts -- run --solver direct or --solver amg"
            " for this SG" % (worst, _CHEB_TOL))
    if tcase is not None:
        H = Dhe.shape[1]
        X, D = np.asarray(V0T).T, np.asarray(Dhe)
        tcase["row"] = tcase["Dea"] + D.T @ X[:, H]
        tcase["col"] = tcase["Dea"] + X[:, :H].T @ tcase["Dha"]
        V0T = V0T[:H]
    V0_matrix = V0T.T
    C_eff, omega = _cheb_reduce(V0_matrix, Dhe, x_end, dphi_dxi_qnp,
                                phi_qn, W_q, C_ess, n_model, n_sg)
    return C_eff, V0_matrix, omega


def _homo_direct(x_end, u_0_g, dphi_dxi_qnp, phi_qn, W_q, C_ess,
                 periodic_cells, unique_dofs, n_unique, n_model, n_sg,
                 bdofs=None, tcase=None):
    """Direct-sparse variant of full_homogenization_pipeline (the
    default): SAME element kernels and the SAME pinned-first-node system
    the EBE operator applies (rows 0:3 -> identity, zero RHS), assembled
    into one csr and factorized once for all columns (pypardiso, scipy
    SuperLU fallback).  Digit-safe swap: C_eff is stationary in V0, so
    solver error enters second order.
    bdofs (aperiodic mode): global DOFs pinned to ZERO fluctuation
    (w = 0 Dirichlet on the boundary nodes) INSTEAD of the first-node
    pin -- the connectivity is then the raw mesh, not the periodic map.

    In:  x_end (E, N, d) element node coords; u_0_g (V*3,) zero seed;
         dphi_dxi_qnp/phi_qn/W_q quadrature basis tables; C_ess
         (E, 6, 6) per-element stiffness; periodic_cells (E, N)
         connectivity; unique_dofs (n_unique,) global dof ids; n_unique
         int solve size; n_model 1 beam / 2 plate / 3 solid; n_sg SG
         dimension; bdofs (n_b,) int global DOFs or None (periodic),
         tcase dict {Dha (n_unique,), Dea (6,)} of the temperature load
         case or None
    Out: C_eff (H, H) effective stiffness; V0_matrix (n_unique, H)
         fluctuation columns; omega float SG measure.  With tcase the
         column -Dha is solved on the same factorization and tcase gains
         "row" (6,) = Dea + Dhe^T V7 and "col" (6,) = Dea + V0^T Dha."""
    # slab-streamed assembly by default (OPENSG_ASSEMBLY=device for the
    # historical all-device program) -- live memory stays slab-bounded
    Dhe, A_csr, pin = assemble_rhs_and_pinned_csr(
        x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, periodic_cells,
        u_0_g[unique_dofs], n_model, n_sg, n_unique, bdofs=bdofs)
    RHS = -np.asarray(Dhe)              # rows 0:3 already zeroed
    if tcase is not None:
        # the temperature load case: the seventh right-hand side
        RHS = np.hstack([RHS, -np.asarray(tcase["Dha"], float)[:, None]])
    if bdofs is not None:
        RHS[pin] = 0.0                  # w = 0 on the boundary nodes
    X = _sparse_direct_solve(A_csr, RHS, sym=True)
    if tcase is not None:
        H = np.asarray(Dhe).shape[1]
        tcase["row"] = tcase["Dea"] + np.asarray(Dhe).T @ X[:, H]
        tcase["col"] = tcase["Dea"] + X[:, :H].T @ tcase["Dha"]
        X = X[:, :H]
    V0_matrix = jnp.asarray(X)
    D1 = jnp.einsum('ni,nj->ij', V0_matrix, Dhe)
    D_bar, omega = compute_homogenized_constants(
        x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess, n_model, n_sg)
    C_eff = (D_bar + D1) / omega
    return C_eff, V0_matrix, omega


# ---------------- RM shear-refined plate law (from rm_plate_1D.msg_rm_plate)
# D_1, D_2 (Yu Eq. 51) selectors and the U* LS cutoff -- identical to
# msg_rm_plate (_LS_RCOND imported so the two stay in lockstep).
from opensg_solid.rm_plate_1D.msg_rm_plate import _LS_RCOND

_D1_SG = np.zeros((6, 2)); _D1_SG[3, 0] = 1.0; _D1_SG[5, 1] = 1.0
_D2_SG = np.zeros((6, 2)); _D2_SG[4, 1] = 1.0; _D2_SG[5, 0] = 1.0


def print_ustar(Ustar_rel):
    """The U* residual on screen -- ONE wording, every RM backend.

    U* is Yu's OWN accuracy criterion for a Reissner-like model: the
    theory is exact only as the residual is driven to zero, so an RM
    run prints it next to its law instead of only returning it.  It
    was silent until 2026-08-31 (the rho=0.3 TPMS lattice was then
    found sitting at 0.155), and silent on the STREAMED backend until
    2026-09-03 -- exactly the biggest SGs, where the question matters
    most.  Both ladders call this, so the line cannot drift apart.

    In:  Ustar_rel float -- the relative U* least-squares residual
    Out: None (prints one line)."""
    print(" U* residual: %.4f  (Reissner-like reduction; the model is"
          " exact only as this -> 0)%s"
          % (Ustar_rel, "" if Ustar_rel < 0.02 else
             "  <- LARGE: an RM plate model is marginal for this SG"))


def _rm_ls_reduction(A6, H11, H12, H22, S1, S2):
    """Yu Eqs. (57)-(61): the U* least squares -> X (2x2 shear
    compliance), G = X^-1.  144 raveled equations (78 unique entries,
    off-diagonals counted twice = the Frobenius weighting) in 27
    unknowns (X(3) + Yu's 24 in-plane relaxation constants).  NumPy port of the reduction
    inside msg_rm_plate._bucket.single (same column equilibration,
    truncated-SVD minimum-norm solve, SPD gate); it consumes only
    assembled quantities, so it is SG-dimension-agnostic.

    In:  A6 (6, 6) plate law; H11/H12/H22 (6, 6) second-order energy
         blocks; S1/S2 (2, 6) constraint couplings
    Out: G (2, 2) shear stiffness (inv(X)); X (2, 2) shear compliance;
         ev_min float min eigenvalue of X (SPD gate); Ustar_rel float
         relative LS residual; c1, c2 (2, 6) the kernel-translation
         constants of the LS solution -- the V1bar tilt columns of the
         Eq. 63 recovery (msg_rm_plate Eq. 58)."""
    H11 = 0.5 * (H11 + H11.T)
    H22 = 0.5 * (H22 + H22.T)
    H_tt = np.block([[H11, H12], [H12.T, H22]])
    AD1 = A6 @ _D1_SG
    AD2 = A6 @ _D2_SG
    # WEIGHTING IS PART OF THE FORMULATION, NOT A UNIT BUG.  The 144
    # raveled equations are weighted EQUALLY (Frobenius), and it is
    # tempting to call that dimensionally inconsistent -- the entries do
    # mix membrane N/m, coupling N and bending N m.  It was tried on
    # 2026-08-31: congruence-scaling by the plate compliance,
    # W = diag(A6, A6)^(-1/2), makes the objective dimensionless and
    # moves the isotropic nu=0.3 shear-correction factor from the
    # converged anchor k = 0.880537 to 0.865385 (1.7 % off,
    # test_g_iso_nu03_converged). The equal weighting is what Yu's Eqs.
    # (57)-(61) minimize -- do not "fix" it.

    def blocks(X, c1, c2, with_H=True):
        h11, h12, h22 = (H11, H12, H22) if with_H else (0.0, 0.0, 0.0)
        Bs = h11 + AD1 @ X @ AD1.T + c1.T @ S1 + S1.T @ c1
        Cs = h12 + AD1 @ X @ AD2.T + c1.T @ S2 + S1.T @ c2
        Ds = h22 + AD2 @ X @ AD2.T + c2.T @ S2 + S2.T @ c2
        return np.block([[Bs, Cs], [Cs.T, Ds]])

    # The design columns are the LINEAR part of blocks(), formed WITHOUT
    # H (2026-09-08).  Forming them as blocks(unit) - blocks(0) cancels
    # H (~ L^3..L^5) against c-columns of size |S| (~ L..L^2); that
    # round-off, eps*|H|/|S|, grows with the SG size and lifts the EXACT
    # null direction of the c's (c_a -> c_a + alpha J S_a, J
    # antisymmetric, invisible to the symmetrised objective) above
    # _LS_RCOND -- 9.5e-17 at mm, 4.3e-8 for the same SG x100 -- after
    # which the min-norm solve puts ~1e16 into c1/c2 and ~1 % into X/G.
    b0 = -H_tt.ravel()
    cols = []
    for j in range(27):
        pj = np.zeros(27); pj[j] = 1.0
        Xj = np.array([[pj[0], pj[1]], [pj[1], pj[2]]])
        cols.append(blocks(Xj, pj[3:15].reshape(2, 6),
                           pj[15:27].reshape(2, 6), with_H=False).ravel())
    Amat = np.stack(cols, axis=1)
    cs = np.linalg.norm(Amat, axis=0)
    cs = np.where(cs == 0, 1.0, cs)
    U, sig, Vt = np.linalg.svd(Amat / cs, full_matrices=False)
    ok = sig > _LS_RCOND * sig[0]
    sig_inv = np.where(ok, 1.0 / np.where(ok, sig, 1.0), 0.0)
    sol = (Vt.T @ (sig_inv * (U.T @ b0))) / cs
    X = np.array([[sol[0], sol[1]], [sol[1], sol[2]]])
    c1 = sol[3:15].reshape(2, 6)
    c2 = sol[15:27].reshape(2, 6)
    res = blocks(X, c1, c2)
    Ustar_rel = np.linalg.norm(res) / (np.linalg.norm(H_tt) + 1e-30)
    ev_min = float(np.linalg.eigvalsh(X).min())
    G = np.linalg.inv(X)
    return G, X, ev_min, Ustar_rel, c1, c2


def _detilt_cols_2d(cols, y2_n, wy_n, wA_n=None):
    """The 2-D analog of rm_plate_1D._detilt_inplane: project the TILT
    (thickness-linear content) out of the IN-PLANE components of a
    warping-column block; w3 keeps its tilt.

    This is the L2(dV) projection onto the single mode y3, so both
    moments must be TRUE integrals:

        m1 = int(y3 W dV) = sum_a wy_a W_a       z2 = int(y3^2 dV)

    with wy_a = int(y3 N_a dV), which makes m1 EXACT for any W in the
    FE space.  The lumped product w_a y_a it replaces is not that
    integral, and for a P2 tetrahedron int(N_a dV) is NEGATIVE at the
    four corner nodes, so the lumped form is a badly biased measure --
    it broke the docstring's own contract ("reduces to the 1-D form on
    a uniform through-thickness line") for every element order p >= 2:
    against the validated rm_plate_1D reference on an identical 1-D
    mesh it cost 13.8% on sigma11 at p=2, 5.9% at p=3, 3.4% at p=4,
    while sigma33 stayed bit-identical (the T-chain never sees these
    columns).  Fixed 2026-08-31.

    In:  cols (n_unique, 6); y2_n (n_nodes,) reduced-node thickness
         coordinate; wy_n (n_nodes,) exact int(y3 N_a dV) weights;
         wA_n optional lumped weights -- accepted only so an old
         positional call fails loudly rather than silently rescaling
    Out: (n_unique, 6) detilted copy."""
    if wA_n is not None:
        raise TypeError("_detilt_cols_2d now takes the EXACT first-moment"
                        " weights int(y3 N_a dV) as its third argument;"
                        " the lumped w_a y_a form was removed 2026-08-31")
    W = np.asarray(cols).reshape(-1, 3, 6).copy()
    z2 = float((wy_n * y2_n).sum())
    for comp in (0, 1):
        m1 = (wy_n[:, None] * W[:, comp, :]).sum(axis=0)
        W[:, comp, :] -= np.outer(y2_n, m1 / z2)
    return W.reshape(-1, 6)


def _assert_thickness_axis_free(pts, red_of, n_sg, ftol):
    """Refuse a plate SG whose thickness is not the LAST SG coordinate.

    THE FAILURE THIS CATCHES.  The module convention (see the header) is
    that y3, the plate thickness, is the last SG coordinate: the SG is
    periodic in-plane and FREE through the thickness, so the last axis'
    min/max planes are the two traction-free surfaces the pressure acts
    on.  Nothing in the mesh enforces that.  Hand a mesh with thickness
    along x and the face finder still succeeds -- it locates the x = min
    and x = max planes, which are a PERIODIC PAIR -- and quietly applies
    the pressure to the tiled faces instead of the free ones.  The run
    completes and every downstream gate passes, because a self-cancelling
    load on a periodic pair is a perfectly well-posed right-hand side.

    THE TEST.  A periodic axis is exactly the one whose two extreme
    planes are IDENTIFIED by the periodic reduction: master and slave
    share a reduced dof.  So for each axis count the nodes on its min
    plane whose reduced dof also appears on its max plane.  The in-plane
    axes score ~100 %, the thickness axis ~0.  The thickness axis is the
    argmin, and it must be the last one.

    In:  pts (V, n_sg) SG coordinates; red_of (V,) int reduced-node
         index per node (-1 where unused); n_sg int; ftol float on-plane
         tolerance
    Out: None; raises SystemExit naming the axis that should be last.

    Skipped for n_sg < 2 (a 1-D SG has one axis and it is the thickness)
    and whenever the periodic map is degenerate, so this can only ever
    reject a mesh it positively identifies as wrong."""
    if n_sg < 2:
        return
    frac = []
    for a in range(n_sg):
        c = pts[:, a]
        lo = np.abs(c - c.min()) < ftol
        hi = np.abs(c - c.max()) < ftol
        rl, rh = red_of[lo], red_of[hi]
        rl, rh = rl[rl >= 0], rh[rh >= 0]
        if not len(rl) or not len(rh):
            return
        frac.append(np.isin(rl, rh).mean())
    frac = np.asarray(frac)
    free = int(np.argmin(frac))
    if free == n_sg - 1:
        return
    if frac[n_sg - 1] - frac[free] < 0.5:
        return                      # not a clear-cut call; stay silent
    raise SystemExit(
        "plate SG thickness axis looks like axis %d, not the last (axis"
        " %d).\n  periodic-pairing fraction per axis: %s\n  a PERIODIC"
        " axis pairs its two extreme planes (fraction ~1); the FREE"
        " thickness axis does not (~0).\n  This build takes y3 = the"
        " LAST SG coordinate as the thickness, so the pressure would be"
        " applied to a periodic face pair and silently cancel."
        "  Permute the mesh coordinates so axis %d is last."
        % (free, n_sg - 1,
           np.array2string(frac, precision=3), free))


def _quad_facet_load(pts, fc, fh):
    """Consistent nodal load of a UNIT pressure on one flat QUAD facet,
    bilinear (4), serendipity (8) or Lagrange (9).

    ORDER IS RECOVERED GEOMETRICALLY, never from a face table: the four
    corners are sorted by angle about the facet centroid, then each
    higher-order node is matched to the corner pair whose midpoint it is
    nearest (and, for 9 nodes, the leftover one is the centre).  So gmsh,
    basix and Abaqus face numbering all land on the same rule.

    In:  pts (V, 3) SG coordinates; fc (4,) int the facet's corner node
         ids; fh (0 | 4 | 5,) int its higher-order node ids
    Out: (nid (n,) int, wgt (n,) float) with sum(wgt) == the facet area.

    Raises when the weights do not sum to the facet area to 1e-9
    relative -- the one check that catches a mis-ordered facet."""
    pc = pts[fc][:, :2]
    c = pc.mean(axis=0)
    k = np.argsort(np.arctan2(pc[:, 1] - c[1], pc[:, 0] - c[0]))
    fc, pc = np.asarray(fc)[k], pc[k]
    nodes, xy = list(fc), list(pc)
    sn = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    if len(fh):
        ph = pts[fh][:, :2]
        mids = 0.5 * (pc + np.roll(pc, -1, axis=0))     # edges 01 12 23 30
        used = np.zeros(len(fh), bool)
        for m in mids:
            j = int(np.argmin(np.where(used, np.inf,
                                       np.linalg.norm(ph - m, axis=1))))
            used[j] = True
            nodes.append(fh[j]); xy.append(ph[j])
        if len(fh) == 5:
            j = int(np.argmin(np.where(used, np.inf,
                                       np.linalg.norm(ph - c, axis=1))))
            nodes.append(fh[j]); xy.append(ph[j])
        elif used.sum() != len(fh):
            raise ValueError("quad facet has %d higher-order nodes,"
                             " expected 4 or 5" % len(fh))
    P = np.asarray(xy, float)
    n = len(nodes)
    mid = np.array([[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])

    def shape(xi, eta):
        """Value and (dxi, deta) derivatives of the facet basis.

        In:  xi, eta float in [-1, 1].  Out: (N (n,), dN (n, 2))."""
        s, t = sn[:, 0], sn[:, 1]
        if n == 4:
            Nc = 0.25 * (1 + s * xi) * (1 + t * eta)
            d = 0.25 * np.column_stack([s * (1 + t * eta),
                                        t * (1 + s * xi)])
            return Nc, d
        if n == 8:                                   # serendipity
            Nc = 0.25 * (1 + s * xi) * (1 + t * eta) \
                * (s * xi + t * eta - 1.0)
            dc = 0.25 * np.column_stack([
                s * (1 + t * eta) * (2 * s * xi + t * eta),
                t * (1 + s * xi) * (s * xi + 2 * t * eta)])
            a, b = mid[:, 0], mid[:, 1]
            vert = np.abs(a) < 0.5                    # xi-varying edges
            Nm = np.where(vert,
                          0.5 * (1 - xi ** 2) * (1 + b * eta),
                          0.5 * (1 - eta ** 2) * (1 + a * xi))
            dm = np.column_stack([
                np.where(vert, -xi * (1 + b * eta),
                         0.5 * a * (1 - eta ** 2)),
                np.where(vert, 0.5 * b * (1 - xi ** 2),
                         -eta * (1 + a * xi))])
            return np.concatenate([Nc, Nm]), np.vstack([dc, dm])
        # 9-node Lagrange: tensor product of 1-D quadratic bases
        def L(u, u0):
            """1-D quadratic Lagrange basis on [-1, 1], nodes -1, 0, +1.

            In:  u float; u0 float the node (-1, 0 or +1)
            Out: (value, d/du)."""
            if u0 == 0.0:
                return 1.0 - u * u, -2.0 * u
            return 0.5 * u * (u + u0), u + 0.5 * u0
        uv = np.vstack([sn, mid, [[0.0, 0.0]]])
        Nc, d = np.zeros(9), np.zeros((9, 2))
        for i, (a, b) in enumerate(uv):
            fa, ga = L(xi, a)
            fb, gb = L(eta, b)
            Nc[i] = fa * fb
            d[i] = (ga * fb, fa * gb)
        return Nc, d

    g = np.sqrt(3.0 / 5.0)
    if n == 4:
        pt, wt = np.array([-1 / np.sqrt(3), 1 / np.sqrt(3)]), np.ones(2)
    else:
        pt = np.array([-g, 0.0, g])
        wt = np.array([5.0, 8.0, 5.0]) / 9.0
    w = np.zeros(n)
    for i, xi in enumerate(pt):
        for j, eta in enumerate(pt):
            Nq, dN = shape(xi, eta)
            w += wt[i] * wt[j] * Nq * abs(np.linalg.det(dN.T @ P))
    # shoelace over the four corners, which are P[:4] in cyclic order
    # (np.cross no longer takes 2-D vectors in numpy 2)
    Q = P[:4]
    A = 0.5 * abs(float(np.dot(Q[:, 0], np.roll(Q[:, 1], -1))
                        - np.dot(np.roll(Q[:, 0], -1), Q[:, 1])))
    if abs(w.sum() - A) > 1e-9 * max(A, 1e-30):
        raise ValueError("quad facet load sums to %.12g, facet area is"
                         " %.12g -- facet ordering or basis is wrong"
                         % (w.sum(), A))
    return np.asarray(nodes), w


def _plate_face_loads_3d(pts, cells, yf, ftol):
    """Consistent nodal loads of a UNIT pressure on one thickness face
    (y3 = yf) of a 3-D plate SG -- the 2-D analog of the trapezoid edge
    weights: the face of a plate SG is FLAT, so its facets are planar
    and the loads are exact area integrals of the shape functions.

    Facets are found GEOMETRICALLY (an element's nodes lying on the
    plane), never through topology tables, so gmsh-vs-basix corner
    ordering cannot mislabel them.  Supported, by element node count:

        tet4  -> 3 on-plane nodes, linear triangle    A/3 each
        tet10 -> 6, straight P2 triangle              corners 0, mid A/3
        hex8  -> 4, bilinear quad                     2x2 Gauss
        hex20 -> 8, serendipity quad                  3x3 Gauss
        hex27 -> 9, Lagrange quad                     3x3 Gauss

    The triangles are closed form (exact on a flat facet); the quads are
    integrated with Gauss quadrature of the mapped shape functions, so a
    non-rectangular facet is handled exactly too.  Corner-vs-higher-order
    nodes are split by the leading-corners convention that gmsh and basix
    share (tet: nodes 0..3; hex: nodes 0..7); face node ORDER is then
    recovered geometrically, by angle about the facet centroid for the
    corners and by proximity to the corner-pair midpoints for the edge
    nodes, so no face-numbering table is trusted.

    Every rule is gated on sum(weights) == facet area, which is the one
    check that catches a mis-ordered or mis-classified facet.

    In:  pts (V, 3) SG coordinates; cells (E, N) int; yf float the face
         plane; ftol float the on-plane tolerance
    Out: (nid (n,) int node ids, wgt (n,) float loads) -- repeated node
         ids allowed, the caller scatter-adds."""
    on = np.abs(pts[:, 2] - yf) < ftol
    onc = on[np.asarray(cells)]
    N = cells.shape[1]
    need = {4: 3, 8: 4, 10: 6, 20: 8, 27: 9}.get(N)
    n_corner = {4: 4, 10: 4, 8: 8, 20: 8, 27: 8}.get(N)
    if need is None:
        raise ValueError("3-D plate face loads support tet4/tet10/hex8/"
                         "hex20/hex27, got %d-node elements" % N)
    nid_l, wgt_l = [], []
    for e in np.nonzero(onc.sum(axis=1) == need)[0]:
        f = np.asarray(cells[e])[onc[e]]
        p = pts[f][:, :2]
        if N == 4:
            A = 0.5 * abs((p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1])
                          - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1]))
            nid_l.append(f)
            wgt_l.append(np.full(3, A / 3.0))
        elif need in (4, 8, 9):                 # quad facet, any order
            corner = np.asarray(cells[e])[:n_corner]
            fc = f[np.isin(f, corner)]
            fh = f[~np.isin(f, corner)]
            if len(fc) != 4:
                raise ValueError("hex facet on y3 = %g has %d corner"
                                 " nodes, expected 4" % (yf, len(fc)))
            f, w = _quad_facet_load(pts, fc, fh)
            nid_l.append(f)
            wgt_l.append(w)
        else:                                   # tet10 P2 facet
            corner = np.asarray(cells[e])[:n_corner]
            fc = f[np.isin(f, corner)]
            fm = f[~np.isin(f, corner)]
            pc = pts[fc][:, :2]
            A = 0.5 * abs((pc[1, 0] - pc[0, 0]) * (pc[2, 1] - pc[0, 1])
                          - (pc[2, 0] - pc[0, 0]) * (pc[1, 1] - pc[0, 1]))
            nid_l.append(fm)
            wgt_l.append(np.full(len(fm), A / 3.0))
    if not nid_l:
        raise ValueError("no element facet lies on the y3 = %g face --"
                         " wrong thickness axis or tolerance?" % yf)
    return np.concatenate(nid_l), np.concatenate(wgt_l)


def plate_shear_ladder(x_end, dphi_hi, phi_hi, W_hi, C_ess,
                       reduced_cells, n_unique, n_sg, omega,
                       f_faces=None, node_y2=None, amg_ctx=None):
    """The RM transverse-shear block G (2x2) of a plate SG via the
    first-order warping ladder -- rm_plate_1D.msg_rm_plate's Eq. 30-61
    flow on the general SG assembly.

    DERIVATION STATUS.  n_sg=1: this IS Yu (2005) / msg_rm_plate --
    gated digit-tight on the 1-D anchors (iso nu=0 -> 5/6 G h, the test
    laminates).  n_sg=2/3: the SwiftComp-style extension -- the same
    energy functional with Gamma_h carrying the resolved-dimension
    derivatives, periodic master-slave coupling, and the <w> = 0
    average constraint replacing the 1-D node constraint; gated on the
    laminate-as-strip equivalence (a laminate meshed as a 2-D/3-D SG
    must reproduce its 1-D G under refinement).  NOT yet validated
    against an external reference for SGs heterogeneous IN-PLANE
    (e.g. the RHC honeycomb) -- SwiftComp cross-check is the open item.
    The Eq. 63 FIRST-ORDER refined recovery IS ported (sg_dehom.
    _v2_batch, driven by the .ff strain derivatives; gated on the
    homogeneous-plate sigma13 parabola, 1-D and 2-D SG).  The
    second-order Eq. 64-66 stage (V2x chains, tilt/detilt row split)
    and the qt6/qb6 pressure load ladder are ALSO ported for 2-D
    single-batch SGs (this function's node_y2/f_faces inputs;
    sg_dehom._v266_batch/_vq_batch) -- gated on Pagano [0/90/0] s=4
    vs exact elasticity and on flat/iso/sandwich closed-form loads.

    In:  x_end/dphi_hi/phi_hi/W_hi -- geometry + a quadrature exact to
         degree 2p+2; C_ess (E, 6, 6); reduced_cells (E, N); n_unique
         dofs; n_sg; omega -- the IN-PLANE SG measure (1-D SG: 1).
         Every per-element argument may also be a PER-BATCH LIST (one
         entry per element type of a mixed SG, all over the SHARED
         reduced dof space): the element blocks run per batch and
         scatter-add into the same global csr/dense objects, so the RM
         math below never sees the batching (the fe_jax ElementBatch /
         shell_sg3d tri+quad doctrine).
         f_faces OPTIONAL (n_unique, 2) -- consistent nodal loads of a
         UNIT face pressure on the [top, bottom] SG face (already
         /omega, signs top +, bottom - as the caller builds them: the
         NEGATIVE of msg_rm_plate's Lt/Lb, so the two modules' external
         qt6 conventions are OPPOSITE; here qt6 = +1 recovers the
         physical sigma33(top) = -q).  When given, the PRESSURE-DRIVEN warping ladder
         (Yu Eqs. 29/45/64, the rm_plate_1D load columns) is solved on
         the same constrained system and returned: V1Lt/V1Lb
         (n_unique,) first-order load columns and V2Lt/V2Lb
         (n_unique, 5) quintets for the (q,1 q,2 q,11 q,12 q,22)
         drivers.  sg_dehom consumes them for the qt6/qb6 recovery.
         amg_ctx OPTIONAL -- the sg_amg hierarchy handle of an iter-2
         run: every solve_constrained below then runs as AMG-CG on the
         pinned system in the SAME <w> = 0 gauge (no KKT
         factorization); None keeps the direct KKT route.
    Out: dict A6 (6, 6), G_msg (2, 2, None unless X SPD), X, ev_min,
         Ustar_rel, V0/V11/V12/V11bar/V12bar (n_unique, 6)
         [+ V1Lt/V2Lt/V1Lb/V2Lb when f_faces is given]."""
    from opensg_solid.sg_mixed import ladder_blocks   # assembly layer
    blk = ladder_blocks(x_end, dphi_hi, phi_hi, W_hi, C_ess,
                        reduced_cells, n_unique, n_sg, omega)
    D_hh, D_hl1, D_hl2 = blk["D_hh"], blk["D_hl1"], blk["D_hl2"]
    D_l11, D_l12, D_l22 = blk["D_l11"], blk["D_l12"], blk["D_l22"]
    D_he, D_l1e, D_l2e = blk["D_he"], blk["D_l1e"], blk["D_l2e"]
    D_ee, w_dof = blk["D_ee"], blk["w_dof"]

    kernel = np.zeros((n_unique, 3))
    kernel[0::3, 0] = kernel[1::3, 1] = kernel[2::3, 2] = 1.0
    # <w> = 0 via the KKT rows (psi normalization immaterial; scl
    # balances the blocks as in msg_rm_plate)
    scl = float(np.max(np.abs(D_hh.diagonal())))
    Hpsi = w_dof[:, None] * kernel
    if amg_ctx is not None:
        # iter 2/4: identical <w> = 0 gauge without ever forming the
        # KKT -- iter 2 reuses the SAME device hierarchy that solved
        # V0 (sg_amg), iter 4 sets up a second PETSc KSP on D_hh
        # itself (sg_gamg); the ctx names its backend
        if amg_ctx.get("backend") == "gamg":
            from opensg_solid.sg_gamg import make_constrained_solver
        elif amg_ctx.get("backend") == "cg":
            # iter 1: sparse_projected_cg on D_hh itself, same
            # <w> = 0 gauge, device-resident -- no KKT factorization
            from opensg_solid.sg_assembly import make_constrained_solver
        else:
            from opensg_solid.sg_amg import make_constrained_solver
        # gamg sets a SECOND KSP up here (an opaque call): park the bar
        # at the ladder window's low end, labelled for what it is
        sg_progress.stage((sg_progress.W_LADDER[0],
                           sg_progress.W_LADDER[0]), "setup")
        solve_constrained = make_constrained_solver(
            amg_ctx, D_hh, np.asarray(w_dof), scl)
    else:
        from scipy.sparse import bmat as _bmat
        KKT = _bmat([[D_hh, scl * csr_matrix(Hpsi)],
                     [scl * csr_matrix(Hpsi.T), None]], format="csr")

        def solve_constrained(rhs):
            aug = np.vstack([-rhs, np.zeros((3, rhs.shape[1]))])
            return _sparse_direct_solve(KKT, aug, sym=True)[:n_unique]

    if sg_progress.active():
        # the ladder's solve phase of the whole-run bar: the KNOWN
        # solve sequence below -- V0, V1, [V2], [V1L, and one per face
        # of v2l] -- takes one EQUAL sub-window each (sg_progress
        # weights).  amg/gamg sweep their sub-window by RESIDUAL from
        # inside solve_columns; a factorization exposes no mid-solve
        # residual, so its sub-window steps at completion -- COMPLETED-
        # SOLVE COUNT, never a faked percentage.
        _n_lad = (2 + (node_y2 is not None)
                  + 3 * (f_faces is not None))
        _k_lad = [0]
        _raw_lad = solve_constrained
        _w_lad = sg_progress.W_LADDER

        def solve_constrained(rhs):
            k, span = _k_lad[0], (_w_lad[1] - _w_lad[0]) / _n_lad
            sg_progress.stage((_w_lad[0] + span * k,
                               _w_lad[0] + span * (k + 1)), "solve")
            X = _raw_lad(rhs)
            _k_lad[0] = min(k + 1, _n_lad - 1)
            sg_progress.solve(1.0)
            return X

    V0 = solve_constrained(D_he)
    A6 = D_ee + V0.T @ D_he

    D1bar = (D_hl1 @ V0 - D_hl1.T @ V0) - D_l1e
    D2bar = (D_hl2 @ V0 - D_hl2.T @ V0) - D_l2e
    V1 = solve_constrained(np.concatenate([D1bar, D2bar], axis=1))
    V11, V12 = V1[:, :6], V1[:, 6:]

    H11 = V0.T @ (D_l11 @ V0) + D1bar.T @ V11
    H12 = V0.T @ (D_l12 @ V0) + 0.5 * (D1bar.T @ V12 + V11.T @ D2bar)
    H22 = V0.T @ (D_l22 @ V0) + D2bar.T @ V12
    S1 = (kernel.T @ D1bar)[:2]
    S2 = (kernel.T @ D2bar)[:2]

    G, X, ev_min, Ustar_rel, c1, c2 = _rm_ls_reduction(A6, H11, H12,
                                                       H22, S1, S2)
    print_ustar(Ustar_rel)
    # the Eq. 63 recovery columns: V1bar = V1 + kernel c_a with the
    # kernel constants of the LS solution IN-PLANE only (w3 keeps its
    # gauge) -- msg_rm_plate Eq. 58; raw V1bar feeds Gamma_h (the tilt
    # carries the mean shear), the ladder V0 feeds Gamma_l1/Gamma_l2
    c1_ks = np.zeros((3, 6)); c1_ks[:2] = c1
    c2_ks = np.zeros((3, 6)); c2_ks[:2] = c2
    out = {"A6": A6, "G_msg": (G if ev_min > 0 else None), "X": X,
           "ev_min": ev_min, "Ustar_rel": float(Ustar_rel),
           "V0": V0, "V11": V11, "V12": V12,
           "V11bar": V11 + kernel @ c1_ks,
           "V12bar": V12 + kernel @ c2_ks}
    if node_y2 is not None:
        # ---- second-order warping V2 (Eq. 64), msg_rm_plate lines
        # 308-330 ported term for term.  V2 energy is O((h/l)^4): A6/G
        # untouched; the columns exist purely for the Eq. 65-66
        # recovery.  TWO variants -- the source must MATCH the
        # recovery's Gamma_l columns: D-chain (detilted) feeds the
        # in-plane stress rows, T-chain (tilted) the 33/23/13 rows.
        wy = np.asarray(blk["wy_dof"])[0::3]     # exact int(y3 N_a dV)
        V11bar, V12bar = out["V11bar"], out["V12bar"]
        V11barD = _detilt_cols_2d(V11bar, node_y2, wy)
        V12barD = _detilt_cols_2d(V12bar, node_y2, wy)
        AH1 = lambda M: D_hl1 @ M - D_hl1.T @ M          # noqa: E731
        AH2 = lambda M: D_hl2 @ M - D_hl2.T @ M          # noqa: E731
        D21D = AH1(V11barD) - D_l11 @ V0
        D22D = (AH1(V12barD) + AH2(V11barD)
                - (D_l12 @ V0 + D_l12.T @ V0))
        D23D = AH2(V12barD) - D_l22 @ V0
        # T-chain sourced from the ORIGINAL first-order warping V1 (Yu,
        # text under Eq. 64: "obtained by taking the original first-order
        # warping V1"), 2026-09-08.  It used to take V1bar: D_hla @ kernel
        # equals a column of D_he, so the kernel constants c_a entered
        # V2t as the V0-shaped response to a uniform membrane strain --
        # gauge-dependent (the U* least squares fixes c only up to an
        # exact null direction and an equal-weight convention) and not
        # scale-covariant.  See dehom_fields.
        D21T = AH1(V11) - D_l11 @ V0
        D22T = (AH1(V12) + AH2(V11)
                - (D_l12 @ V0 + D_l12.T @ V0))
        D23T = AH2(V12) - D_l22 @ V0
        V2 = solve_constrained(np.concatenate(
            [D21D, D22D, D23D, D21T, D22T, D23T], axis=1))
        out["V11barD"], out["V12barD"] = V11barD, V12barD
        out["V21"], out["V22"], out["V23"] = (V2[:, :6], V2[:, 6:12],
                                              V2[:, 12:18])
        out["V21t"], out["V22t"], out["V23t"] = (V2[:, 18:24],
                                                 V2[:, 24:30],
                                                 V2[:, 30:36])
    if f_faces is not None:
        # ---- the pressure-driven load ladder (rm_plate_1D lines
        # 332-352, ported term for term).  The KKT <w> = 0 rows absorb
        # the net face force exactly as the 1-D node constraint does,
        # so the pure-Neumann columns are well posed.
        #
        # DO NOT constrain this column's in-plane RESULTANTS.  It looks
        # wrong that the recovered field carries membrane force the
        # plate does not (Pagano N11 0 -> -0.143 the moment the load
        # column switches on; -567.87 N/m against an applied 0.0014 on
        # the rho=0.3 TPMS cell), but that content is LEGITIMATE: the
        # column's e33 couples through C13/C23, so it carries a
        # thickness-mean in-plane stress of order nu*q -- higher-order
        # 3-D content a 2-D plate model cannot represent and its
        # resultants therefore cannot see.  Measured -1893 Pa mean
        # against nu*q = 2384 Pa: the right order.
        # Tried 2026-09-01 and REVERTED: adding the six D_he resultant
        # functionals as KKT rows drives N and M to zero, but the
        # multipliers' reactions are distributed body forces in the
        # shape of those functionals, which is not an admissible load --
        # it destroyed sigma33 (the elasticity cubic 0 -> -q became
        # +-0.095 noise, RMS 0.579 against a 1.5e-14 anchor,
        # test_sigma33_pressure_cubic).  The moment identity is
        # different and IS enforceable, because M is a resultant the
        # 2-D model genuinely carries.
        V1L = solve_constrained(np.asarray(f_faces, float))
        V1Lt, V1Lb = V1L[:, 0], V1L[:, 1]

        def v2l(vl):
            """the five second-order load columns of one face
            (q,1 q,2 q,11 q,12 q,22 drivers) -- msg_rm_plate v2l.
            Resultant-neutral for the same reason as V1L."""
            return solve_constrained(np.stack(
                [(D_hl1 @ vl - D_hl1.T @ vl),
                 (D_hl2 @ vl - D_hl2.T @ vl),
                 -(D_l11 @ vl),
                 -((D_l12 @ vl) + (D_l12.T @ vl)),
                 -(D_l22 @ vl)], axis=1))

        out["V1Lt"], out["V2Lt"] = V1Lt, v2l(V1Lt)
        out["V1Lb"], out["V2Lb"] = V1Lb, v2l(V1Lb)
        # L itself (Yu 2003, the line after Eq. 28:
        #   L = S+^T s - S-^T b - <S^T phi>), exported so the Eq. 47
        # load-related term
        #   F = V0^T L - 1/2 (D1^T V1L,1 + V11^T L,1
        #                     + D2^T V1L,2 + V12^T L,2)
        # can be formed WITHOUT a dehomogenization run.  For a load that
        # does not vary in plane -- the usual uniform pressure -- every
        # bracketed term carries L,a or V1L,a and vanishes, leaving the
        # single product F = V0^T L, with P = V1L^T L (Eq. 47).
        # SIGN: as built above these columns are the NEGATIVE of the
        # physical load (solve_constrained negates its rhs internally).
        out["L_faces"] = np.asarray(f_faces)
        # ... and the SG-level half of Eq. 47 itself.  F depends on the
        # station's pressure, which is not an SG property, but V0^T L is
        # -- so store it per UNIT face pressure and let the caller scale:
        #     F = q_top * F_unit[:, 0] + q_bot * F_unit[:, 1]
        # (sg_dehom.load_column_F does exactly that; f_faces is already
        # /omega, so this IS per unit width -- no omega factor, fixed
        # 2026-09-08).  Rows are the six
        # conjugate slots [N11 N22 N12 M11 M22 M12], columns the two faces.
        out["F_unit"] = np.asarray(V0).T @ np.asarray(f_faces)
        # ... and the two GRADIENT blocks of Eq. 47, for a load that DOES
        # vary in plane.  Write L(x) = q(x) L_u and V1L(x) = q(x) V1L_u
        # (linear in the load), so L,a = q,a L_u and V1L,a = q,a V1L_u,
        # and the bracket of Eq. 47 becomes
        #     1/2 [ q,1 (D1^T V1L_u + V11^T L_u) + q,2 (D2^T V1L_u + V12^T L_u) ]
        # with D1, D2 the Eq. 43-44 blocks (D1bar, D2bar above -- the
        # right-hand sides of the V11/V12 solves).  Both blocks are SG
        # properties, stored per unit face pressure like F_unit:
        #     F = q F_unit - 1/2 (q,1 G1_unit + q,2 G2_unit)
        # per face, summed over faces (per unit width, no omega factor).
        # The station supplies q, q,1, q,2.
        Lf = np.asarray(f_faces)
        out["G1_unit"] = np.asarray(D1bar).T @ V1L + np.asarray(V11).T @ Lf
        out["G2_unit"] = np.asarray(D2bar).T @ V1L + np.asarray(V12).T @ Lf
    return out


# ------------------------------------- beam Timoshenko/KKT drivers (n_model=1)
@jax.jit
def prepare_v1_rhs(V0, Dhl, Dll, Dle_dense, Psi, Dc):
    """RHS of the l-chain V1s solve, projected per Eq. 100 so it is
    orthogonal to the rigid-body kernel.

    In:  V0 (N_primal, 4) fluctuation field of the EB solve; Dhl/Dll
         (N_primal, N_primal) sparse system blocks; Dle_dense
         (N_primal, 4); Psi/Dc (N_primal, 4) rigid-body ops
    Out: bb (N_primal, 4) projected RHS; DhlV0 (N_primal, 4);
         DhlTV0Dle (N_primal, 4) = Dhl.T @ V0 + Dle; V0DllV0 (4, 4)."""
    DhlV0 = Dhl @ V0
    V0DllV0 = V0.T @ (Dll @ V0)
    DhlTV0Dle = Dhl.T @ V0 + Dle_dense
    b_unproj = DhlV0 - DhlTV0Dle

    inv_Dc_T_Psi = jnp.linalg.inv(Psi.T @ Dc)
    tmp_corr_b = inv_Dc_T_Psi @ (Psi.T @ b_unproj)
    bb = (Dc @ tmp_corr_b) - b_unproj
    return bb, DhlV0, DhlTV0Dle, V0DllV0


@jax.jit
def finalize_v1_and_compute_deff(V1s_raw, V0, D_eff, V0DllV0, DhlV0,
                                 DhlTV0Dle, Psi, Dc):
    """Project V1s per Eq. 85 and reduce to the 6x6 Timoshenko stiffness
    [eps11 gam12 gam13 kap1 kap2 kap3].  Q_base maps the 2 shears into
    the 4 classical modes.

    In:  V1s_raw (N_primal, 4) unprojected l-chain solution; V0
         (N_primal, 4) EB fluctuations; D_eff (4, 4) EB stiffness from
         the V0 solve; V0DllV0 (4, 4); DhlV0/DhlTV0Dle (N_primal, 4)
         from prepare_v1_rhs; Psi/Dc (N_primal, 4) rigid-body ops
    Out: Deff_srt (6, 6) Timoshenko stiffness; B_tim (4, 4) coupling
         block; C_tim (4, 4) symmetrized second-order block; V1s
         (N_primal, 4) projected fluctuations."""
    inv_DcT_Psi = jnp.linalg.inv(Dc.T @ Psi)
    tmp_corr_v1 = inv_DcT_Psi @ (Dc.T @ V1s_raw)
    V1s = V1s_raw - (Psi @ tmp_corr_v1)

    Ainv = jnp.linalg.inv(D_eff)

    B_tim = DhlTV0Dle.T @ V0
    C_tim_unsym = V0DllV0 + V1s.T @ (DhlV0 + DhlTV0Dle)
    C_tim = 0.5 * (C_tim_unsym + C_tim_unsym.T)

    Q_base = jnp.array([
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, -1.0],
        [1.0, 0.0]
    ], dtype=jnp.float64)
    Q_tim = Ainv @ Q_base

    Ginv = Q_tim.T @ (C_tim - B_tim.T @ Ainv @ B_tim) @ Q_tim
    G_tim = jnp.linalg.inv(Ginv)

    Y_tim = B_tim.T @ Q_tim @ G_tim
    A_tim = D_eff + Y_tim @ Ginv @ Y_tim.T

    Deff_srt = jnp.zeros((6, 6), dtype=jnp.float64)
    Deff_srt = Deff_srt.at[0, 3:6].set(A_tim[0, 1:4])
    Deff_srt = Deff_srt.at[0, 1:3].set(Y_tim[0, :])
    Deff_srt = Deff_srt.at[0, 0].set(A_tim[0, 0])
    Deff_srt = Deff_srt.at[3:6, 3:6].set(A_tim[1:4, 1:4])
    Deff_srt = Deff_srt.at[3:6, 1:3].set(Y_tim[1:4, :])
    Deff_srt = Deff_srt.at[3:6, 0].set(A_tim[1:4, 0])
    Deff_srt = Deff_srt.at[1:3, 1:3].set(G_tim)
    Deff_srt = Deff_srt.at[1:3, 3:6].set(Y_tim.T[:, 1:4])
    Deff_srt = Deff_srt.at[1:3, 0].set(Y_tim.T[:, 0])
    return Deff_srt, B_tim, C_tim, V1s


_TRI_GP = np.array([[1/6, 1/6], [2/3, 1/6], [1/6, 2/3]])   # degree-2 exact
_QUAD_GP = np.array([(a, b) for a in (-1/np.sqrt(3), 1/np.sqrt(3))
                     for b in (-1/np.sqrt(3), 1/np.sqrt(3))])


def mass_matrix_2d(sc, density):
    """6x6 beam mass matrix of a 2-D solid SG (VABS frame, section origin).

    Straight-sided corner-node integration (subparametric: exact for tri3/quad4,
    the geometric approximation of curved tri6/quad8 edges is negligible for a
    mass integral): per element  m = int rho dA,  S2/S3 = int rho x dA,
    I = int rho x x dA, assembled as

        [[ m    0    0    0    S3  -S2 ]
         [ 0    m    0   -S3   0    0  ]
         [ 0    0    m    S2   0    0  ]
         [ 0   -S3   S2  I22+I33  0  0 ]
         [ S3   0    0    0    I22 -I23]
         [-S2   0    0    0   -I23  I33]]

    In:  sc dict (load_sg_input): nodes (V, 3) with (x2, x3) in cols 0:2,
         cells, mat_id (E,) 1-based;
         density: (n_mat,) per material in mat-id order, or {mat_id: rho}.
    Out: (M, info): M (6, 6); info dict mpus / mass_center (2,) /
         i22 / i33 / i23 about the section origin."""
    if sc.get("dim") is not None and int(sc["dim"]) == 3:
        # a hex8 would be integrated as the quad of its first 4 nodes in
        # the (x, y) columns: silently wrong.  A 3-D beam SG has its own
        # volume integration (periodic_beam_mass, sg_segment.segment_mass)
        raise ValueError("mass_matrix_2d integrates a 2-D section; a 3-D "
                         "beam SG takes periodic_beam_mass (periodic) or "
                         "sg_segment.segment_mass (aperiodic segment)")
    nd = np.asarray(sc["nodes"], float)[:, :2]
    mats = np.asarray(sc["mat_id"], int)
    if isinstance(density, dict):
        rho_of = {int(k): float(v) for k, v in density.items()}
    else:
        dens = np.asarray(density, float).ravel()
        rho_of = {i + 1: float(dens[i]) for i in range(len(dens))}
    m = S2 = S3 = I22 = I33 = I23 = 0.0
    for c, mid in zip(sc["cells"], mats):
        rho = rho_of[int(mid)]
        nn = len(c)
        if nn in (3, 6):
            X = nd[np.asarray(c[:3], int)]
            J2 = abs((X[1, 0] - X[0, 0]) * (X[2, 1] - X[0, 1])
                     - (X[2, 0] - X[0, 0]) * (X[1, 1] - X[0, 1]))
            for (l1, l2) in _TRI_GP:
                w = J2 / 6.0
                x = X[0] + l1 * (X[1] - X[0]) + l2 * (X[2] - X[0])
                m += rho * w
                S2 += rho * w * x[0]; S3 += rho * w * x[1]
                I22 += rho * w * x[1] ** 2; I33 += rho * w * x[0] ** 2
                I23 += rho * w * x[0] * x[1]
        elif nn in (4, 8, 9):
            X = nd[np.asarray(c[:4], int)]
            for (xi, eta) in _QUAD_GP:
                Nx = 0.25 * np.array([-(1 - eta), (1 - eta),
                                      (1 + eta), -(1 + eta)])
                Ne = 0.25 * np.array([-(1 - xi), -(1 + xi),
                                      (1 + xi), (1 - xi)])
                J = np.array([Nx @ X, Ne @ X])
                w = abs(np.linalg.det(J))
                Nf = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta),
                                      (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
                x = Nf @ X
                m += rho * w
                S2 += rho * w * x[0]; S3 += rho * w * x[1]
                I22 += rho * w * x[1] ** 2; I33 += rho * w * x[0] ** 2
                I23 += rho * w * x[0] * x[1]
        else:
            raise ValueError("mass_matrix_2d: unsupported 2-D element with "
                             "%d nodes" % nn)
    M = np.array([[m,   0,   0,   0,        S3,  -S2],
                  [0,   m,   0,  -S3,       0,    0],
                  [0,   0,   m,   S2,       0,    0],
                  [0,  -S3,  S2,  I22 + I33, 0,   0],
                  [S3,  0,   0,   0,        I22, -I23],
                  [-S2, 0,   0,   0,       -I23,  I33]])
    info = dict(mpus=m, mass_center=np.array([S2 / m, S3 / m]) if m else
                np.zeros(2), i22=I22, i33=I33, i23=I23)
    return M, info


# ------------------------------------------------ the periodic 3-D beam SG
# The axes of a 3-D beam SG, periodic or segment (sg_segment THE CONTRACT)
BEAM_SG3D_AXES = ("mesh z (x1), x2 = mesh x, x3 = mesh y")
# OpenSG's periodic tolerance: absolute, the atol of fe_jax periodic_map
PERIODIC_ATOL = 1e-6
# 3-D elements of the periodic beam KKT route (one type per mesh)
_BEAM3D_ELEMENTS = {4: "tet4", 8: "hex8", 10: "tet10"}


def periodic_beam_points(sc):
    """(V, 3) nodes of a 3-D beam SG in the solver order (x1, x2, x3) =
    (mesh z, mesh x, mesh y): the segment route's permutation
    (sg_segment._PERM3), so the KKT pieces see the beam axis as their
    column 0."""
    from .sg_segment import _PERM3
    return np.asarray(sc["nodes"], float)[:, :3][:, _PERM3]


def check_periodic_beam_ends(sc, atol=PERIODIC_ATOL):
    """Refuse, before any solve, a 3-D beam SG the periodic route cannot
    run, and give its period.

    The two end faces z = z_min and z = z_max must carry the same nodes
    shifted by the period L = z_max - z_min, each within OpenSG's
    periodic tolerance (absolute, `atol`): the periodic map ties every
    z_max node to its z_min partner.  A taper, a twist or a mesh whose
    end faces differ is not periodic along the beam axis.  The element
    type must be one of the route's (hex8, tet4, tet10; one type).

    In:  sc dict (load_sg_input) of a 3-D SG in mesh axes; atol float
    Out: float L, the period along mesh z.
    Raises ValueError with the cause and what to do instead."""
    from scipy.spatial import cKDTree
    nn = sorted({len(c) for c in sc["cells"]})
    bad = [n for n in nn if n not in _BEAM3D_ELEMENTS]
    if bad:
        raise ValueError(
            "the periodic 3-D beam SG takes hex8, tet4 or tet10 elements "
            "(one type per mesh), not %s-node elements: remesh it in one "
            "of those" % "/".join(str(n) for n in bad))
    nodes = np.asarray(sc["nodes"], float)[:, :3]
    z = nodes[:, 2]
    z0, z1 = float(z.min()), float(z.max())
    L = z1 - z0
    if not L > atol:
        raise ValueError("the periodic 3-D beam SG has no length along "
                         "mesh z (the beam axis x1)")
    a = nodes[np.abs(z - z0) < atol][:, :2]
    b = nodes[np.abs(z - z1) < atol][:, :2]
    gap_ab = cKDTree(a).query(b)[0] if len(a) and len(b) else np.inf
    gap_ba = cKDTree(b).query(a)[0] if len(a) and len(b) else np.inf
    gap = float(max(np.max(gap_ab), np.max(gap_ba)))
    if len(a) != len(b) or not gap < atol:
        raise ValueError(
            "the periodic 3-D beam SG needs matching end faces: the %d "
            "nodes at z = %.8g and the %d nodes at z = %.8g do not pair "
            "one to one under the period %.8g (largest gap %.4g, the "
            "periodic tolerance is %.0e absolute), so the mesh is not "
            "periodic along the beam axis (mesh z; a taper or a twist is "
            "not). Run it as a solid segment with `aperiodic: 1` in the "
            "header (the boundary-solution segment route, same axes), or "
            "mesh one period whose end faces match"
            % (len(a), z0, len(b), z1, L, gap, atol))
    return L


def periodic_beam_mass(sc, density=None):
    """The 6x6 beam mass matrix of a periodic 3-D beam SG per unit length,
    about the mesh z axis (x = y = 0), in the 2-D route's layout
    (mass_matrix_2d): the volume integrals of rho, rho x2, rho x3 and the
    second moments over the period divided by its length -- the segment
    route's integration (sg_segment.segment_mass), exact for hex8, tet4
    and tet10 with straight edges.  A prismatic SG gives its section's
    mass matrix.

    In:  sc dict (load_sg_input) of a 3-D SG in mesh axes; density
         (n_mat,) in material-id order, or None (the blocks' `density:`)
    Out: (M (6, 6), info dict mpus, mass_center (x2, x3), i22, i33, i23
         per unit length, mass of the period)."""
    from .sg_segment import (_density_per_element, segment_mass,
                             segment_mesh)
    E = len(sc["cells"])
    rho_e = _density_per_element(sc, density)
    seg = segment_mesh(sc, np.zeros((E, 6, 6)), rho_e)
    return segment_mass(seg)


def _beam_homo_kkt(sc, n_sg, points, cells, x_end, phi_qn, dphi_dxi_qnp,
                   W_q, dof_map_np, material_param, angles, elem_rotation,
                   solver="direct", a_ess=None, a_ref=0.0):
    """The n_model=1 beam driver: V0 EB solve under the 4 rigid-body
    Lagrange constraints, the l-chain V1s solve reusing the factorized
    KKT matrix, then the 6x6 Timoshenko reduction.

    solver="cg" replaces BOTH KKT factorizations with the device-resident
    projected CG (sparse_projected_cg): the rigid-body rows become a
    projection and the 4 V0 + 4 V1 load cases are vmapped -- the
    GPU-compatible path (identical digits by V0/V1 stationarity).

    In:  sc parsed SG dict; n_sg SG dimension (>= 2); points (V, d)
         nodes; cells (E, N) connectivity; x_end (E, N, d) element node
         coords; phi_qn/dphi_dxi_qnp/W_q quadrature basis tables;
         dof_map_np (V*3,) periodic dof map; material_param (n_mat, 9)
         engineering override or None; angles (n_mat,) deg or None;
         elem_rotation (E, 9) per-element DCs or None; solver str;
         a_ess (E, 6) free thermal strain per unit temperature or None,
         a_ref float its largest entry (the temperature case is solved
         with a_ess / a_ref, a fifth right-hand side on the same KKT)
    Out: the plate_homo_2d r dict -- C_eff (6, 6) Timoshenko, C_eff_EB
         (4, 4) classical, B_tim (4, 4) the coupling block of the
         Timoshenko reduction (finalize_v1_and_compute_deff; the D
         route's exact resultant identity under F2/F3 needs it, the law
         does not change), V0/V1s, dehomo_data, C_ess/C_stress,
         elem_rotation (identity tile when None), connectivity, omega,
         sc; everything the beam dehom needs rides along.  With a
         temperature case also thermal_row / thermal_col (4,): Dea +
         Dhe^T V7 and Dea + V0^T Dha, equal by reciprocity."""
    V = points.shape[0]
    cells_np = np.asarray(cells, np.uint64)
    reduced_cells, num_unique, x_unique = compress_periodic_cells_jax(
        V, cells_np, dof_map_np, x_end, ndof_per_node=3)
    N_primal = num_unique * 3

    C_asm, C_stress = get_heterogeneous_C_matrix(sc, material_param,
                                                 angles, elem_rotation)
    (Dhh, Dhe, Dee, Dll, Dhl, Dle, omega,
     dehomo_data) = assemble_system_matrices(
        x_end, dphi_dxi_qnp, phi_qn, W_q, reduced_cells, N_primal,
        C_asm, 1, n_sg)
    Psi, Dc = assemble_rigid_body_ops(x_unique, x_end, dphi_dxi_qnp,
                                      phi_qn, W_q, reduced_cells,
                                      N_primal, n_sg)

    RHS_V0 = -np.array(Dhe.todense())
    H = RHS_V0.shape[1]                               # the 4 EB strain cases
    tcase = None
    if a_ess is not None and a_ref > 0.0:
        # the temperature load case: a fifth column on the same KKT,
        # from the assembly's own quadrature data
        from .sg_assembly import beam_temperature_case
        Dha, Dea = beam_temperature_case(
            dehomo_data["dphi_dx"], dehomo_data["Ge"], dehomo_data["dV_q"],
            C_asm, np.asarray(a_ess, float) / a_ref, reduced_cells,
            N_primal)
        tcase = {"Dha": Dha, "Dea": Dea}
        RHS_V0 = np.hstack([RHS_V0, -Dha[:, None]])
    if solver == "cg":
        from .sg_assembly import sparse_projected_cg
        Crows = np.asarray(Dc, float).T               # (4, N) rigid-body rows
        V0 = jnp.asarray(sparse_projected_cg(Dhh, Crows, RHS_V0, 3))
        D1_V0 = jnp.einsum("ni,nj->ij", V0, -jnp.asarray(RHS_V0))
    else:
        V0, D1_V0, A_augmented = solve_fluctuation_field(Dhh, RHS_V0, Dc, 1)
        # count-driven bar: the beam KKT is TWO sequential factorized
        # solves of the same augmented matrix (V0 here, V1s below), so
        # k of 2 is honest movement; a factorization has no interior
        # progress to report (sg_progress docstring)
        sg_progress.solve(0.5)
    if tcase is not None:
        # D1 = -(X^T RHS): its fifth row is Dhe^T V7, its fifth column
        # V0^T Dha; then back to the four strain cases for everything below
        D1n = np.asarray(D1_V0, float)
        tcase["row"] = tcase["Dea"] + D1n[H, :H]
        tcase["col"] = tcase["Dea"] + D1n[:H, H]
        V0, D1_V0 = V0[:, :H], D1_V0[:H, :H]
    C_eb = (Dee + D1_V0) / omega

    bb, DhlV0, DhlTV0Dle, V0DllV0 = prepare_v1_rhs(
        V0, Dhl, Dll, jnp.array(Dle.todense()), Psi, Dc)
    if solver == "cg":
        from .sg_assembly import sparse_projected_cg
        V1s_raw = jnp.asarray(sparse_projected_cg(Dhh, Crows,
                                                  np.asarray(bb), 3))
    else:
        R_aug = np.concatenate([np.array(bb),
                                np.zeros((4, bb.shape[1]))], axis=0)
        V_aug = _sparse_direct_solve(A_augmented, R_aug, sym=True)
        V1s_raw = jnp.array(V_aug[:N_primal, :])
        sg_progress.solve(1.0)
    if n_sg == 3:
        # a 3-D SG integrates its energies over the period: the
        # second-order blocks B_tim and C_tim (built from these three)
        # are per unit length only after the division by omega, as
        # C_eb above.  A 2-D SG has omega 1 and keeps its path untouched.
        V0DllV0 = V0DllV0 / omega
        DhlV0 = DhlV0 / omega
        DhlTV0Dle = DhlTV0Dle / omega
    C_timo, _B_tim, _C_tim, V1s = finalize_v1_and_compute_deff(
        V1s_raw, V0, C_eb, V0DllV0, DhlV0, DhlTV0Dle, Psi, Dc)

    E = x_end.shape[0]
    if elem_rotation is None:
        er = jnp.tile(jnp.array([1., 0., 0., 0., 1., 0., 0., 0., 1.]),
                      (E, 1))
    else:
        er = jnp.asarray(elem_rotation, float).reshape(E, 9)

    out = {"C_eff": np.asarray(C_timo), "C_eff_EB": np.asarray(C_eb),
           "B_tim": np.asarray(_B_tim),
           "V0": V0, "V1s": V1s, "dehomo_data": dehomo_data,
           "reduced_periodic_cells": reduced_cells,
           "C_ess": C_asm, "C_stress": C_stress, "elem_rotation": er,
           "x_end": x_end, "phi_qn": phi_qn,
           "dphi_dxi_qnp": dphi_dxi_qnp, "W_q": W_q,
           "n_sg": n_sg, "n_model": 1, "omega": float(omega), "sc": sc}
    if tcase is not None:
        out["thermal_row"], out["thermal_col"] = tcase["row"], tcase["col"]
    return out


def _to_basix_order(cells, n_sg, nn):
    """gmsh -> basix order for quad4, hex8, tet10, tri6 and quad9; tri3,
    tet4 and the interval degrees coincide (the interval only because
    sc_to_yaml swaps the raw .sc 5-node order [end,end,25%,75%,50%] at
    read time).

    tet10: gmsh lists the 6 midsides on edges (12, 23, 13, 14, 34, 24)
    after the 4 corners; basix tetrahedron-P2 orders its edge DOFs
    (34, 24, 23, 14, 13, 12) -- the permutation below.  Without it det J
    changes sign inside every element and nothing raises.

    tri6: gmsh midsides (12, 23, 13); basix triangle edges are
    (23, 13, 12) -- vertices first either way.  quad9: gmsh corners
    CYCLIC + midsides (12, 23, 34, 41) + center; basix quadrilateral is
    TENSOR vertex order (the quad4 swap) with edges (v0v1, v0v2, v1v3,
    v2v3) = gmsh mids (12, 41, 23, 34), interior last.

    In:  cells (E, nn) connectivity; n_sg SG dimension; nn nodes/elem
    Out: (E, nn) reordered connectivity (unchanged unless quad4/hex8/
         tet10/tri6/quad9)."""
    if n_sg == 2 and nn == 4:
        return cells[:, jnp.array([0, 1, 3, 2])]
    if n_sg == 2 and nn == 6:
        return cells[:, jnp.array([0, 1, 2, 4, 5, 3])]
    if n_sg == 2 and nn == 9:
        return cells[:, jnp.array([0, 1, 3, 2, 4, 7, 5, 6, 8])]
    if n_sg == 3 and nn == 8:
        return cells[:, jnp.array([0, 1, 3, 2, 4, 5, 7, 6])]
    if n_sg == 3 and nn == 10:
        return cells[:, jnp.array([0, 1, 2, 3, 8, 9, 5, 7, 6, 4])]
    return cells


# --------------------------------------- thermal coefficients of plate and beam
# Labels of the two thermal blocks per macro law: the thermal stress
# resultants per unit temperature change (sigma_bar = C_bar eps_bar -
# beta_bar theta_bar, the plate names are SwiftComp's N11T ... M12T) and the
# free thermal strains per unit temperature change, C_bar^-1 beta_bar.
_THERMAL_LABELS = {
    "plate": (("N11T", "N22T", "N12T", "M11T", "M22T", "M12T"),
              ("alpha11", "alpha22", "2alpha12", "kappa11T", "kappa22T",
               "2kappa12T")),
    "plate_rm": (("N11T", "N22T", "N12T", "M11T", "M22T", "M12T", "Q1T",
                  "Q2T"),
                 ("alpha11", "alpha22", "2alpha12", "kappa11T", "kappa22T",
                  "2kappa12T", "gamma13T", "gamma23T")),
    "beam_eb": (("F1T", "M1T", "M2T", "M3T"),
                ("alpha11", "kappa1T", "kappa2T", "kappa3T")),
    "beam_timo": (("F1T", "F2T", "F3T", "M1T", "M2T", "M3T"),
                  ("alpha11", "gamma12T", "gamma13T", "kappa1T", "kappa2T",
                   "kappa3T")),
}


def _thermal_reciprocity(row, col):
    """In:  row, col (H,) the temperature row and column of the reduction.
    Out: float |row - col| / |row|, with a WARNING line above 1e-6."""
    rec = float(np.linalg.norm(np.asarray(row, float) - np.asarray(col, float))
                / max(np.linalg.norm(np.asarray(row, float)), 1e-300))
    if rec > 1e-6:
        print(" WARNING: CTE reciprocity %.2e (seventh row against"
              " seventh column, above 1e-6)" % rec)
    return rec


def _thermal_law(kind, C, beta, reciprocity):
    """The thermal coefficients of a plate or beam law.

    In:  kind 'plate' | 'plate_rm' | 'beam_eb' | 'beam_timo'; C (H, H) the
         law; beta (H,) thermal stress resultants per unit temperature;
         reciprocity float
    Out: dict model, resultants (H,), strains (H,) = C^-1 beta, the two
         label tuples, reciprocity."""
    beta = np.asarray(beta, float)
    lr, ls = _THERMAL_LABELS[kind]
    return {"model": kind, "resultants": beta,
            "strains": np.linalg.solve(np.asarray(C, float), beta),
            "resultant_labels": lr, "strain_labels": ls,
            "reciprocity": float(reciprocity)}


def _write_thermal(f, thermal):
    """In:  f open .out file; thermal dict of _thermal_law.
    Out: the two thermal blocks written to f."""
    for title, labels, vals in (
            ("Thermal Stress Resultants", thermal["resultant_labels"],
             thermal["resultants"]),
            ("Thermal Strains", thermal["strain_labels"],
             thermal["strains"])):
        f.write("\n The Effective %s per Unit Temperature Change\n"
                " ----------------------------------------------------------\n"
                % title)
        for lbl, v in zip(labels, np.asarray(vals, float).ravel()):
            f.write("  %-9s=%s\n" % (lbl, _knum(v)))


# ------------------------------------------------------------- the public API
def _knum(v):
    """Format one number in the SwiftComp .K fixed-width style.

    In:  v float
    Out: str, 19-char right-justified '%.7E' mantissa with a signed
         3-digit exponent (e.g. '     1.2345678E+003')."""
    m, e = ("%.7E" % v).split("E")
    return "%19s" % ("%sE%s%03d" % (m, e[0], abs(int(e))))


def write_sc_K(path, C, solve_time=None, model="", constants=True, name="",
               mass=None, cte=None, thermal=None, conductivity=None):
    """Write an effective stiffness in the SwiftComp .K format (as a .out
    file): stiffness, compliance and (3-D solid law only) the orthotropic-
    approximated engineering constants; OpenSG banner at the top, 'Time
    taken' at the bottom.  Units follow the input; solid Voigt order
    [11 22 33 23 13 12], engineering shears.

    In:  path str; C (n, n) effective stiffness; solve_time float | None;
         model str banner text; constants bool (True: 3-D solid only);
         name str matrix title infix -- it MUST be the console law title
         of the macro model, so that ' The Effective <name> Stiffness
         Matrix' in the file reads the same as the terminal:
         'Timoshenko Beam' (beam 6x6), 'Euler-Bernoulli Beam' (beam 4x4),
         'Classical Plate' (ABD 6x6), 'Reissner-Mindlin' (ABDG 8x8),
         'Cauchy Continuum' (3-D solid 6x6);  '' -> 'The Effective
         Stiffness Matrix' (no macro law names itself that -- do not use);
         mass (6, 6) | None -- beam mass matrix, written VABS .K style
         ('The 6X6 Mass Matrix') after the compliance,
         cte (6,) | None -- effective CTEs [11 22 33 23 13 12] of the
         3-D solid law, engineering shears, written after the engineering
         constants (constants=True only);
         thermal dict | None -- the plate or beam thermal coefficients of
         _thermal_law, written as two blocks after the compliance (and the
         mass) of a plate or beam law (constants=False);
         conductivity (3, 3) | None -- the effective thermal conductivity
         of the 3-D solid law in the SG axes (sg_thermal), written after
         the CTE block (constants=True only)
    Out: the .out file at path; returns None."""
    C = np.asarray(C, float)
    if not np.isfinite(C).all():
        raise SystemExit(
            "the computed %sstiffness contains NON-FINITE entries (nan/inf:"
            " %d of %d) -- refusing to write %s.\n"
            "Usual causes: the WRONG n_model for this SG (the classic: a"
            " plate-periodic SG run\nas n_model 1 beam -- check the yaml"
            " header, 1 = beam, 2 = plate, 3 = solid), a\ndisconnected or"
            " singular mesh, or an upstream solver failure."
            % ((name + " ") if name else "",
               int((~np.isfinite(C)).sum()), C.size, path))
    sg_progress.finish()         # end a pending solve-bar line
    S = np.linalg.inv(C)
    n = C.shape[0]
    infix = (name + " ") if name else ""
    with open(path, "w") as f:
        f.write(" OpenSG %s\n\n" % model)
        f.write(" The Effective %sStiffness Matrix\n"
                " --------------------------------------------\n" % infix)
        for i in range(n):
            f.write("".join(_knum(C[i, j]) for j in range(n)) + "\n")
        f.write("\n The Effective %sCompliance Matrix\n"
                " --------------------------------------------\n" % infix)
        for i in range(n):
            f.write("".join(_knum(S[i, j]) for j in range(n)) + "\n")
        if mass is not None:
            Mm = np.asarray(mass, float)
            f.write("\n The 6X6 Mass Matrix\n"
                    " ========================================================\n\n")
            for i in range(6):
                f.write("".join(_knum(Mm[i, j]) for j in range(6)) + "\n")
        if not constants:
            if thermal is not None:
                _write_thermal(f, thermal)
            if solve_time is not None:
                f.write("\n Time taken: %.2f sec\n" % solve_time)
            return
        f.write("\n The Engineering Constants (Approximated as Orthotropic)\n"
                " ----------------------------------------------------------\n")
        for lbl, v in (("E1 ", 1/S[0, 0]), ("E2 ", 1/S[1, 1]),
                       ("E3 ", 1/S[2, 2]), ("G12", 1/S[5, 5]),
                       ("G13", 1/S[4, 4]), ("G23", 1/S[3, 3]),
                       ("nu12", -S[0, 1]/S[0, 0]),
                       ("nu13", -S[0, 2]/S[0, 0]),
                       ("nu23", -S[1, 2]/S[1, 1])):
            f.write("  %-4s=%s\n" % (lbl, _knum(v)))
        if cte is not None:
            f.write("\n The Effective Coefficients of Thermal Expansion\n"
                    " ----------------------------------------------------------\n")
            for lbl, v in zip(("alpha11", "alpha22", "alpha33", "2alpha23",
                               "2alpha13", "2alpha12"),
                              np.asarray(cte, float).ravel()):
                f.write("  %-8s=%s\n" % (lbl, _knum(v)))
        if conductivity is not None:
            _write_conductivity(f, conductivity)
        if solve_time is not None:
            f.write("\n Time taken: %.2f sec\n" % solve_time)


def _write_conductivity(f, conductivity):
    """The block "The Effective Thermal Conductivity" of a solid `.out`.

    In:  f open text file; conductivity (3, 3) effective thermal
         conductivity in the SG axes (sg_thermal).
    Out: the title, the rule and three rows of _knum numbers; None."""
    Kc = np.asarray(conductivity, float).reshape(3, 3)
    f.write("\n The Effective Thermal Conductivity\n"
            " ----------------------------------------------------------\n")
    for i in range(3):
        f.write("".join(_knum(Kc[i, j]) for j in range(3)) + "\n")


def write_conductivity_out(path, conductivity, solve_time=None, model=""):
    """The `.out` of a conduction-only solid run (no material gives elastic
    constants, sg_thermal.conduction_only): the OpenSG banner, the block
    "The Effective Thermal Conductivity" and the time line, no elastic
    matrix and no engineering constant.

    In:  path str; conductivity (3, 3) in the SG axes; solve_time float |
         None; model str banner text.
    Out: the .out file at path; returns None."""
    Kc = np.asarray(conductivity, float).reshape(3, 3)
    if not np.isfinite(Kc).all():
        raise SystemExit(
            "the computed conductivity contains NON-FINITE entries --"
            " refusing to write %s (a disconnected or singular mesh?)"
            % path)
    sg_progress.finish()         # end a pending solve-bar line
    with open(path, "w") as f:
        f.write(" OpenSG %s\n" % model)
        _write_conductivity(f, Kc)
        if solve_time is not None:
            f.write("\n Time taken: %.2f sec\n" % solve_time)


def _fmt_dofs(n):
    """In:  n int/float dof count
    Out: str compact count -- '61k', '289k', '2.08M'."""
    n = float(n)
    if n >= 1e6:
        return "%.3gM" % (n / 1e6)
    if n >= 1e3:
        return "%dk" % round(n / 1e3)
    return "%d" % int(n)


def _print_solver(solver):
    """The banner's solver line: the RESOLVED backend, ALWAYS, never
    the word "auto" -- what actually ran is what the banner names.
    "direct" resolves further to the assembly's own backend, so a
    forced SuperLU run says superlu.

    In:  solver str -- the resolved family
    Out: none (one banner line)."""
    name = solver
    if solver == "direct":
        from . import sg_assembly as _sga
        name = "superlu" if getattr(_sga, "DIRECT_BACKEND",
                                    None) == "superlu" else "direct"
    print(" solver    : %s" % name)


def resolve_auto_solver(dofs, amg_ok, iter_ok, wall=None):
    """The --solver auto policy: DOF-BANDED ONLY, identical on every
    machine -- a GPU changes where the iterative solvers EXECUTE,
    never which one auto picks (the old GPU->cg branch lost to
    CPU-direct on small cases even on Colab-class boxes).

    Bands: dofs < wall -> direct ($OPENSG_DIRECT_WALL, default 1.2e6
    dofs; measured on the 93 GB box: 1.07M dofs factorized at 37 GB,
    2.08M died at 69.7 GB); dofs >= wall -> amg when pyamg is
    importable and the SG is single-element-type periodic plate/solid,
    else cheb CG when the SG allows it, else direct with a LOUD memory
    warning.  auto NEVER picks stream (iter 3 is manual-only; the
    printed reason names it in the >10M band).  Explicit --solver
    always bypasses this.

    In:  dofs int periodic-reduced solve size; amg_ok bool pyamg
         importable; iter_ok bool single-element-type periodic
         plate/solid SG; wall float or None -> $OPENSG_DIRECT_WALL
         (default 1.2e6)
    Out: (solver str, reason str, warn str | None)."""
    if wall is None:
        wall = float(os.environ.get("OPENSG_DIRECT_WALL", 1.2e6))
    big = ("; iter 3 stream is the manual alternative at this size"
           if dofs >= 1e7 else "")
    if dofs < wall:
        return ("direct", "%s dofs < %s wall"
                % (_fmt_dofs(dofs), _fmt_dofs(wall)), None)
    if amg_ok and iter_ok:
        return ("amg", "%s dofs >= %s wall%s"
                % (_fmt_dofs(dofs), _fmt_dofs(wall), big), None)
    if iter_ok:
        # NO silent cg fallback: above the wall cheb-CG runs for HOURS
        # (measured 158x slower than direct at 289k dofs).  pyamg is a
        # CORE dependency (pyproject + environment.yml), so reaching
        # this guard means the env predates it or was hand-built --
        # stop with the fix.  cg stays reachable via --solver cg.
        raise SystemExit(
            "auto: %s dofs is above the %s direct wall and pyamg is"
            " missing -- this env predates the requirement (it is in"
            " pyproject/environment.yml now).\n  pip install pyamg\n"
            "or rebuild the env.  Other routes: --solver cg (slow),"
            " --solver direct (may exhaust RAM)."
            % (_fmt_dofs(dofs), _fmt_dofs(wall)))
    return ("direct", "%s dofs >= %s wall -- attempting anyway"
            % (_fmt_dofs(dofs), _fmt_dofs(wall)),
            "WARNING: %s dofs is above the %s direct memory wall (the"
            " factorization may exhaust RAM); no iter route covers"
            " this SG (mixed/aperiodic)"
            % (_fmt_dofs(dofs), _fmt_dofs(wall)))


def plate_homo_2d(sc_path: str,                         # the .sc/.yaml input
                    material_param=None,                # (n_mat, 9) override
                    angles: Optional[Sequence[float]] = None,   # deg/material
                    n_model: Optional[int] = None,      # 1 beam, 2 plate, 3 3D
                    refined: Optional[int] = None,      # 0 classical, 1 shear-refined
                    workdir: Optional[str] = None,      # where .yaml/.msh go
                    elem_rotation=None,                 # (E, 9) per-element DCs
                    solver: str = "direct",     # direct|cg|amg|gamg|stream
                    shear_refined: bool = False,        # legacy alias of model=1
                    plot: bool = True,                  # <base>_mesh.png if absent
                    boundary: Optional[str] = None,     # 'aperiodic'|'periodic'
                    density=None,                       # (n_mat,) beam mass rho
                    omega: Optional[float] = None,      # user SG measure (3-D solid)
                    q_reaction: Optional[str] = None,   # 'uniform' | 'tau'
                    recovery: bool = True               # dehom columns too?
                    ) -> Dict[str, Any]:
    """Homogenize ONE structure gene (1-D/2-D/3-D .sc) to the macro law.

    Out: dict r -- C_eff (6, 6) np [N11 N22 N12 M11 M22 M12] (the plate
    ABD for n_model=2; the Timoshenko 6x6 for n_model=1, with the EB 4x4
    in C_eff_EB), the fluctuation fields, C_ess, x_end, phi_qn,
    dphi_dxi_qnp, W_q, the periodic connectivity, n_sg, n_model, omega,
    sc (the parsed .sc dict).  Everything the dehom needs rides along --
    homogenize once, recover as often as needed (the msg_rm_plate rule).
    r["law"] / r["law_title"] carry the law SELECTED by `refined` (the
    one the .out reports), so a driver needs no branching to print it.
    refined: 0 = classical (plate ABD 6x6 / beam EB 4x4), 1 =
    shear-refined (plate ABDG 8x8 / beam Timoshenko 6x6); None = the
    legacy default (beam Timoshenko; plate classical unless
    shear_refined=True); ignored for n_model=3, whose 6x6 solid law is
    the single option.
    A yaml SG may carry the analysis request in its own header (leading
    scalar keys, see sg_mesh.read_yaml_header): `n_model:` gives the
    macro model (1 beam, 2 plate, 3 solid), `refined:` the 0/1 switch
    and the OPTIONAL `aperiodic: 1` the boundary opt-out (omit the key
    for a periodic SG -- periodic is the default at every dimension);
    those fill any argument left at None, so a self-describing
    file runs as plate_homo_2d("file.yaml") with no arguments --
    explicit arguments always win over the header.  Without header or
    argument the legacy defaults apply (plate; refined as above).
    n_model=1 routes through the Beam_solid KKT engine (n_sg >= 2; a
    3-D SG without `aperiodic` is one period along mesh z, mesh x = x2,
    mesh y = x3, the segment route's axes, and a mesh whose z end faces
    do not pair is refused before the solve);
    elem_rotation is consumed by every model (beam, plate and solid).
    solver: "direct" (default; one sparse factorization for all columns),
    "cg" (the verbatim SSDM Chebyshev-CG pipeline), "amg" (iter 2: the
    assembled CSR preconditioned by a pyamg smoothed-aggregation
    hierarchy built once on CPU, V-cycle + CG in jax on the default
    device -- GPU when jax sees one; the SAME hierarchy also replaces
    the shear-refined ladder's KKT factorization, see sg_amg; single
    element type, periodic), "gamg" (iter 4: the same pinned CSR on a
    PETSc KSP -- CG + PC GAMG via petsc4py, rigid-body
    vectors attached ONLY as preconditioner coarse-space hints, see
    sg_gamg; explicit-only, needs petsc4py; single element type,
    periodic) or "stream" (iter 3: the same CG with the
    element blocks packed HOST-side and streamed slab-by-slab -- the
    route past device memory, see sg_stream; single element type,
    periodic, homogenization-only for the refined plate) -- all
    produce the same digits, see _homo_direct.
    The plate model=1 route runs the RM first-order warping ladder
    (plate_shear_ladder) -> r["G_msg"] (2x2), r["ABDG"] (8x8
    [[A6, 0], [0, G]]), r["A6_ladder"]; derivation status per SG
    dimension: see plate_shear_ladder.  `shear_refined=True` is the
    legacy spelling of model=1 (plate only).
    sc_path may also be an ALREADY-PARSED sc dict (laminate_to_sg).
    boundary: 'periodic' (default; ties opposite faces/edges/corners --
    the SwiftComp-parity mode) or 'aperiodic' (explicit request only):
    the boundary-solution treatment mapping the macro/affine field onto
    the boundary, i.e. ZERO fluctuation (w = 0 Dirichlet) on every
    bounding-box-face node.  Aperiodic forbids the rank-one affine fields
    of a free SG, fixes the rigid modes, and is a kinematic upper bound
    on a single cell (stiffer than periodic).
    omega: the USER SG measure, overriding the one measured from the mesh
    (3-D solid macro model only; the yaml header key `omega:` fills it in,
    and an explicit argument wins over the header).  The measured default
    for a 3-D SG is the node bounding box -- the periodic unit cell; pass
    `omega` only when the equivalent continuum occupies something else.
    q_reaction: how the pressure LOAD COLUMN balances the net face force
    (refined 2-D plate SG only).  NOT a yaml key: the yaml describes the
    structure alone, and this choice belongs to the LOADING side -- it
    rides in the `.ff` (`q_reaction: tau`), which the cli reads and
    passes here for a dehomogenization run.  The load column is a
    pure-Neumann cell solve, so the applied face force must be reacted
    somewhere inside the cell:
      'uniform' (DEFAULT, and every result before this key existed) lets
          the <w> = 0 KKT rows absorb it -- mechanically a uniform body
          force over the material area.  Exact for a cell that is
          HOMOGENEOUS IN-PLANE (a laminate), where the reaction is
          uniform anyway; that is the regime the ladder was gated on.
      'tau' reacts it along the cell's OWN transverse-shear path: the
          weight is sigma_xz under a unit Q1, taken from this SG's Eq. 63
          first-order recovery (integral gated to 1).  For an
          in-plane-heterogeneous cell (sandwich core, stiffened panel)
          the spanwise shear really does flow through the webs, and the
          uniform reaction under-loads the face-sheet bays: on the
          HC_pm45 honeycomb it damps the face-sheet bay bending ~20 %
          (compare/four_way/bay_load_check.png).  Costs one extra ladder
          factorization; A6/G/ABDG are unchanged (the load columns feed
          recovery only).
    recovery: True (the API default) also solves everything the Eq.
          63-66 recovery consumes -- the V2 second-order chains, the
          V1L/V2L pressure load columns and the q-reaction choice.
          False = HOMOGENIZATION-ONLY: V0 + the first-order ladder,
          which already yield the exact A6/G/ABDG, and none of the
          recovery-only columns (~60 extra RHS solves skipped).  The
          cli passes recovery=(analysis == 'D')."""
    from .sg_mesh import read_yaml_header
    _hdr = read_yaml_header(sc_path) if isinstance(sc_path, str) else {}
    if omega is None and _hdr.get("omega") is not None:
        omega = float(_hdr["omega"])
    omega_user = None if omega is None else float(omega)
    del omega                    # below, `omega` is the MEASURED measure
    if n_model is None:
        n_model = int(_hdr.get("n_model", 2))
    if n_model not in (1, 2, 3):
        raise ValueError("n_model must be 1 (beam), 2 (plate) or 3 (3-D"
                         " solid), got %r" % n_model)
    if shear_refined and n_model != 2:
        raise ValueError("shear_refined applies to the plate model "
                         "(n_model=2)")
    if boundary is None and _hdr.get("aperiodic") is not None:
        # `aperiodic: 1` in the yaml header is the explicit opt-out;
        # absent (or 0) means periodic -- the default for every SG
        boundary = "aperiodic" if int(_hdr["aperiodic"]) else "periodic"
    if refined is None and _hdr.get("refined") is not None:
        refined = int(_hdr["refined"])
    if refined is None:
        refined = 1 if (n_model == 1 or shear_refined) else 0
    elif refined not in (0, 1):
        raise ValueError("refined must be 0 (classical: plate ABD / beam"
                         " EB) or 1 (shear-refined: plate ABDG / beam"
                         " Timoshenko)")
    shear_refined = (n_model == 2 and refined == 1)
    if isinstance(sc_path, dict):
        base = os.path.join(workdir if workdir is not None else ".",
                            "laminate_sg")
    else:
        base = os.path.splitext(sc_path)[0]
        if workdir is not None:
            base = os.path.join(workdir, os.path.basename(base))
    import time as _time
    _t0 = _time.perf_counter()
    sc = load_sg_input(sc_path, base)
    # the conduction-only run (sg_thermal.conduction_only): no material
    # gives elastic constants, every one gives `conductivity`, n_model 3.
    # A yaml that mixes materials with and without elastic constants, or
    # without them gives `cte` or another n_model, is refused here, before
    # any solve.  A material_param override supplies the elastic law.
    cond_only = False
    if material_param is None:
        from .sg_thermal import conduction_only
        cond_only = conduction_only(
            sc["materials"], n_model,
            sc_path if isinstance(sc_path, str) else "")
    if cond_only and solver not in ("auto", "direct"):
        print(" NOTE: the conduction problem runs the sparse direct solver,"
              " solver %s does not apply" % solver)
    if cond_only:
        solver = "direct"
    if elem_rotation is None and sc.get("orientation") is not None:
        # v2.1: the per-element frames stored in the SG file
        # (the `orientation` block, yaml component order) are applied on
        # EVERY route, the command line included -- before v2.1 only an
        # explicit elem_rotation= reached the solver and `opensg x.yaml`
        # silently ran every element in the global frame.  The global
        # (no-op) triad costs one identity rotation per element.
        from .sg_materials import elem_rotation_from_yaml
        from .io.sg_input import frames_are_noop
        elem_rotation = elem_rotation_from_yaml(sc["orientation"])
        print(" frames    : %d per-element frames from the file (%s)"
              % (len(elem_rotation),
                 "the global triad, no rotation"
                 if frames_are_noop(sc["orientation"]) else "applied"))
    elif elem_rotation is None:
        print(" frames    : none in the file (material angle only)")
    # the thermal coefficients: the yaml is the request.  A material block
    # that mentions `cte` makes the macro model report them (solid: the
    # effective CTEs, plate and beam: the thermal stress resultants and the
    # free thermal strains per unit temperature), and a non-zero value adds
    # the temperature load case (a block without the key counts as zero,
    # all zeros give zeros without a solve).  No `cte` anywhere: none of
    # this runs.
    a_ess, a_ref, cte_asked = None, 0.0, False
    if any(m.get("cte") is not None for m in sc["materials"].values()):
        if n_model == 1 and boundary == "aperiodic":
            print(" NOTE: the solid segment route computes no thermal"
                  " coefficients, the cte values are ignored")
        else:
            from .sg_materials import get_heterogeneous_cte
            cte_asked = True
            a_ess = get_heterogeneous_cte(sc, material_param, angles,
                                          elem_rotation)
            a_ref = float(jnp.max(jnp.abs(a_ess)))
        if a_ref > 0.0 and solver == "gamg":
            raise ValueError("the effective CTEs are not available with"
                             " solver gamg, run solver direct, cg, amg or"
                             " stream")
    # the effective thermal conductivity (sg_thermal): the yaml is the
    # request.  A material block that gives `conductivity` makes the solid
    # model solve the conduction problem after the elastic one.  Plate and
    # beam models ignore it with one NOTE line.  No `conductivity`
    # anywhere: none of this runs.
    K_cond = None
    from .sg_thermal import conductivity_requested
    if conductivity_requested(sc["materials"]):
        if n_model != 3:
            print(" NOTE: conductivity is computed for the solid model"
                  " only, this n_model %d run ignores it" % n_model)
        else:
            from .sg_thermal import element_conductivity
            K_cond = element_conductivity(sc, material_param, angles,
                                          elem_rotation)
    n_sg = sc["dim"]

    def _emit_plot():
        # visualization stays OUT of the timed span.  Same mesh -> same
        # figure, so it is drawn only when the PNG is MISSING or OLDER
        # than the yaml it depicts: a re-converted SG (new mesh, new
        # material binding) must not keep showing the previous picture.
        png = base + "_mesh.png"
        if not plot:
            return
        stale = True
        if os.path.exists(png):
            stale = (isinstance(sc_path, str) and os.path.exists(sc_path)
                     and os.path.getmtime(png) < os.path.getmtime(sc_path))
        if stale:
            plot_sg_mesh(sc, png, msh_path=base + ".msh")

    if n_model == 1 and boundary == "aperiodic":
        # the solid segment route (sg_segment): a 3-D beam segment with
        # aperiodic ends.  A 2-D beam SG is a cross-section and stays
        # periodic.
        if n_sg != 3:
            raise ValueError(
                "boundary='aperiodic' with n_model 1 is the solid segment "
                "route: it needs a 3-D segment mesh (mesh z is the beam "
                "axis, the end sections lie in the planes z = z_min and "
                "z = z_max). This %d-D beam SG is a cross-section: drop "
                "`aperiodic: 1` to run it" % n_sg)
        if solver not in ("auto", "direct"):
            raise ValueError(
                "the solid segment route runs direct SuperLU solves only, "
                "got solver=%r" % solver)
        from .sg_segment import segment_homo
        return segment_homo(sc, base, elem_rotation=elem_rotation,
                            material_param=material_param, angles=angles,
                            refined=refined, density=density, t0=_t0,
                            emit_plot=_emit_plot)

    nn = sorted({len(c) for c in sc["cells"]})
    mixed = len(nn) != 1
    # solver == "auto" resolves LATER (resolve_auto_solver), once the
    # periodic-reduced dof count exists -- the policy is dof-banded.
    # Every guard below passes "auto" through untouched: auto never
    # picks an option a guard would reject.
    if mixed and n_model == 1:
        raise ValueError("mixed element types: the beam (n_model 1) "
                         "KKT route is single-batch; split the mesh or "
                         "use one element type: %s nodes/elem (a 3-D "
                         "beam SG with mixed elements runs on the solid "
                         "segment route, `aperiodic: 1` in the header, "
                         "which takes mixed meshes)" % nn)
    if mixed and solver in ("cg", "stream", "amg", "gamg"):
        raise ValueError("mixed element types need solver='direct' "
                         "(the EBE/Chebyshev CG operators and the amg "
                         "assembly are single-batch): %s nodes/elem" % nn)
    if n_model == 1 and n_sg == 3:
        # the periodic 3-D beam SG: the solid segment route's axes (mesh z
        # = x1 the beam axis, mesh x = x2, mesh y = x3, sg_segment THE
        # CONTRACT), one period along mesh z.  The nodes enter the solver
        # in the order (x1, x2, x3), so the periodic map, omega and the
        # beam macro map see the beam axis as their column 0.
        period = check_periodic_beam_ends(sc)
        points = jnp.array(periodic_beam_points(sc))
        print(" beam axis : %s, periodic along z, period %.8g"
              % (BEAM_SG3D_AXES, period))
        print(" reference : the law is about the line x = y = 0 of the mesh "
              "(the mesh z axis), per unit length of the period")
    else:
        points = jnp.array(np.asarray(sc["nodes"], float)[:, 0:n_sg])
    cell_domain_ids = jnp.array(np.asarray(sc["mat_id"], int) - 1)
    V = points.shape[0]

    from opensg_solid.sg_mixed import (attach_periodic_maps,
                                       build_batches, fe_tables,
                                       homo_direct_batched)
    if not mixed:
        cells = jnp.array(np.asarray(sc["cells"], np.uint64))
        cells = _to_basix_order(cells, n_sg, nn[0])
        phi_qn, dphi_dxi_qnp, W_q = fe_tables(n_sg, nn[0])
        x_end = mesh_to_jax(vertices=points, cells=cells)
    else:
        # per-element-type batches over the SHARED nodes-x-3 dof space:
        # the batching layer lives in sg_mixed; element ORDER within a
        # batch follows the global mesh order, so mat_id/C_ess split by
        # the same index lists
        bat = build_batches(sc, points, n_sg)

    # boundary defaults to periodic on every route; aperiodic only on request
    if boundary is None:
        boundary = "periodic"
    if boundary == "periodic":
        # the periodic NODE reduction inside the map is built from the
        # points alone (cells only route the reduced ids), so per-batch
        # calls share one consistent reduced numbering
        if not mixed:
            periodic_cells_en, dof_map_np = \
                mesh_to_periodic_sparse_assembly_map(
                    V, cells, points, n_model, atol=1e-6)
        else:
            dof_map_np = attach_periodic_maps(bat, V, points, n_model,
                                              boundary)
        bdofs = None
    else:
        if n_model == 1 or solver in ("cg", "stream", "amg", "gamg"):
            raise ValueError("boundary='aperiodic' supports the plate/solid "
                             "models with solver='direct'")
        # boundary solution mapped to the boundary nodes: zero fluctuation
        # (w = 0, Dirichlet) on every bounding-box-face node of the SG
        if not mixed:
            periodic_cells_en, dof_map_np = cells, np.arange(V*3)
        else:
            dof_map_np = attach_periodic_maps(bat, V, points, n_model,
                                              boundary)
        pts = np.asarray(points)
        box0, box1 = pts.min(0), pts.max(0)
        tol = 1e-6*float(np.max(box1 - box0))
        onb = ((np.abs(pts - box0) < tol) | (np.abs(pts - box1) < tol)).any(1)
        bdofs = (3*np.where(onb)[0][:, None] + np.arange(3)).ravel()

    if n_model == 1 and solver in ("stream", "amg", "gamg"):
        raise ValueError("--solver %s covers the periodic plate/solid "
                         "models; the beam KKT route has direct and cg"
                         % solver)
    if solver == "stream" and shear_refined and recovery:
        raise ValueError("--solver stream (iter 3) is homogenization-only"
                         " for the shear-refined plate in this delivery:"
                         " run analysis H (recovery=False) -- the V2 and"
                         " load-ladder recovery columns are not streamed")
    if solver == "auto" and (n_model == 1 or mixed):
        # beams (KKT) and mixed SGs have no iter route: direct is the
        # only sensible auto choice at any size
        solver = "direct"
    if n_model == 1 or mixed:
        _print_solver(solver)          # these routes return before the
        #                                general banner point below
    # the periodic-reduced solve size, hoisted ABOVE the dispatch so
    # ONE arming call covers EVERY homogenization entry point below --
    # beam KKT, plate/solid (direct/cg/amg/gamg/stream), mixed and
    # aperiodic.  start() only sets a flag; each route's own hook draws
    # (sg_progress names which route draws what, and which is bar-less).
    # ladder=: the run's shear ladder subdivides the solve half of the
    # bar (V0, then the ladder assembly and its solves) -- sg_progress
    unique_dofs = jnp.unique(dof_map_np)
    n_unique = len(unique_dofs)
    sg_progress.start(int(n_unique), ladder=bool(shear_refined))

    if cond_only:
        # the conduction problem alone: the node map, the pinned node (or
        # the boundary nodes) and the element batches built above, and the
        # SG measure of the elastic solve (_solid_omega, homo_direct_batched)
        # without the elastic solve.  No C, no elastic entry in r.
        from .sg_assembly import _solid_omega
        if not mixed:
            omega = float(_solid_omega(x_end, dphi_dxi_qnp, W_q, n_sg))
        elif n_sg == 3:
            _p = np.asarray(points)
            omega = float(np.ptp(_p[:, 0]) * np.ptp(_p[:, 1])
                          * np.ptp(_p[:, 2]))
        else:
            omega = sum(float(_solid_omega(b["x_end"], b["dphi_dxi_qnp"],
                                           b["W_q"], n_sg)) for b in bat)
        if omega_user is not None:
            omega = omega_user
        if not mixed:                  # a mixed SG printed it above
            _print_solver(solver)
        from .sg_thermal import conduction_homo
        cond = conduction_homo(
            None if mixed else x_end, None if mixed else dphi_dxi_qnp,
            None if mixed else W_q, K_cond,
            None if mixed else periodic_cells_en, n_unique // 3,
            float(omega), n_sg,
            bdofs=None if bdofs is None else np.unique(
                np.asarray(bdofs, np.int64) // 3),
            batches=bat if mixed else None)
        print(" conduction: effective conductivity in %.2f s (%d unknowns)"
              % (cond["time"], n_unique // 3))
        r = {"k_eff": np.asarray(cond["k_eff"], float),
             "conduction_time": float(cond["time"]),
             "conduction_only": True, "n_sg": n_sg, "n_model": n_model,
             "omega": float(omega), "boundary": boundary,
             "n_boundary_nodes": 0 if bdofs is None else len(bdofs) // 3,
             "sc": sc,
             "elem_rotation": (None if elem_rotation is None else
                               np.asarray(elem_rotation,
                                          float).reshape(-1, 9))}
        r["ply_angles"], r["ply_angles_as_given"] = ply_angles_used(
            sc, material_param, angles)
        r["solve_time"] = _time.perf_counter() - _t0
        _bc = ("periodic" if boundary == "periodic"
               else "aperiodic: w=0 on %d boundary nodes"
                    % r["n_boundary_nodes"])
        write_conductivity_out(
            base + ".out", r["k_eff"], solve_time=r["solve_time"],
            model="msg-solid 3D conduction model (no elastic constants),"
                  " omega %.8g, %s" % (float(omega), _bc))
        _emit_plot()
        return r

    if n_model == 1:
        r = _beam_homo_kkt(sc, n_sg, points, cells, x_end, phi_qn,
                           dphi_dxi_qnp, W_q, dof_map_np,
                           material_param, angles, elem_rotation,
                           solver=solver, a_ess=a_ess, a_ref=a_ref)
        # the D route reads the macro model from here: refined 0 runs the
        # classical (V0) recovery only and refuses F2/F3 (sg_dehom)
        r["refined"] = int(refined)
        if cte_asked:
            # beta of the Euler-Bernoulli law [F1T M1T M2T M3T]; the
            # Timoshenko column is the same with zero shear forces, for a
            # temperature uniform along the beam
            if "thermal_row" in r:
                b4 = a_ref * np.asarray(r["thermal_row"], float) / float(
                    r["omega"])
                rec = _thermal_reciprocity(r["thermal_row"],
                                           r["thermal_col"])
            else:                              # every cte zero: no solve
                b4, rec = np.zeros(4), 0.0
            r["thermal_classical"] = _thermal_law("beam_eb", r["C_eff_EB"],
                                                  b4, rec)
            r["thermal"] = (r["thermal_classical"] if int(refined) == 0 else
                            _thermal_law("beam_timo", r["C_eff"],
                                         np.array([b4[0], 0.0, 0.0, b4[1],
                                                   b4[2], b4[3]]), rec))
        # the ply angle each material's C was rotated by (the angles=
        # argument or the blocks), so --material undoes exactly that
        r["ply_angles"], r["ply_angles_as_given"] = ply_angles_used(
            sc, material_param, angles)
        r["solve_time"] = _time.perf_counter() - _t0
        # 6x6 mass matrix (VABS .K style): rho per material from `density`,
        # falling back to the material blocks' own `density:` key (the
        # user-authored yaml route) and then to the .sc T/rho line (aux[1])
        if density is None:
            aux_rho = [float(m.get("density", m.get("aux", [0, 0])[1]))
                       for _, m in sorted(sc["materials"].items())]
            density = aux_rho if any(r_ > 0 for r_ in aux_rho) else None
        M6 = None
        if density is not None and n_sg == 3:
            # the volume integrals of the period divided by its length,
            # about the mesh z axis: the segment route's mass integration
            # (sg_segment.segment_mass, exact for hex8/tet4/tet10)
            M6, minfo = periodic_beam_mass(sc, density)
            r["Mass"] = M6; r["mass_info"] = minfo
        elif density is not None:
            M6, minfo = mass_matrix_2d(sc, np.asarray(density, float))
            r["Mass"] = M6; r["mass_info"] = minfo
        if n_sg == 3:
            r["period"] = period
            r["beam_axes"] = BEAM_SG3D_AXES
        if refined == 0:
            r["law"] = np.asarray(r["C_eff_EB"])
            r["law_title"] = ("Euler-Bernoulli Beam Stiffness Matrix  "
                              "[eps11 kappa1 kappa2 kappa3]")
            _nm = "Euler-Bernoulli Beam"
        else:
            r["law"] = np.asarray(r["C_eff"])
            r["law_title"] = ("Timoshenko Beam Stiffness Matrix  "
                              "[eps11 gam12 gam13 kappa1 kappa2 kappa3]")
            _nm = "Timoshenko Beam"
        write_sc_K(base + ".out", r["law"],
                   solve_time=r["solve_time"],
                   model=("msg-solid beam model, omega %.8g"
                          % float(r["omega"])
                          + (", periodic 3-D SG along mesh z (x1), x2 = "
                             "mesh x, x3 = mesh y" if n_sg == 3 else "")),
                   constants=False, name=_nm, mass=M6,
                   thermal=r.get("thermal"))
        _emit_plot()
        return r

    # per-element frames must be applied for plate/solid too, not only beam;
    # elem_rotation rows must be in the solver's global order -- see
    # sg_materials.elem_rotation_from_yaml.
    C_ess, _ = get_heterogeneous_C_matrix(sc, material_param, angles,
                                          elem_rotation)
    if mixed:
        C_all = jnp.asarray(C_ess)
        for b in bat:
            b["C_ess"] = C_all[jnp.asarray(b["idx"])]

    if solver == "auto":
        # the dof-banded policy, deferred to HERE where the true
        # periodic-reduced solve size is known (resolve_auto_solver);
        # IDENTICAL on every machine -- a GPU changes where the
        # iterative solvers execute, never which one auto picks
        try:
            import pyamg as _pyamg                  # noqa: F401
            _amg_ok = True
        except ImportError:
            _amg_ok = False
        solver, _why, _warn = resolve_auto_solver(
            int(n_unique), _amg_ok,
            iter_ok=(not mixed and boundary != "aperiodic"))
        if _warn:
            print(" " + _warn)
        del _why

    _print_solver(solver)

    u_0_g_full = jnp.zeros(shape=(V * 3))
    tcase = None          # the temperature load case, solid model only
    if a_ref > 0.0:
        # the strain case a_ess / a_ref has the size of a unit-strain
        # column, beta_eff = a_ref times its row of the reduction
        from .sg_assembly import temperature_case_periodic
        a_unit = jnp.asarray(a_ess) / a_ref
        parts = ([(b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"],
                   b["C_ess"], a_unit[jnp.asarray(b["idx"])],
                   b["periodic_cells"]) for b in bat] if mixed else
                 [(x_end, dphi_dxi_qnp, phi_qn, W_q, jnp.asarray(C_ess),
                   a_unit, periodic_cells_en)])
        Dha, Dea, Daa = 0.0, 0.0, 0.0
        for x_b, dphi_b, phi_b, W_b, C_b, a_b, pc_b in parts:
            Dha_b, Dea_b, Daa_b = temperature_case_periodic(
                x_b, dphi_b, phi_b, W_b, C_b, a_b, pc_b,
                u_0_g_full[unique_dofs], n_sg, n_model)
            Dha = Dha + np.asarray(Dha_b, float)
            Dea = Dea + np.asarray(Dea_b, float)
            Daa = Daa + float(Daa_b)
        tcase = {"Dha": Dha, "Dea": Dea, "Daa": Daa}
    _amg_ctx = None       # iter 2 hierarchy handle (ladder reuses it)
    if mixed:
        C_eff, V0_matrix, omega = homo_direct_batched(
            bat, u_0_g_full, unique_dofs, n_unique, points, n_model,
            n_sg, bdofs=bdofs, tcase=tcase)
    elif solver == "direct":
        C_eff, V0_matrix, omega = _homo_direct(
            x_end, u_0_g_full, dphi_dxi_qnp, phi_qn, W_q, C_ess,
            periodic_cells_en, unique_dofs, n_unique, n_model, n_sg,
            bdofs=bdofs, tcase=tcase)
    elif solver == "amg":
        # iter 2: assembled-CSR smoothed-aggregation AMG-preconditioned
        # CG (sg_amg) -- hierarchy built ONCE on CPU (pyamg), V-cycle +
        # CG on the jax default device (GPU when jax sees one);
        # _amg_ctx carries the hierarchy to the refined-plate ladder
        # (no KKT factorization)
        from opensg_solid.sg_amg import amg_homo
        C_eff, V0_matrix, omega, _amg_ctx = amg_homo(
            x_end, u_0_g_full, dphi_dxi_qnp, phi_qn, W_q, C_ess,
            periodic_cells_en, unique_dofs, n_unique, n_model, n_sg,
            points, cells, tcase=tcase)
    elif solver == "gamg":
        # iter 4: the SAME pinned CSR handed to a PETSc KSP -- CG with
        # PC GAMG (smoothed aggregation) via petsc4py
        # (sg_gamg); rigid-body vectors ride along ONLY as GAMG
        # coarse-space hints (MatSetNearNullSpace), the solved system
        # is the pinned SPD CSR unchanged.  _amg_ctx routes the
        # refined-plate ladder to sg_gamg.make_constrained_solver
        # (second KSP on D_hh, same <w> = 0 gauge, no KKT).
        # Explicit-only: auto never picks it.
        from opensg_solid.sg_gamg import gamg_homo
        C_eff, V0_matrix, omega, _amg_ctx = gamg_homo(
            x_end, u_0_g_full, dphi_dxi_qnp, phi_qn, W_q, C_ess,
            periodic_cells_en, unique_dofs, n_unique, n_model, n_sg,
            points, cells)
    elif solver == "stream":
        # iter 3: chunked host-resident EBE CG -- element blocks
        # streamed slab-by-slab into packed host numpy (sg_stream)
        from opensg_solid.sg_stream import stream_homo
        C_eff, V0_matrix, omega = stream_homo(
            x_end, dphi_dxi_qnp, phi_qn, W_q, C_ess,
            periodic_cells_en, n_unique, n_model, n_sg, tcase=tcase)
    else:
        C_eff, V0_matrix, omega = full_homogenization_pipeline(
            x_end, u_0_g_full, dphi_dxi_qnp, phi_qn, W_q, C_ess,
            periodic_cells_en, unique_dofs, n_unique, n_model, n_sg,
            tcase=tcase)
        # iter 1: hand the refined-plate ladder a device-resident
        # constrained solver (sg_assembly.make_constrained_solver).
        # Without this ctx the "GPU route" silently fell back to a
        # direct KKT factorization for every ladder solve -- serial
        # SuperLU where pypardiso is absent (Colab), effectively
        # broken at tet10 scale.  rtol is TIGHT because the ladder
        # law is first order in the V1/V2 residual.
        _amg_ctx = {"backend": "cg", "rtol": 1e-10, "maxiter": 20000}

    if omega_user is not None and n_model == 3:
        # the user measure WINS over the measured one; C_eff is exactly
        # linear in 1/omega, so rescaling here is the same as having
        # divided by omega_user inside the assembly
        C_eff = np.asarray(C_eff) * (float(omega) / omega_user)
        omega = omega_user
    if tcase is not None:
        # beta_eff from the seventh row, divided by the omega C_eff was
        # divided by; solid: alpha = C_eff^-1 beta, the effective CTEs;
        # plate: beta = [N11T N22T N12T M11T M22T M12T] of the ABD law
        beta_eff = a_ref * np.asarray(tcase["row"], float) / float(omega)
        cte_eff = np.linalg.solve(np.asarray(C_eff, float), beta_eff)
        cte_rec = _thermal_reciprocity(tcase["row"], tcase["col"])
    elif cte_asked:
        # `cte` mentioned with every value zero: six zeros, no solve
        beta_eff, cte_eff, cte_rec = np.zeros(6), np.zeros(6), 0.0
    cond = None
    if K_cond is not None:
        # the conduction problem on the node map, the pinned node (or the
        # boundary nodes) and the SG measure of the elastic solve
        from .sg_thermal import conduction_homo
        cond = conduction_homo(
            None if mixed else x_end, None if mixed else dphi_dxi_qnp,
            None if mixed else W_q, K_cond,
            None if mixed else periodic_cells_en, n_unique // 3,
            float(omega), n_sg,
            bdofs=None if bdofs is None else np.unique(
                np.asarray(bdofs, np.int64) // 3),
            batches=bat if mixed else None)
        print(" conduction: effective conductivity in %.2f s (%d unknowns)"
              % (cond["time"], n_unique // 3))

    if not mixed:
        r = {"C_eff": np.asarray(C_eff), "V0": V0_matrix, "C_ess": C_ess,
             "x_end": x_end, "phi_qn": phi_qn,
             "dphi_dxi_qnp": dphi_dxi_qnp,
             "W_q": W_q, "periodic_cells_en": periodic_cells_en,
             "n_sg": n_sg, "n_model": n_model, "omega": float(omega),
             "boundary": boundary,
             "n_boundary_nodes": 0 if bdofs is None else len(bdofs)//3,
             "sc": sc}
    else:
        # the per-mesh arrays become PER-BATCH LISTS (same batch order
        # everywhere); sg_dehom loops them and concatenates flat clouds
        r = {"C_eff": np.asarray(C_eff), "V0": V0_matrix,
             "C_ess": [b["C_ess"] for b in bat],
             "x_end": [b["x_end"] for b in bat],
             "phi_qn": [b["phi_qn"] for b in bat],
             "dphi_dxi_qnp": [b["dphi_dxi_qnp"] for b in bat],
             "W_q": [b["W_q"] for b in bat],
             "periodic_cells_en": [b["periodic_cells"] for b in bat],
             "batch_nn": [b["nn"] for b in bat],
             "batch_idx": [np.asarray(b["idx"]) for b in bat],
             "n_sg": n_sg, "n_model": n_model, "omega": float(omega),
             "boundary": boundary,
             "n_boundary_nodes": 0 if bdofs is None else len(bdofs)//3,
             "sc": sc}
    # the frames C_ess was built with (solver order, global element
    # order), or None -- from the file or from the elem_rotation=
    # argument, so the D route's --material rotates into the SAME frames
    # (sg_dehom.material_frame_fields); the beam dict carries its own
    r["elem_rotation"] = (None if elem_rotation is None else
                          np.asarray(elem_rotation, float).reshape(-1, 9))
    # and the ply angle each material's C was rotated by (the angles=
    # argument or the blocks; the beam branch above stores the same)
    r["ply_angles"], r["ply_angles_as_given"] = ply_angles_used(
        sc, material_param, angles)
    if cond is not None:
        r["k_eff"] = np.asarray(cond["k_eff"], float)
        r["conduction_time"] = float(cond["time"])
    if cte_asked and n_model == 3:
        r["beta_eff"], r["cte_eff"] = beta_eff, cte_eff
        r["cte_reciprocity"] = cte_rec
    elif cte_asked:
        # the classical plate law; the shear-refined branch below extends
        # it to the Reissner-Mindlin law
        r["thermal"] = r["thermal_classical"] = _thermal_law(
            "plate", C_eff, beta_eff, cte_rec)

    if shear_refined:
        # (the model/shear_refined guard lives at the top of the function)
        # the l-blocks integrate basis VALUE products -> degree 2p+2
        #
        # consistent nodal loads of a UNIT face pressure on the top and
        # bottom SG faces, for the qt6/qb6 load-recovery ladder.  Signs
        # follow msg_rm_plate's Lt/Lb (-1 top w3, +1 bottom w3): a
        # positive pressure pushes INTO each face.  /omega matches the
        # ladder_blocks normalization.  Single-batch SGs of ANY
        # dimension: 1-D faces are the two end NODES (weight 1, omega =
        # 1 -- exactly rm_plate_1D's Lt/Lb), 2-D faces are the top and
        # bottom EDGES (trapezoid weights = the exact consistent load
        # of linear edges on a flat face), 3-D faces are the two
        # thickness FACES (_plate_face_loads_3d facet integrals).
        # Periodic in-plane nodes scatter to one master dof, which is
        # exactly the tiled-face integral.
        f_faces = None
        node_y2 = None
        if not mixed and recovery:
            pts2 = np.asarray(points)[:, :n_sg]
            red_of = np.full(pts2.shape[0], -1, dtype=np.int64)
            red_of[np.asarray(cells, dtype=np.int64).ravel()] = \
                np.asarray(periodic_cells_en).ravel()
            # reduced-node THICKNESS coordinate (always the LAST SG
            # coordinate) for the V2 detilt -- periodic partners share
            # it, so scatter order is immaterial
            thick = pts2[:, n_sg - 1]
            node_y2 = np.zeros(n_unique // 3)
            node_y2[red_of] = thick
            ftol = 1e-6 * float(max(np.ptp(pts2[:, k])
                                    for k in range(n_sg)))
            _assert_thickness_axis_free(pts2, red_of, n_sg, ftol)
            f_faces = np.zeros((n_unique, 2))
            # SIGNS: solve_constrained negates its rhs internally, so
            # the stored columns are the NEGATIVE of the physical load
            # (top +, bottom -); calibrated against the flat-laminate
            # closed-form sigma33 profile (-q at the top face, 0 at
            # the bottom).
            for col, (yf, sgn) in enumerate(
                    ((thick.max(), 1.0), (thick.min(), -1.0))):
                if n_sg == 3:
                    nid, wgt = _plate_face_loads_3d(
                        pts2, np.asarray(cells, dtype=np.int64), yf,
                        ftol)
                else:
                    nid = np.where(np.abs(thick - yf) < ftol)[0]
                    if n_sg == 1:
                        wgt = np.ones(len(nid))     # the face is a node
                    else:
                        nid = nid[np.argsort(pts2[nid, 0])]
                        if nn[0] in (6, 9) and len(nid) >= 3 \
                                and len(nid) % 2 == 1:
                            # quadratic edge chain corner-mid-corner...:
                            # the P2-consistent (Simpson) load, corners
                            # L/6 + L/6, midside 2L/3 -- the 2-D analog
                            # of the tet10 face rule
                            Le = (pts2[nid[2::2], 0]
                                  - pts2[nid[:-2:2], 0])
                            wgt = np.zeros(len(nid))
                            wgt[0::2][:-1] += Le / 6.0
                            wgt[0::2][1:] += Le / 6.0
                            wgt[1::2] += 2.0 * Le / 3.0
                        else:
                            seg = np.diff(pts2[nid, 0])
                            wgt = np.zeros(len(nid))
                            wgt[:-1] += 0.5 * seg
                            wgt[1:] += 0.5 * seg
                np.add.at(f_faces[:, col], 3 * red_of[nid] + 2,
                          sgn * wgt / float(omega))
        if not mixed:
            phi_hi, dphi_hi, W_hi = fe_tables(n_sg, nn[0], hi=True)
            if solver == "stream":
                from opensg_solid.sg_stream import stream_plate_shear_ladder
                lad = stream_plate_shear_ladder(
                    x_end, dphi_hi, phi_hi, W_hi, C_ess,
                    periodic_cells_en, n_unique, n_sg, float(omega))
                if lad is None:
                    # iter 3 deferred the G ladder (packed hh blocks
                    # exceed RAM): the classical law stands, the .out
                    # stays the 6x6 -- the dummy keys route the writer
                    # to the classical branch below
                    lad = {"G_msg": None, "X": None, "A6": None,
                           "Ustar_rel": float("nan"), "V0": None,
                           "V11": None, "V12": None, "V11bar": None,
                           "V12bar": None}
            else:
                lad = plate_shear_ladder(x_end, dphi_hi, phi_hi, W_hi,
                                         C_ess, periodic_cells_en,
                                         n_unique, n_sg, float(omega),
                                         f_faces=f_faces,
                                         node_y2=node_y2,
                                         amg_ctx=_amg_ctx)
        else:
            hi = [fe_tables(n_sg, b["nn"], hi=True) for b in bat]
            lad = plate_shear_ladder(
                [b["x_end"] for b in bat],
                [h[1] for h in hi], [h[0] for h in hi],
                [h[2] for h in hi],
                [b["C_ess"] for b in bat],
                [b["periodic_cells"] for b in bat],
                n_unique, n_sg, float(omega))
        r["G_msg"] = lad["G_msg"]
        r["X_shear"] = lad["X"]
        r["A6_ladder"] = lad["A6"]
        r["Ustar_rel"] = lad["Ustar_rel"]
        # the ladder triple, in ITS OWN <w> = 0 gauge -- what the Eq. 63
        # refined recovery consumes (sg_dehom).  The classical r["V0"]
        # (pinned-node gauge) cannot feed the Gamma_l VALUE operators.
        r["V0_ladder"] = lad["V0"]
        r["V11"] = lad["V11"]
        r["V12"] = lad["V12"]
        r["V11bar"] = lad["V11bar"]
        r["V12bar"] = lad["V12bar"]
        # the pressure-driven load columns (qt6/qb6 recovery) and the
        # second-order Eq. 64 chains, when the SG shape supports them
        # (2-D, single batch)
        for k in ("V1Lt", "V2Lt", "V1Lb", "V2Lb", "V11barD", "V12barD",
                  "V21", "V22", "V23", "V21t", "V22t", "V23t",
                  "L_faces", "F_unit", "G1_unit", "G2_unit", "V11",
                  "V12"):
            if k in lad:
                r[k] = lad[k]
        # optional tau reaction of the load columns -- see the q_reaction
        # docstring (the flag arrives from the .ff via the cli, never
        # from the yaml).  A6/G above are already final: the load columns
        # feed the recovery only, so this re-solves just that block.
        if not recovery and q_reaction is None:
            # homogenization-only: no load columns exist, so the
            # reaction choice (a LOADING-side, dehom-time concern)
            # is moot -- resolve it silently when D runs
            q_reaction = "uniform"
        if q_reaction is None:
            # AUTO default: the uniform (<w> = 0 KKT) reaction is exact
            # for cells HOMOGENEOUS in-plane (and is what the 1-D/2-D
            # closed-form anchors pin); an in-plane-HETEROGENEOUS cell
            # (voids / webs / lattices) needs the tau reaction (the
            # HC_pm45 finding).  Heterogeneity is read off the cell
            # itself: material fill fraction of the bounding box < 1.
            q_reaction = "uniform"
        q_reaction = str(q_reaction).strip().lower()
        if q_reaction == "tau":
            raise ValueError(
                "q_reaction: tau was REMOVED (2026-08-30) -- the"
                " formulation route is the Yu2003 Eq. (35)"
                " multiplier (uniform), the only mode")
        if q_reaction != "uniform":
            raise ValueError("q_reaction must be uniform, got %r"
                             % q_reaction)
        r["q_reaction"] = q_reaction
        r["ABDG"] = None
        if lad["G_msg"] is not None:
            ABDG = np.zeros((8, 8))
            ABDG[:6, :6] = lad["A6"]
            ABDG[6:, 6:] = lad["G_msg"]
            r["ABDG"] = ABDG
            if r.get("thermal") is not None:
                # Reissner-Mindlin: the classical column with zero
                # transverse shear forces, for a temperature uniform in
                # the plane of the plate
                _tc = r["thermal_classical"]
                r["thermal"] = _thermal_law(
                    "plate_rm", ABDG,
                    np.concatenate([_tc["resultants"], [0.0, 0.0]]),
                    _tc["reciprocity"])
    # every OpenSG run writes its timed .out by default (constants: 3-D only)
    r["solve_time"] = _time.perf_counter() - _t0
    _mdl = {2: "msg-solid plate model",
            3: "msg-solid 3D elastic model"}.get(n_model, "msg-solid")
    _bc = ("periodic" if r.get("boundary", "periodic") == "periodic"
           else "aperiodic: w=0 on %d boundary nodes"
                % r["n_boundary_nodes"])
    if n_model == 2 and shear_refined and r.get("ABDG") is not None:
        r["law"] = np.asarray(r["ABDG"])
        r["law_title"] = ("Reissner-Mindlin Stiffness Matrix  "
                          "[N11 N22 N12 M11 M22 M12 Q1 Q2]")
        write_sc_K(base + ".out", r["law"],
                   solve_time=r["solve_time"],
                   model="%s, omega %.8g, %s" % (_mdl, float(r["omega"]),
                                                 _bc),
                   constants=False, name="Reissner-Mindlin",
                   thermal=r.get("thermal"))
    else:
        r["law"] = np.asarray(r["C_eff"])
        r["law_title"] = ("Classical Plate Stiffness Matrix  "
                          "[N11 N22 N12 M11 M22 M12]" if n_model == 2 else
                          "Cauchy Continuum Stiffness Matrix  "
                          "[11 22 33 23 13 12]")
        write_sc_K(base + ".out", r["law"],
                   solve_time=r["solve_time"],
                   model="%s, omega %.8g, %s" % (_mdl, float(r["omega"]),
                                                 _bc),
                   constants=(n_model == 3),
                   name="Classical Plate" if n_model == 2
                        else "Cauchy Continuum",
                   cte=r.get("cte_eff"), thermal=r.get("thermal"),
                   conductivity=r.get("k_eff"))
    _emit_plot()
    return r
