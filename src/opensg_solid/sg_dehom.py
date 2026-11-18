"""sg_dehom.py -- dehomogenization of the general SG engine: the SSDM
Gauss-point recovery kernel (n_model 2/3), the generalized-Timoshenko
beam recovery chain (n_model 1), the public dehom_fields /
plate_dehom_2d entries, and the Gauss exports.

The recovery kernels are verbatim ports of validated references; the
batched SSDM recovery is wrapped in a module-level jit so repeated
dehom calls in one process (and, via the persistent cache, across
processes) do not re-trace.

Output order everywhere: SwiftComp (xx, yy, zz, yz, xz, xy).  The
OpenSG dehom FILES <prefix>.SM/.EM/.U follow the rm_plate_1D
rm_dehom.write_field layout instead -- printed order 11 22 33 12 13 23
via the SGIDX reorder ON WRITE (storage order never changes), rows
x y z + components with the SG coordinates in the last n_sg slots;
SG-axes clouds are written as <prefix>_global.SM/.EM, ply-axes ones as
<prefix>.SM/.EM (export_gauss frame_kind).
dehom_fields is the one-pass entry (strain + stress + fluctuation
displacement); plate_dehom_2d is a two-output view of it.

# ----------------------------------------------------------------------------
# ALL VARIABLES USED IN THIS MODULE  (axis suffixes: e element, n elem-node,
# q quad point, d spatial dim, s Voigt-6, H macro mode)
# ----------------------------------------------------------------------------
# inputs
#   r                   the plate_homo_2d result dict
#   epsilon_bar         (6,) macro plate strain [e11 e22 2e12 k11 k22 2k12]
#                       (n_model 2/3) or the beam strain st [x1 ext, shear2,
#                       shear3, twist, bend2, bend3] (n_model 1)
#   beam_force          (6,) the beam force [F1 F2 F3 M1 M2 M3] (n_model 1
#                       only, the `1:` identifier) -- the other beam driver
# working (SSDM kernel, n_model 2/3)
#   V0_ndH              (N, 3, H) element fluctuation modes;  x_nd (N, d)
#   C_ss                (6, 6);  J_qdp, G_qpd, dphi_dx_qnd  geometry
#   dx_qn, dy_qn, dz_qn (Q, N) gradient rows
#   Gamma_h_S_V0_qsH    (Q, 6, H) fluctuation strain modes
#   Ge_sH               (Q, 6, H) macro map;  Strain_Concentration_qsH
# working (beam chain, n_model 1; the msg-shell procedure,
#          opensg_shell/kernels/msg_dehom.py:_macro_recovery)
#   Comp_srt            (6, 6) = C_eff^-1;  st_m (4,) classical part of st
#   F0                  (6,) the beam force seeding the chain (= beam_force,
#                       or C_eff @ st for a strain driver)
#   R1                  (6, 6) the FIXED equilibrium operator recov(e1):
#                       F' = R1 F (M2' = F3, M3' = -F2), R1 @ R1 = 0
#   dF1, dF2, dF3       (6,) x1-derivatives of the force, dF_k+1 = R1 dF_k
#   s1, s2, s3          (6,) their strains Comp_srt @ dF_k
#   eps, eps1, eps2     (4,) classical state [eps11 k1 k2 k3] and its first
#                       and second x1-derivatives, Q-corrected (eps2 = 0)
#   w_1, w1s_1, w1s_2, w_2   (N_primal,) V0 eps, V1 eps1, V1 eps2, V0 eps1
#   dehomo_data         {dphi_dx (E,Q,N,d), Ge (E,Q,6,4), dV_q (E,Q)}
#   dof_map             (E, N*3) dof routing;  uh_1/ul_1/ul_2/uh_2 (E, N, 3)
#   eps_Eb, eps_Timo    (E, Q, 6) zeroth-order / first-order strain parts
#   C_q                 (E, Q, 6, 6) the assembly stiffness C_ess
# working (material frame)
#   M_e3, T_sig         (E, 3, 3) element frames (rows e1 e2 e3, solver
#                       components) / (E, 6, 6) Voigt stress transforms
# outputs
#   Gamma_qs / Gam      (E, Q, 6) strain;  Sigma_qs / Sig (E, Q, 6) stress
#   U_eqd               (E, Q, 3) FLUCTUATION-ONLY displacement at the
#                       Gauss points (2/3: V0 @ eps; beam: w_1 + w1s_1,
#                       the zeroth- plus first-order warping)
#   coords, xyz         (E*Q, d) Gauss coordinates; padded x y z columns
#   SGIDX, ORDER        SwiftComp storage -> 11 22 33 12 13 23 print map
#   <prefix>.txt/.vtk   the Gauss table + point-cloud exports
#   <prefix>.SM/.EM/.U  the OpenSG dehom files (rm_dehom layout; .SM/.EM
#                       take the _global tag for SG-axes clouds)
# ----------------------------------------------------------------------------
"""
import os
import re
from functools import partial
from typing import Any, Dict, Optional, Sequence

import numpy as np

import jax
import jax.numpy as jnp

from fe_jax.setup import transform_global_unraveled_to_element_node


# --------------------------------------------------------------- dehom kernel
def _element_dehomo_kernel(
    V0_ndH: jnp.ndarray, x_nd: jnp.ndarray, C_ss: jnp.ndarray,
    dphi_dxi_qnp: jnp.ndarray, phi_qn: jnp.ndarray,
    epsilon_bar_H: jnp.ndarray, n_model: int, n_sg: int
):
    """Single-element Gauss-point recovery: local strain
    (Gamma_h V0 + Ge) @ epsilon_bar and its stress C @ strain.

    In:
        V0_ndH: (N, 3, H) element fluctuation modes, H = 6 for
            plate/solid, 4 for beam macro modes.
        x_nd: (N, d) element node coordinates, d = SG dimension.
        C_ss: (6, 6) element stiffness.
        dphi_dxi_qnp: (Q, N, p) parametric basis gradients.
        phi_qn: (Q, N) basis values.
        epsilon_bar_H: (H,) macro strain state.
        n_model: 1 beam / 2 plate / 3 solid.
        n_sg: SG spatial dimension.
    Out:
        Gamma_qs: (Q, 6) local strain, SwiftComp order.
        Sigma_qs: (Q, 6) local stress, SwiftComp order.
    Gradients are zero-padded so a d-dim SG occupies the LAST d slots
    of (x, y, z).
    """
    J_qdp = jnp.einsum("nd,qnp->qdp", x_nd, dphi_dxi_qnp)
    G_qpd = jnp.linalg.inv(J_qdp)
    dphi_dx_qnd = jnp.einsum("qpd,qnp->qnd", G_qpd, dphi_dxi_qnp)

    Q, N, _ = dphi_dx_qnd.shape
    zeros_qn = jnp.zeros((Q, N), dtype=dphi_dx_qnd.dtype)
    if x_nd.shape[1] == 1:
        dphi_dx_qnd = jnp.stack([zeros_qn, zeros_qn, dphi_dx_qnd[..., 0]],
                                axis=-1)
    elif x_nd.shape[1] == 2:
        dphi_dx_qnd = jnp.stack([zeros_qn, dphi_dx_qnd[..., 0],
                                 dphi_dx_qnd[..., 1]], axis=-1)

    dx_qn, dy_qn, dz_qn = (dphi_dx_qnd[..., 0], dphi_dx_qnd[..., 1],
                           dphi_dx_qnd[..., 2])
    V0_x_nH, V0_y_nH, V0_z_nH = (V0_ndH[:, 0, :], V0_ndH[:, 1, :],
                                 V0_ndH[:, 2, :])
    eps_xx_fluct_qH = dx_qn @ V0_x_nH
    eps_yy_fluct_qH = dy_qn @ V0_y_nH
    eps_zz_fluct_qH = dz_qn @ V0_z_nH
    eps_yz_fluct_qH = (dy_qn @ V0_z_nH) + (dz_qn @ V0_y_nH)
    eps_xz_fluct_qH = (dx_qn @ V0_z_nH) + (dz_qn @ V0_x_nH)
    eps_xy_fluct_qH = (dx_qn @ V0_y_nH) + (dy_qn @ V0_x_nH)
    Gamma_h_S_V0_qsH = jnp.stack([
        eps_xx_fluct_qH, eps_yy_fluct_qH, eps_zz_fluct_qH,
        eps_yz_fluct_qH, eps_xz_fluct_qH, eps_xy_fluct_qH], axis=1)

    x_qd = jnp.dot(phi_qn, x_nd)
    if n_model == 3:
        Ge_sH = jnp.eye(6)
        Strain_Concentration_qsH = Gamma_h_S_V0_qsH + Ge_sH[None, :, :]
    elif n_model == 2:
        mask_ones_2d = (jnp.zeros((6, 6)).at[0, 0].set(1.0)
                        .at[1, 1].set(1.0).at[5, 2].set(1.0))
        mask_y3_2d = (jnp.zeros((6, 6)).at[0, 3].set(1.0)
                      .at[1, 4].set(1.0).at[5, 5].set(1.0))
        y3_q = x_qd[:, n_sg - 1]
        Ge_sH = (mask_ones_2d[None, :, :]
                 + mask_y3_2d[None, :, :] * y3_q[:, None, None])
        Strain_Concentration_qsH = Gamma_h_S_V0_qsH + Ge_sH
    else:
        mask_ones_1d = jnp.zeros((6, 4)).at[0, 0].set(1.0)
        mask_y2 = jnp.zeros((6, 4)).at[0, 3].set(-1.0).at[4, 1].set(1.0)
        mask_y3_1d = jnp.zeros((6, 4)).at[0, 2].set(1.0).at[5, 1].set(-1.0)
        y3_q = x_qd[:, n_sg - 1]
        y2_q = (jnp.zeros_like(x_qd[:, 0]) if n_sg == 1
                else x_qd[:, n_sg - 2])
        Ge_sH = (mask_ones_1d[None, :, :]
                 + mask_y2[None, :, :] * y2_q[:, None, None]
                 + mask_y3_1d[None, :, :] * y3_q[:, None, None])
        Strain_Concentration_qsH = Gamma_h_S_V0_qsH + Ge_sH

    Gamma_qs = jnp.einsum("qij,j->qi", Strain_Concentration_qsH,
                          epsilon_bar_H)
    Sigma_qs = jnp.einsum("ij, qj -> qi", C_ss, Gamma_qs)
    return Gamma_qs, Sigma_qs


@partial(jax.jit, static_argnames=["n_sg"])
def _v2_batch(periodic_cells_en, V0lad, V11bar, V12bar, x_end, C_ess,
              dphi_dxi_qnp, phi_qn, dE1, dE2, n_sg):
    """The Eq. 63 first-order refined ADDITION to the plate recovery:

        dGam = Gamma_h (V11bar dE1 + V12bar dE2)
             + Gamma_l1 (V0lad dE1) + Gamma_l2 (V0lad dE2)

    with the strain-derivative drivers dE1/dE2 (d eps / d x_a, the
    plate measures [e11 e22 2e12 k11 k22 2k12],a) and the ladder's own
    <w> = 0-gauged warping triple -- Gamma_l consumes warping VALUES,
    so the pinned-node classical V0 gauge cannot be substituted.
    Gamma_l1 places the value components per the rm_plate_1D _grad_ops
    rows (e11 <- w1, 2g13 <- w3, 2g12 <- w2), Gamma_l2 (e22 <- w2,
    2g23 <- w3, 2g12 <- w1); Gamma_h is the padded SG strain operator
    of the classical kernel.  Zero drivers -> zero addition (the
    recovery is linear in its drivers).

    In:
        periodic_cells_en: (E, N) periodic connectivity.
        V0lad, V11bar, V12bar: (n_unique, 6) ladder warping columns.
        x_end: (E, N, d); C_ess: (E, 6, 6).
        dphi_dxi_qnp: (Q, N, p); phi_qn: (Q, N).
        dE1, dE2: (6,) strain derivatives.
        n_sg: static SG dimension.
    Out:
        dGam_eqs, dSig_eqs: (E, Q, 6), SwiftComp order
        (xx, yy, zz, yz, xz, xy)."""
    gather = jax.vmap(transform_global_unraveled_to_element_node,
                      in_axes=(None, 1, None), out_axes=-1)
    # element warping fields, contracted with the drivers up front
    V0_endH = gather(periodic_cells_en, V0lad, 3)      # (E, N, 3, 6)
    V11_endH = gather(periodic_cells_en, V11bar, 3)
    V12_endH = gather(periodic_cells_en, V12bar, 3)
    wh_end = (jnp.einsum("ends,s->end", V11_endH, dE1)
              + jnp.einsum("ends,s->end", V12_endH, dE2))
    wl1_end = jnp.einsum("ends,s->end", V0_endH, dE1)
    wl2_end = jnp.einsum("ends,s->end", V0_endH, dE2)
    return jax.vmap(_elem_chain, in_axes=(0, 0, 0, 0, 0, None, None))(
        wh_end, wl1_end, wl2_end, x_end, C_ess, dphi_dxi_qnp, phi_qn)


def _elem_chain(wh_nd, wl1_nd, wl2_nd, x_nd, C_ss, dphi_dxi_qnp,
                phi_qn):
    """ONE element of a refined-recovery chain: Gamma_h of the
    contracted GRADIENT-use field wh + Gamma_l1/Gamma_l2 of the
    contracted VALUE-use fields wl1/wl2, then stress.  Shared by the
    Eq. 63 first-order (_v2_batch), the qt6/qb6 load ladder
    (_vq_batch) and the Eq. 64-66 chains (_v266_batch) -- the callers
    differ only in HOW the fields are contracted from their columns.

    In:  wh_nd/wl1_nd/wl2_nd (N, 3); x_nd (N, d); C_ss (6, 6);
         dphi_dxi_qnp (Q, N, p); phi_qn (Q, N)
    Out: dGam_qs, dSig_qs (Q, 6), SwiftComp order."""
    J_qdp = jnp.einsum("nd,qnp->qdp", x_nd, dphi_dxi_qnp)
    G_qpd = jnp.linalg.inv(J_qdp)
    dphi_dx_qnd = jnp.einsum("qpd,qnp->qnd", G_qpd, dphi_dxi_qnp)
    Q, N, _ = dphi_dx_qnd.shape
    z_qn = jnp.zeros((Q, N), dtype=dphi_dx_qnd.dtype)
    if x_nd.shape[1] == 1:
        dphi_dx_qnd = jnp.stack(
            [z_qn, z_qn, dphi_dx_qnd[..., 0]], axis=-1)
    elif x_nd.shape[1] == 2:
        dphi_dx_qnd = jnp.stack(
            [z_qn, dphi_dx_qnd[..., 0], dphi_dx_qnd[..., 1]], axis=-1)
    dx_qn, dy_qn, dz_qn = (dphi_dx_qnd[..., 0], dphi_dx_qnd[..., 1],
                           dphi_dx_qnd[..., 2])
    gx, gy, gz = wh_nd[:, 0], wh_nd[:, 1], wh_nd[:, 2]
    Gh_qs = jnp.stack([
        dx_qn @ gx, dy_qn @ gy, dz_qn @ gz,
        (dy_qn @ gz) + (dz_qn @ gy),
        (dx_qn @ gz) + (dz_qn @ gx),
        (dx_qn @ gy) + (dy_qn @ gx)], axis=1)
    u1_qd = jnp.einsum("qn,nd->qd", phi_qn, wl1_nd)
    u2_qd = jnp.einsum("qn,nd->qd", phi_qn, wl2_nd)
    z_q = jnp.zeros_like(u1_qd[:, 0])
    Gl_qs = jnp.stack([
        u1_qd[:, 0], u2_qd[:, 1], z_q,
        u2_qd[:, 2], u1_qd[:, 2],
        u1_qd[:, 1] + u2_qd[:, 0]], axis=1)
    dGam_qs = Gh_qs + Gl_qs
    dSig_qs = jnp.einsum("ij,qj->qi", C_ss, dGam_qs)
    return dGam_qs, dSig_qs


@partial(jax.jit, static_argnames=["n_sg"])
def _v266_batch(periodic_cells_en, V0lad, V11bar, V12bar, V11barD,
                V12barD, V21, V22, V23, V21t, V22t, V23t,
                x_end, C_ess, dphi_dxi_qnp, phi_qn,
                dE1, dE2, d11, d12, d22, n_sg):
    """The SECOND-ORDER Eq. 64-66 refined recovery -- the two-chain
    kernel of rm_plate_1D._warp_terms / msgrm_strain_at_depth on the
    general SG assembly:

      chain A (in-plane stress rows):
        w   = V11bar dE1 + V12bar dE2 + V21 d11 + V22 d12 + V23 d22
        g1  = V0 dE1 + V11barA d11 + V12barA d12
        g2  = V0 dE2 + V11barA d12 + V12barA d22
      chain B (rows 33/23/13):
        w_t = ... V21t/V22t/V23t ...;  g_at with the RAW V1bar columns

    THE TWO CHAINS ARE NOW FED IDENTICAL COLUMNS (2026-09-01, the TPMS
    correction).  Chain A used to take DETILTED columns -- an implicit
    stand-in for the R -> eps conversion, applied to the in-plane rows
    only.  Yu Eq. 50 now does that conversion explicitly, ON THE
    DRIVERS, before this kernel is reached, so detilting here as well
    would apply it twice.  The caller passes the raw V1bar/V2t bank
    into both slots, which makes the row split below a no-op and leaves
    this kernel's arithmetic untouched; the structure is kept only so
    it still reads against Yu's text.  Do NOT reintroduce a detilted
    bank in the A slots.

      dGam/dSig rows (11, 22, 12) from chain A, rows 2:5
      (33, 23, 13 -- the same slice in this kernel's SwiftComp order)
      from the T-chain, exactly msg_rm_plate lines 624-630.

    With zero second-order drivers both chains collapse to the Eq. 63
    first-order term and the split is a no-op (matches _v2_batch).
    The element kernel is _v2_batch's `one` body verbatim.

    In:  periodic_cells_en (E, N); the ladder/V2 column blocks
         (n_unique, 6) each; x_end (E, N, d); C_ess (E, 6, 6);
         dphi_dxi_qnp (Q, N, p); phi_qn (Q, N); dE1/dE2/d11/d12/d22
         (6,) drivers; n_sg static.
    Out: dGam_eqs, dSig_eqs (E, Q, 6), SwiftComp order."""
    gather = jax.vmap(transform_global_unraveled_to_element_node,
                      in_axes=(None, 1, None), out_axes=-1)
    g = {k: gather(periodic_cells_en, v, 3) for k, v in
         (("V0", V0lad), ("b1", V11bar), ("b2", V12bar),
          ("d1", V11barD), ("d2", V12barD),
          ("21", V21), ("22", V22), ("23", V23),
          ("21t", V21t), ("22t", V22t), ("23t", V23t))}
    con = lambda G_, v: jnp.einsum("ends,s->end", G_, v)   # noqa: E731
    whD = (con(g["b1"], dE1) + con(g["b2"], dE2) + con(g["21"], d11)
           + con(g["22"], d12) + con(g["23"], d22))
    g1D = con(g["V0"], dE1) + con(g["d1"], d11) + con(g["d2"], d12)
    g2D = con(g["V0"], dE2) + con(g["d1"], d12) + con(g["d2"], d22)
    whT = (con(g["b1"], dE1) + con(g["b2"], dE2) + con(g["21t"], d11)
           + con(g["22t"], d12) + con(g["23t"], d22))
    g1T = con(g["V0"], dE1) + con(g["b1"], d11) + con(g["b2"], d12)
    g2T = con(g["V0"], dE2) + con(g["b1"], d12) + con(g["b2"], d22)

    run = jax.vmap(_elem_chain, in_axes=(0, 0, 0, 0, 0, None, None))
    GamD, SigD = run(whD, g1D, g2D, x_end, C_ess, dphi_dxi_qnp, phi_qn)
    GamT, SigT = run(whT, g1T, g2T, x_end, C_ess, dphi_dxi_qnp, phi_qn)
    # ROW SPLIT: rows 2:5 (33, 23, 13) from chain B.  A NO-OP whenever
    # one bank is passed into both slots -- what the corrected
    # composition does; see this function's docstring.
    dGam = GamD.at[:, :, 2:5].set(GamT[:, :, 2:5])
    dSig = SigD.at[:, :, 2:5].set(SigT[:, :, 2:5])
    return dGam, dSig


@partial(jax.jit, static_argnames=["n_sg"])
def _vq_batch(periodic_cells_en, V1L, V2L, x_end, C_ess,
              dphi_dxi_qnp, phi_qn, q6, n_sg):
    """The PRESSURE-DRIVEN recovery addition of ONE face -- the qt6/qb6
    term of rm_plate_1D._warp_terms, on the general SG assembly:

        dGam = Gamma_h (V1L q + V2L [q,1 q,2 q,11 q,12 q,22])
             + Gamma_l1 (V1L q,1) + Gamma_l2 (V1L q,2)

    with q6 = [q, q,1, q,2, q,11, q,12, q,22] of that face's pressure.
    For a UNIFORM pressure only the Gamma_h V1L q term is nonzero.  The
    element kernel is _v2_batch's `one` body verbatim (kept in sync by
    hand -- the gated function is not refactored).

    In:
        periodic_cells_en: (E, N) periodic connectivity.
        V1L: (n_unique,) that face's first-order load column.
        V2L: (n_unique, 5) its second-order quintet.
        x_end: (E, N, d); C_ess: (E, 6, 6).
        dphi_dxi_qnp: (Q, N, p); phi_qn: (Q, N).
        q6: (6,) the face pressure and its in-plane derivatives.
        n_sg: static SG dimension.
    Out:
        dGam_eqs, dSig_eqs: (E, Q, 6), SwiftComp order."""
    gather = jax.vmap(transform_global_unraveled_to_element_node,
                      in_axes=(None, 1, None), out_axes=-1)
    VL_end = gather(periodic_cells_en, V1L[:, None], 3)[..., 0]
    V2_end5 = gather(periodic_cells_en, V2L, 3)
    wh_end = VL_end * q6[0] + jnp.einsum("ends,s->end", V2_end5, q6[1:])
    wl1_end = VL_end * q6[1]
    wl2_end = VL_end * q6[2]
    return jax.vmap(_elem_chain, in_axes=(0, 0, 0, 0, 0, None, None))(
        wh_end, wl1_end, wl2_end, x_end, C_ess, dphi_dxi_qnp, phi_qn)


@partial(jax.jit, static_argnames=["n_model", "n_sg"])
def _dehom_batch(periodic_cells_en, V0, x_end, C_ess, dphi_dxi_qnp,
                 phi_qn, epsilon_bar, n_model, n_sg):
    """All-element SSDM recovery (vmap of _element_dehomo_kernel),
    jitted once per (shape, n_model, n_sg); epsilon_bar is traced, so
    new load cases reuse the compiled kernel.

    In:
        periodic_cells_en: (E, N) periodic connectivity.
        V0: (n_unique, H) fluctuation solution.
        x_end: (E, N, d) element-node coordinates.
        C_ess: (E, 6, 6) per-element stiffness.
        dphi_dxi_qnp: (Q, N, p) parametric basis gradients.
        phi_qn: (Q, N) basis values.
        epsilon_bar: (H,) macro strain state.
        n_model, n_sg: static ints (1/2/3 model; SG dimension).
    Out:
        Gamma_eqs: (E, Q, 6) strain, SwiftComp order.
        Sigma_eqs: (E, Q, 6) stress, SwiftComp order.
    """
    get_element_V0 = jax.vmap(transform_global_unraveled_to_element_node,
                              in_axes=(None, 1, None), out_axes=-1)
    V0_endH = get_element_V0(periodic_cells_en, V0, 3)
    batched = jax.vmap(_element_dehomo_kernel,
                       in_axes=(0, 0, 0, None, None, None, None, None))
    return batched(V0_endH, x_end, C_ess, dphi_dxi_qnp, phi_qn,
                   epsilon_bar, n_model, n_sg)


# ------------- beam recovery chain (the msg-shell procedure, n_model 1)
# The generalized-Timoshenko recovery of a prismatic, untwisted beam SG
# without distributed load: the procedure of the msg-shell route
# (opensg_shell/kernels/msg_dehom.py:_macro_recovery, :55-95, and
# recover_shell_strains, :126-159) on the solid section's own fields --
#   F' = R1 F with the FIXED R1 = recov(e1), the linear 1-D equilibrium
#        (F1' = F2' = F3' = M1' = 0, M2' = F3, M3' = -F2), so F'' = 0
#   eps = st[0,3,4,5] + Q gamma',  eps' = (C^-1 F')[0,3,4,5] + Q gamma''
#   w = V0 eps + V1 eps',  w' = V0 eps' + V1 eps''
#   Gamma = Ge eps + Gamma_h w + Gamma_l w',  sigma = C_ess Gamma
# The zeroth-order part (Ge eps + Gamma_h V0 eps) is the classical
# recovery; the first-order correction (Gamma_h V1 eps' + Gamma_l V0
# eps') carries the transverse shear (int s12 = F2, int s13 = F3).
# V1 solves D_hh V1 = -P b = P (D_hl^T V0 + D_le - D_hl V0), P = I -
# Dc (Psi^T Dc)^-1 Psi^T (sg_homo.prepare_v1_rhs, :918-925).  OUT OF
# SCOPE: distributed loads (F' = R1 F - f) and initial twist/curvature
# (R = recov(k) plus the Gamma_R terms).
#
# The field integrates to [F2, F3] exactly and to [F1 M1 M2 M3] = F_cl +
# Delta F_cl, Delta F_cl = -A (I - QQ^T) A^-1 B A^-1 Q F_s (A = C_eff_EB,
# B = B_tim; beam_expected_resultants).  Delta F_cl belongs to this
# procedure -- VABS 4.1 and the msg-shell route recover the same field --
# not to the section: it changes with the section origin (the same load on
# the same section meshed about another origin gives another Delta F_cl
# and another field), while a 3-D solution of the prismatic beam closes
# every resultant at every section.  It vanishes when the shear does not
# couple to the classical channels (a doubly symmetric section).
_E1_BEAM = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])     # the x1 unit state
_Q_BEAM = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, -1.0], [1.0, 0.0]])
_CL_BEAM = np.array([0, 3, 4, 5])          # classical slots of the 6-state
# st and F0 handed to compute_fluctuations_gpu must be ONE state: the
# normwise backward error ||F0 - Deff st|| / (||Deff|| ||st||) of an LU
# solve with partial pivoting of the 6x6 is at most gamma_3n (1 + 2 (n^2 -
# n) rho_n), rho_n <= 2^(n-1) (Higham, Accuracy and Stability of Numerical
# Algorithms, 2nd ed., Thm 9.4 and Lemma 9.6), n = 6: 3.8e-12; the product
# F0 = Deff st of the strain driver stays below gamma_n = 6.7e-16
_U_RND = 0.5 * np.finfo(float).eps
_GAMMA = lambda k: k * _U_RND / (1.0 - k * _U_RND)        # noqa: E731
# (+ 2 gamma_(n+1): the rounding of the residual's own evaluation)
_ST_F0_TOL = _GAMMA(18) * (1.0 + 2.0 * 30 * 2.0 ** 5) + 2.0 * _GAMMA(7)
# a per-element frame read from rows written to 6 decimals (opensg_shell's
# msh_to_yaml writes %.6f) is off a rotation by |E_ij| <= 5e-7 per entry,
# so |M M^T - I| <= 2 sqrt(3) 5e-7 + 3 (5e-7)^2 = 1.7321e-6 (M = R + E,
# |(R E^T)_ij| <= |r_i| |e_j| <= sqrt(3) 5e-7): the D route accepts that
# and refuses a frame further from a rotation
_FRAME_ROUND = 0.5e-6
_FRAME_TOL = 2.0 * np.sqrt(3.0) * _FRAME_ROUND + 3.0 * _FRAME_ROUND ** 2


@jax.jit
def build_recovery_matrix(st):
    """6x6 equilibrium operator recov(s) of the recovery chain from the 6
    state components (Beam_solid.py; entry for entry the shell's
    opensg_shell/kernels/msg_dehom.py:_recov, :42-52).  The chain uses
    it at s = e1 = [1, 0, 0, 0, 0, 0] only: R1 = recov(e1) has exactly
    two nonzeros, R1[4, 2] = +1 (M2' = F3) and R1[5, 1] = -1 (M3' =
    -F2), and R1 @ R1 = 0."""
    s0, s1, s2, s3, s4, s5 = st[0], st[1], st[2], st[3], st[4], st[5]

    R_top_left = jnp.array([
        [0., s5, -s4],
        [-s5, 0., s3],
        [s4, -s3, 0.]
    ])
    R_bottom_left = jnp.array([
        [0., s2, -s1],
        [-s2, 0., s0],
        [s1, -s0, 0.]
    ])
    R_top_right = jnp.zeros((3, 3))
    return jnp.block([
        [R_top_left, R_top_right],
        [R_bottom_left, R_top_left]
    ])


@jax.jit
def _fluctuations_kernel(Deff_srt, st, V0, V1, F0):
    """The jitted body of compute_fluctuations_gpu (arguments and outputs
    there); the public function checks that st and F0 are one state
    first."""
    Comp_srt = jnp.linalg.inv(Deff_srt)
    cl = jnp.asarray(_CL_BEAM)
    Q = jnp.asarray(_Q_BEAM, dtype=jnp.float64)
    st_m = st[cl]

    R1 = build_recovery_matrix(jnp.asarray(_E1_BEAM, dtype=jnp.float64))
    dF1 = R1 @ F0                  # F'   = [0, 0, 0, 0, F3, -F2]
    dF2 = R1 @ dF1                 # F''  = 0
    dF3 = R1 @ dF2                 # F''' = 0
    s1 = Comp_srt @ dF1
    s2 = Comp_srt @ dF2
    s3 = Comp_srt @ dF3

    st_m_final = st_m + Q @ s1[1:3]          # eps
    eps1 = s1[cl] + Q @ s2[1:3]              # eps'
    eps2 = s2[cl] + Q @ s3[1:3]              # eps'' (= 0)

    w_1 = V0 @ st_m_final
    w1s_1 = V1 @ eps1
    w1s_2 = V1 @ eps2
    w_2 = V0 @ eps1
    return w_1, w1s_1, w1s_2, w_2, st_m_final


def compute_fluctuations_gpu(Deff_srt, st, V0, V1, F0):
    """The generalized-Timoshenko recovery chain of the beam (n_model 1)
    D route: the force derivatives by the FIXED operator R1 = recov(e1),
    the Q-corrected classical state and its derivatives, and the four
    warping fields -- the msg-shell procedure
    (opensg_shell/kernels/msg_dehom.py:_macro_recovery) on the solid
    section's V0/V1s:

        dF1 = R1 F0 = [0, 0, 0, 0, F3, -F2]    (M2' = F3, M3' = -F2)
        dF2 = R1 dF1 = 0,  dF3 = R1 dF2 = 0     (R1 @ R1 = 0)
        s_k = Deff_srt^-1 dF_k
        eps  = st[0,3,4,5] + Q s1[1:3]          (k2 -= 2g13', k3 += 2g12')
        eps1 = s1[0,3,4,5] + Q s2[1:3]          (= A^-1 [0, 0, F3, -F2])
        eps2 = s2[0,3,4,5] + Q s3[1:3]          (= 0)
        w_1 = V0 eps     zeroth-order (classical) warping
        w1s_1 = V1 eps1  first-order correction
        w_2 = V0 eps1    x1-derivative of the zeroth-order warping
        w1s_2 = V1 eps2  (= 0)

    with Q = [[0, 0], [0, 0], [0, -1], [1, 0]] and A = C_eff_EB.  The
    chain is seeded with the beam FORCE F0 (dehom_fields passes the `1:`
    force itself, or C_eff @ st for a strain), so it is exactly linear in
    the load, a pure F1/M1/M2/M3 gives dF1 = 0 and the classical field
    exactly, and F2/F3 drive the first-order fields.  Every beam state is
    a valid driver, the transverse shear included.  Prismatic, untwisted,
    no distributed load (F' = R1 F).

    In:
        Deff_srt: (6, 6) Timoshenko stiffness, [eps11, 2g12, 2g13, k1,
            k2, k3] x [F1 F2 F3 M1 M2 M3].
        st: (6,) the beam STRAIN (= Deff_srt^-1 F0).
        V0: (N_primal, 4) zeroth-order warping modes.
        V1: (N_primal, 4) first-order warping modes (Eq. 85 projected).
        F0: (6,) the beam FORCE [F1 F2 F3 M1 M2 M3] seeding the chain.
    Out:
        w_1, w1s_1, w1s_2, w_2: (N_primal,) the warping fields above.
        st_m_final: (4,) eps, the Q-corrected classical state
            [eps11, k1, k2, k3].
    Raises ValueError when st and F0 are not one state: the classical
    part comes from st and the derivatives from F0, so a mismatched pair
    would mix two loads.  Accepted: ||F0 - Deff_srt st|| <= _ST_F0_TOL
    ||Deff_srt|| ||st|| (inf-norms; 3.8e-12, the backward error of an LU
    solve of the 6x6 -- st = np.linalg.solve(Deff_srt, F0) or F0 =
    Deff_srt @ st both pass).
    """
    D = np.asarray(Deff_srt, float)
    s = np.asarray(st, float)
    f = np.asarray(F0, float)
    res = float(np.abs(f - D @ s).max())
    scale = float(np.abs(D).sum(axis=1).max() * np.abs(s).max())
    if not res <= _ST_F0_TOL * scale:
        raise ValueError(
            "compute_fluctuations_gpu: st and F0 are not one state,"
            " ||F0 - Deff_srt st|| = %.3g > %.3g ||Deff_srt|| ||st|| (the"
            " backward error of an LU solve of the 6x6) -- pass st ="
            " np.linalg.solve(Deff_srt, F0), or F0 = Deff_srt @ st for a"
            " strain driver" % (res, _ST_F0_TOL))
    return _fluctuations_kernel(Deff_srt, st, V0, V1, F0)


@partial(jax.jit, static_argnames=['n_model', 'n_sg'])
def recover_gauss_point_fields(
    w_1, w1s_1, w1s_2, w_2, st_m_final,
    dehomo_data, C_ess, reduced_periodic_cells, phi_qn, x_end,
    n_model, n_sg
):
    """Gauss-point strain/stress of the beam chain from the warping
    fields of compute_fluctuations_gpu, in the SG-global frame:

        Gamma = [Gamma_h(w_1) + Ge eps]                    zeroth order
              + [Gamma_h(w1s_1) + Gamma_l(w_2)] + Gamma_l(w1s_2)
                                                           first order
        sigma = C_ess Gamma

    Gamma_h is the in-section gradient; Gamma_l(u) = [u1, 0, 0, 0, u3,
    u2] in storage order (xx yy zz yz xz xy), the x1-derivative of a
    warping entering through its value; Ge = Gamma_eps (Gamma11 = eps11
    + y3 k2 - y2 k3, (2 Gamma12, 2 Gamma13) = k1 (-y3, y2)).  C_ess is
    the ASSEMBLY stiffness -- block angle and per-element frame applied
    once (sg_materials.get_heterogeneous_C_matrix), the law the warping
    fields were solved with -- so no strain is rotated here: the output
    is SG-global, the frame of the plate/3-D recovery.  The element/ply
    frame is material_frame_fields' job.

    In:
        w_1, w1s_1, w1s_2, w_2: (N_primal,) warping displacement
            fields (compute_fluctuations_gpu outputs).
        st_m_final: (4,) Q-corrected classical state [eps11 k1 k2 k3].
        dehomo_data: dict {dphi_dx (E, Q, N, D), Ge (E, Q, 6, H),
            dV_q (E, Q)} from assembly.
        C_ess: (E, 6, 6) or (E, Q, 6, 6) per-element ASSEMBLY
            stiffness (r["C_ess"]).
        reduced_periodic_cells: (E, N) reduced connectivity.
        phi_qn: (Q, N) basis values.
        x_end: (E, N, d) element-node coordinates.
        n_model, n_sg: static ints.
    Out:
        x_q: (E, Q, d) Gauss-point coordinates.
        Gamma: (E, Q, 6) strain, SG-global, engineering shear.
        Sigma: (E, Q, 6) stress = C_ess @ Gamma, SG-global.
    """
    dphi_dx = dehomo_data["dphi_dx"]
    Ge = dehomo_data["Ge"]
    E_elem, Q, N_nodes, D = dphi_dx.shape

    x_q = jnp.einsum("qn,end->eqd", phi_qn, x_end)
    dof_map = ((reduced_periodic_cells * 3).reshape(E_elem, N_nodes, 1)
               + jnp.array([0, 1, 2])).reshape(E_elem, N_nodes * 3)

    uh_1 = w_1[dof_map].reshape(E_elem, N_nodes, 3)
    if n_model == 1:
        ul_1 = w1s_1[dof_map].reshape(E_elem, N_nodes, 3)
        ul_2 = w1s_2[dof_map].reshape(E_elem, N_nodes, 3)
        uh_2 = w_2[dof_map].reshape(E_elem, N_nodes, 3)

    zeros = jnp.zeros_like(dphi_dx[..., 0])
    grad_phi = jnp.stack([zeros, dphi_dx[..., 0], dphi_dx[..., 1]],
                         axis=-1) if D == 2 else dphi_dx

    def compute_eps_h_batch(uh):
        grad_u = jnp.einsum("eni,eqnj->eqij", uh, grad_phi)
        return jnp.stack([grad_u[..., 0, 0], grad_u[..., 1, 1],
                          grad_u[..., 2, 2],
                          grad_u[..., 1, 2] + grad_u[..., 2, 1],
                          grad_u[..., 0, 2] + grad_u[..., 2, 0],
                          grad_u[..., 0, 1] + grad_u[..., 1, 0]], axis=-1)

    def compute_eps_l_batch(ul):
        u_q = jnp.einsum("qn,eni->eqi", phi_qn, ul)
        z_q = jnp.zeros_like(u_q[..., 0])
        return jnp.stack([u_q[..., 0], z_q, z_q, z_q, u_q[..., 2],
                          u_q[..., 1]], axis=-1)

    def compute_eps_e_batch(ue):
        return jnp.einsum("eqip,p->eqi", Ge, ue)

    eps_Eb = compute_eps_h_batch(uh_1) + compute_eps_e_batch(st_m_final)
    eps_Timo = (compute_eps_h_batch(ul_1) + compute_eps_l_batch(uh_2)
                + compute_eps_l_batch(ul_2)) if n_model == 1 \
        else jnp.zeros_like(eps_Eb)

    Gamma = eps_Eb + eps_Timo

    C_q = jnp.repeat(C_ess[:, None, :, :], Q, axis=1) \
        if C_ess.ndim == 3 else C_ess
    Sigma = jnp.einsum("eqij,eqj->eqi", C_q, Gamma)

    return x_q, Gamma, Sigma


# --------- the OpenSG dehom file convention (rm_plate_1D.rm_dehom):
# printed component order 11 22 33 12 13 23, pulled from the SwiftComp
# storage (xx yy zz yz xz xy) via SGIDX -- reorder happens ON WRITE ONLY
SGIDX = {"11": 0, "22": 1, "33": 2, "12": 5, "13": 4, "23": 3}
ORDER = ("11", "22", "33", "12", "13", "23")


def _u_at_gauss(u_flat, cells_en, phi_qn):
    """(E, Q, 3) displacement at the Gauss points from an unraveled
    nodal vector on the (periodic-reduced) node space."""
    u_en = jnp.asarray(u_flat).reshape(-1, 3)[jnp.asarray(cells_en)]
    return np.asarray(jnp.einsum("qn,end->eqd", phi_qn, u_en))


def _element_frames(r: Dict[str, Any]) -> Optional[np.ndarray]:
    """(E, 3, 3) per-element frames of a run, or None for a frameless
    one: rows e1 e2 e3 in the solver's (x1, y2, y3) components, global
    element order -- r["elem_rotation"] (the frames C_ess was built
    with; plate_homo_2d stores them for every model, the beam dict an
    identity tile when the file has none), else the yaml's `orientation`
    block through sg_materials.elem_rotation_from_yaml.

    A frame that is not a proper rotation to the precision of rows written
    with 6 decimals (max |M M^T - I| > _FRAME_TOL = 1.7321e-6, the bound of
    a rotation rounded to 6 decimals; or det M <= 0; or non-finite) is
    REFUSED with ValueError: the D route rotates tensors with it, and only
    a rotation turns a stress into a stress.  The homogenization law is
    never changed by this check."""
    er = r.get("elem_rotation")
    sc = r.get("sc") or {}
    if er is None and sc.get("orientation") is not None:
        from .sg_materials import elem_rotation_from_yaml
        er = elem_rotation_from_yaml(sc["orientation"])
    if er is None:
        return None
    M = np.asarray(er, float).reshape(-1, 3, 3)
    dev = np.abs(np.einsum("eij,ekj->eik", M, M)
                 - np.eye(3)).max(axis=(1, 2))
    det = np.linalg.det(M)
    bad = np.flatnonzero(~(dev <= _FRAME_TOL) | ~(det > 0.0))
    if bad.size:
        e = int(bad[0])
        raise ValueError(
            "per-element frames: %d of %d are not proper rotations (first:"
            " element %d, max |M M^T - I| = %.3g, accepted up to %.4g, the"
            " bound of a rotation written to 6 decimals; det = %.6g) -- the"
            " D route refuses them; write each `orientation` row as an"
            " orthonormal, right-handed triad with at least 6 decimals"
            % (bad.size, len(M), e + 1, dev[e], _FRAME_TOL, det[e]))
    return M


def _beam_dehom(r: Dict[str, Any], epsilon_bar, beam_force):
    """The n_model 1 branch of dehom_fields (driver rules there): the
    generalized-Timoshenko chain (refined: 1) or the classical recovery
    (refined: 0), then the SG-global Gauss fields and U = w_1 + w1s_1.

    In:  r (beam plate_homo_2d dict); epsilon_bar (6,) | None;
         beam_force (6,) | None -- exactly one of the two.
    Out: (Gamma_eqs, Sigma_eqs, U_eqd) np, (E, Q, 6/6/3)."""
    if int(r.get("n_sg", 2)) == 3:
        # the periodic 3-D beam SG solves in the solver order (x1, x2,
        # x3) = (mesh z, mesh x, mesh y): its fields, coordinates and
        # displacements would come out permuted against the mesh, and
        # the 3-D beam recovery has no verification yet
        raise ValueError(
            "a 3-D beam SG has no recovery yet: the periodic 3-D beam SG "
            "(and the solid segment) give the beam law only (run it "
            "without D); recover the local fields on the 2-D section SG "
            "of the same section")
    if (epsilon_bar is None) == (beam_force is None):
        raise ValueError(
            "the beam recovery takes exactly one driver: epsilon_bar (the"
            " strain [x1 ext, shear2, shear3, twist, bend2, bend3]) or"
            " beam_force (the force [F1 F2 F3 M1 M2 M3], the `1:`"
            " identifier)")
    name = "beam_force" if beam_force is not None else "epsilon_bar"
    v = np.asarray(beam_force if beam_force is not None else epsilon_bar,
                   float)
    if v.shape != (6,):
        raise ValueError("n_model=1 dehom takes the 6-component beam %s"
                         " [%s], got shape %s"
                         % (name, "F1 F2 F3 M1 M2 M3"
                            if beam_force is not None else
                            "x1 ext, shear2, shear3, twist, bend2, bend3",
                            v.shape))
    if not np.all(np.isfinite(v)):
        raise ValueError("n_model=1 dehom: %s is not finite: %s"
                         % (name, v))
    _element_frames(r)                 # refuses non-rotation frames
    # _beam_homo_kkt always builds the Timoshenko law; plate_homo_2d
    # records the yaml's refined: switch next to it
    refined = int(r.get("refined", 1))
    if refined == 0:
        # the CLASSICAL (Euler-Bernoulli) model: the 4x4 law A and the
        # zeroth-order warping only -- it carries no transverse shear,
        # so a shear force or strain has no recovery here
        if v[1] != 0.0 or v[2] != 0.0:
            raise ValueError(
                "refined: 0 (Euler-Bernoulli) beam: the classical recovery"
                " carries no transverse shear, so %s = %g, %s = %g is"
                " refused -- homogenize with refined: 1 for the"
                " generalized-Timoshenko recovery"
                % (("F2", v[1], "F3", v[2]) if beam_force is not None
                   else ("2g12", v[1], "2g13", v[2])))
        if beam_force is not None:
            eps = np.linalg.solve(np.asarray(r["C_eff_EB"], float),
                                  v[_CL_BEAM])
        else:
            eps = v[_CL_BEAM]
        eps = jnp.asarray(eps)
        w_1 = jnp.asarray(r["V0"]) @ eps
        w1s_1 = w1s_2 = w_2 = jnp.zeros_like(w_1)
    else:
        C = np.asarray(r["C_eff"], float)
        if beam_force is not None:
            F0 = v                              # the force itself: F' exact
            st = np.linalg.solve(C, F0)
        else:
            st = v
            F0 = C @ st
        w_1, w1s_1, w1s_2, w_2, eps = compute_fluctuations_gpu(
            jnp.asarray(C), jnp.asarray(st), r["V0"], r["V1s"],
            jnp.asarray(F0))
    _, Gam, Sig = recover_gauss_point_fields(
        w_1, w1s_1, w1s_2, w_2, eps, r["dehomo_data"], r["C_ess"],
        r["reduced_periodic_cells"], r["phi_qn"], r["x_end"], 1,
        r["n_sg"])
    U = _u_at_gauss(w_1 + w1s_1, r["reduced_periodic_cells"], r["phi_qn"])
    return np.asarray(Gam), np.asarray(Sig), U


def beam_expected_resultants(r: Dict[str, Any], epsilon_bar=None,
                             beam_force=None):
    """The six resultants [F1 F2 F3 M1 M2 M3] the beam D route's field
    integrates to (int s11, s12, s13, y2 s13 - y3 s12, y3 s11, -y2 s11 over
    the section), from the law alone -- what a reader of the D files gates
    the recovered field against.

    refined: 1, the generalized-Timoshenko chain: [F2, F3] = the applied
    shear exactly and [F1 M1 M2 M3] = F_cl + Delta F_cl,

        Delta F_cl = -A (I - QQ^T) A^-1 B A^-1 Q F_s,

    A = r["C_eff_EB"], B = r["B_tim"], F_s = [F2, F3], Q F_s = [0, 0,
    -F3, F2].  Delta F_cl belongs to the procedure (VABS 4.1 and the
    msg-shell route recover the same field), not to the section: it
    depends on the section origin, and it is zero when the shear does not
    couple to the classical channels.  refined: 0, the classical recovery:
    the applied [F1 M1 M2 M3] exactly (the D route refuses F2/F3).

    In:  r (beam plate_homo_2d dict); exactly one driver, as dehom_fields:
         epsilon_bar (6,) the beam strain or beam_force (6,) the force.
    Out: {"F": (6,) the applied force (C_eff @ st for a strain; refined 0:
         A eps_cl in the classical slots), "dF_cl": (4,) Delta F_cl on
         [F1 M1 M2 M3], "expected": (6,) F with dF_cl added}."""
    if int(r["n_model"]) != 1:
        raise ValueError("beam_expected_resultants: a beam (n_model 1)"
                         " dict, got n_model %d" % int(r["n_model"]))
    if (epsilon_bar is None) == (beam_force is None):
        raise ValueError("beam_expected_resultants takes exactly one"
                         " driver: epsilon_bar or beam_force")
    v = np.asarray(beam_force if beam_force is not None else epsilon_bar,
                   float).reshape(6)
    A = np.asarray(r["C_eff_EB"], float)
    if int(r.get("refined", 1)) == 0:
        F = v.copy()
        if beam_force is None:
            F = np.zeros(6)
            F[_CL_BEAM] = A @ v[_CL_BEAM]
        return {"F": F, "dF_cl": np.zeros(4), "expected": F.copy()}
    F = v.copy() if beam_force is not None else \
        np.asarray(r["C_eff"], float) @ v
    B = np.asarray(r["B_tim"], float)
    P = np.eye(4) - _Q_BEAM @ _Q_BEAM.T
    dF = -A @ (P @ np.linalg.solve(
        A, B @ np.linalg.solve(A, _Q_BEAM @ F[[1, 2]])))
    ex = F.copy()
    ex[_CL_BEAM] += dF
    return {"F": F, "dF_cl": dF, "expected": ex}


# ------------------------------------------------------------- the public API
def dehom_fields(r: Dict[str, Any],
                 epsilon_bar: Sequence[float] = None,
                 dE1: Sequence[float] = None,
                 dE2: Sequence[float] = None,
                 Q: Sequence[float] = None,
                 qt6: Sequence[float] = None,
                 qb6: Sequence[float] = None,
                 dE11: Sequence[float] = None,
                 dE12: Sequence[float] = None,
                 dE22: Sequence[float] = None,
                 dEhi: Dict[str, Sequence[float]] = None,
                 beam_force: Sequence[float] = None):
    """One recovery pass: the Gauss strain/stress AND the fluctuation
    displacement (nothing recomputed -- plate_dehom_2d is a view of the
    same pass).

    BEAM (n_model 1): give exactly ONE driver, as the msg-shell route's
    recover_shell_strains does (opensg_shell/kernels/msg_dehom.py:
    126-131) -- epsilon_bar, the beam strain st [x1 ext, shear2,
    shear3, twist, bend2, bend3] (a `0:` strain or the header
    epsilon_bar; the chain is seeded with F0 = C_eff @ st), or
    beam_force, the force [F1 F2 F3 M1 M2 M3] (the `1:` identifier;
    F0 = beam_force exactly, st = C_eff^-1 F0).  refined: 1 runs the
    generalized-Timoshenko chain (compute_fluctuations_gpu: the
    zeroth-order V0 part plus the first-order V1 correction, F' = R1 F)
    -- every state is a valid driver, F2/F3 and the shear strains
    included, and int s12 = F2, int s13 = F3 exactly, while [F1 M1 M2
    M3] come out as F_cl + Delta F_cl (beam_expected_resultants: the
    procedure's classical excess, as in VABS 4.1, dependent on the
    section origin); refined: 0 runs
    the classical recovery (the 4x4 law, V0 only) and REFUSES a nonzero
    F2/F3 or shear strain.  The fields are SG-global (sigma = C_ess
    Gamma); material_frame_fields rotates them into the ply frames.
    The plate-only drivers below are refused for a beam.  Prismatic,
    untwisted, no distributed load.

    In:  r (plate_homo_2d dict); epsilon_bar as plate_dehom_2d
         (n_model 2/3: required);
         dE1/dE2 (6,) OPTIONAL in-plane derivatives of the plate
         measures (d eps / d x1, d x2) -- when given (plate, refined
         run) the Eq. 63 first-order refined term is ADDED via the
         stored shear-ladder warpings (V0_ladder/V11bar/V12bar); with
         both None the output is the classical recovery, digit-
         identical to before;
         Q (2,) OPTIONAL transverse shear resultants [Q1 Q2] -- when
         given, the recovered sigma_13/sigma_23 profiles are RESCALED
         per SG so their thickness-integrated force (1/omega
         integral sigma_a3 dV) equals Q_a exactly (the rm_dehom
         Q-consistency rule: profile shape from the gradients, carried
         force from the plate solution); skipped for a channel whose
         integral is < 1e-3 of max|Q|.
         qt6/qb6 (6,) OPTIONAL = [q, q,1, q,2, q,11, q,12, q,22] of the
         TOP/BOTTOM face pressure (q positive pushing INTO the face) --
         the rm_plate_1D load-ladder recovery on the 2-D SG: adds the
         pressure-driven local field (sigma33 face content, sigma22
         load content) that no resultant state carries.  Needs the
         V1Lt/V2Lt columns from a refined 2-D plate homogenization.
         dE11/dE12/dE22 (6,) OPTIONAL second in-plane derivatives of
         the plate measures (E,11 E,12 E,22) -- when any is given the
         SECOND-ORDER Eq. 64-66 recovery replaces the first-order term:
         the two V2 chains, fed the SAME raw V1bar/V2t bank since the
         2026-09-01 TPMS correction (Yu Eq. 50 converts R -> eps on the
         drivers instead, so the old in-plane detilt would double it).
         Needs V21..V23t from a refined 2-D plate homogenization.
    Out: (Gamma_eqs, Sigma_eqs, U_eqd) -- (E, Q, 6), (E, Q, 6),
         (E, Q, 3) np.  U is the FLUCTUATION-ONLY displacement at the
         Gauss points (no macro contribution exists for a unit-state SG
         recovery -- the single-station rm_dehom precedent): n_model
         2/3 = V0 @ epsilon_bar (+ V11 dE1 + V12 dE2 on the refined
         path, mean-zero columns); n_model 1 = the recovery chain's
         zeroth + first-order warping fields (w_1 + w1s_1)."""
    if r["n_model"] == 1:
        plate_only = [k for k, v in (
            ("dE1", dE1), ("dE2", dE2), ("Q", Q), ("qt6", qt6),
            ("qb6", qb6), ("dE11", dE11), ("dE12", dE12), ("dE22", dE22),
            ("dEhi", dEhi)) if v is not None]
        if plate_only:
            raise ValueError("%s: plate-only recovery drivers; the beam"
                             " recovery takes epsilon_bar or beam_force"
                             % ", ".join(plate_only))
        return _beam_dehom(r, epsilon_bar, beam_force)
    if beam_force is not None:
        raise ValueError("beam_force is the beam (n_model 1) driver; this"
                         " SG homogenized to n_model %d -- pass"
                         " epsilon_bar" % int(r["n_model"]))
    if epsilon_bar is None:
        raise ValueError("dehom_fields needs epsilon_bar, the macro state"
                         " (6,) of the n_model %d law" % int(r["n_model"]))
    _element_frames(r)                 # refuses non-rotation frames

    second = (dE11 is not None or dE12 is not None or dE22 is not None)
    refined = (dE1 is not None or dE2 is not None or second)
    if refined and r.get("V11bar") is None:
        raise ValueError(
            "strain-derivative recovery needs the shear ladder: run the"
            " homogenization with refined: 1 (plate) so V0_ladder/"
            "V11bar/V12bar are stored")
    if second and r.get("V21") is None:
        raise ValueError(
            "second-order (Eq. 64-66) recovery needs the V2 chains:"
            " a refined single-batch plate homogenization (any SG"
            " dimension) stores V21..V23t; mixed SGs do not carry them"
            " yet")
    if refined:
        d1 = jnp.zeros(6) if dE1 is None else jnp.asarray(dE1, float)
        d2 = jnp.zeros(6) if dE2 is None else jnp.asarray(dE2, float)
    if second:
        d11 = jnp.zeros(6) if dE11 is None else jnp.asarray(dE11, float)
        d12 = jnp.zeros(6) if dE12 is None else jnp.asarray(dE12, float)
        d22 = jnp.zeros(6) if dE22 is None else jnp.asarray(dE22, float)
        # ---- Yu Eq. 50 in DRIVER space (2026-09-01) -----------------
        # The macro state handed in is the REISSNER measure R; Gamma_eps
        # consumes the CLASSICAL measure eps.  Eq. 50 converts them,
        #     eps = R - D_a gamma,a
        # and Eq. 54 -- the equilibrium relation Yu uses to eliminate the
        # strain-measure derivatives -- supplies gamma,a:
        #     G gamma + F_c = D1^T A R,1 + D2^T A R,2 + m
        #  => gamma,a = G^-1 (D1^T A R,1a + D2^T A R,2a)      (m = 0)
        # R,1a and R,2a ARE the second-derivative drivers, so nothing new
        # is needed: no transverse-shear measure, no Q column.  The same
        # correction on the FIRST-derivative drivers would need third
        # derivatives and is one order higher, so it is dropped.
        #
        # This REPLACES the detilt, which existed only as an implicit
        # stand-in for the same conversion (rm_plate_1D._detilt_inplane
        # docstring).  Doing both double-counts; doing neither is worse
        # still.  Measured on the Pagano [0/90/0] s=4 gate against the
        # statically determinate moment (Q1 = 0, so every stage above V0
        # must add ZERO moment): the second-order stage injected 12.31 %
        # of the applied M11 with the detilt, and 0.01 % with this.
        from opensg_solid.sg_homo import (      # call-time: no cycle
            _D1_SG, _D2_SG)
        _A6 = r.get("A6_ladder")
        _G = r.get("G_msg")
        if _A6 is not None and _G is not None:
            A6 = jnp.asarray(_A6, float)[:6, :6]
            Gi = jnp.linalg.inv(jnp.asarray(_G, float))
            D1, D2 = jnp.asarray(_D1_SG), jnp.asarray(_D2_SG)
            g1 = Gi @ (D1.T @ A6 @ d11 + D2.T @ A6 @ d12)
            g2 = Gi @ (D1.T @ A6 @ d12 + D2.T @ A6 @ d22)
            epsilon_bar = (jnp.asarray(epsilon_bar, float)
                           - (D1 @ g1 + D2 @ g2))
            # ---- the SAME conversion on the DERIVATIVE drivers ------
            # Eqs. 63/64/66 are written in the classical measure
            # throughout -- V1 = V11 eps,1 + V12 eps,2 and
            # V2 = V21 eps,11 + V22 eps,12 + V23 eps,22 -- so leaving
            # d1/d2 and d11/d12/d22 as the Reissner R,a / R,ab is a
            # measure mismatch, not a higher-order remainder.  It was
            # dropped on the grounds of being "one order higher", but on
            # this SG the fourth derivative measures ~0.93 of the second
            # (converged to 1.9% between subdiv 3 and 5), so that
            # argument does not hold here.
            #   c,b    = G^-1 (D1^T A R,1b   + D2^T A R,2b)
            #   c,b..  = G^-1 (D1^T A R,1b.. + D2^T A R,2b..)
            #   eps,X  = R,X - (D1 c,1X + D2 c,2X)
            # Mixed partials commute, so a family is looked up by its
            # SORTED multi-index.  c is built from R throughout (Eq. 54
            # is a relation on R), so the raw drivers feed it -- only
            # the drivers handed onward are converted, and the order
            # below matters: epsilon_bar above already consumed the
            # unconverted d11/d12/d22, which is correct.
            if dEhi:
                def _hi(ix):
                    return jnp.asarray(dEhi["".join(sorted(ix))], float)

                def _cd(b, rest):
                    """c,b differentiated by the multi-index `rest`."""
                    return Gi @ (D1.T @ A6 @ _hi("1" + b + rest)
                                 + D2.T @ A6 @ _hi("2" + b + rest))

                _h3 = all(k in dEhi for k in ("111", "112", "122",
                                              "222"))
                _h4 = all(k in dEhi for k in ("1111", "1112", "1122",
                                              "1222", "2222"))
                if _h3:                       # eps,a  (drives V1)
                    d1 = d1 - (D1 @ _cd("1", "1") + D2 @ _cd("2", "1"))
                    d2 = d2 - (D1 @ _cd("1", "2") + D2 @ _cd("2", "2"))
                if _h4:                       # eps,ab (drives V2)
                    d11 = d11 - (D1 @ _cd("1", "11")
                                 + D2 @ _cd("2", "11"))
                    d12 = d12 - (D1 @ _cd("1", "12")
                                 + D2 @ _cd("2", "12"))
                    d22 = d22 - (D1 @ _cd("1", "22")
                                 + D2 @ _cd("2", "22"))
                print(" Eq. 50 on the derivative drivers: first-order"
                      " %s, second-order %s"
                      % ("converted" if _h3 else "SKIPPED (need d3eps)",
                         "converted" if _h4 else "SKIPPED (need d4eps)"))
        else:
            print(" WARNING: Eq. 50 conversion SKIPPED (no A6_ladder/"
                  "G_msg) -- NOT the corrected composition.  The"
                  " second-order in-plane rows fall back to the"
                  " detilt's implicit conversion, which the 2026-09-01"
                  " TPMS correction replaced; rerun from a refined"
                  " (refined: 1) single-batch plate homogenization to"
                  " get the Eq. 50 route.")
    qpairs = [(q6, v1, v2) for q6, v1, v2
              in ((qt6, "V1Lt", "V2Lt"), (qb6, "V1Lb", "V2Lb"))
              if q6 is not None]
    if qpairs and r.get("V1Lt") is None:
        raise ValueError(
            "face-pressure recovery (qt6/qb6) needs the load ladder:"
            " a refined (refined: 1) single-batch plate homogenization"
            " (any SG dimension) stores V1Lt/V2Lt/V1Lb/V2Lb; mixed SGs"
            " do not carry them yet")

    # a MIXED SG stores the per-mesh arrays as PER-BATCH LISTS (one per
    # element type, shared dof space) -- run every kernel per batch; a
    # single-batch run keeps its (E, Q, .) shapes, a mixed run returns
    # FLAT (P, .) Gauss clouds (concatenated in batch order, matching
    # gauss_coords)
    mixed = isinstance(r["x_end"], (list, tuple))
    _l = lambda v: v if isinstance(v, (list, tuple)) else [v]  # noqa: E731
    B = list(zip(_l(r["periodic_cells_en"]), _l(r["x_end"]),
                 _l(r["C_ess"]), _l(r["dphi_dxi_qnp"]), _l(r["phi_qn"]),
                 _l(r["W_q"])))

    Gam_b, Sig_b, dV_b = [], [], []
    for cells_b, x_b, C_b, dp_b, ph_b, W_b in B:
        Gam, Sig = _dehom_batch(cells_b, r["V0"], x_b, C_b, dp_b, ph_b,
                                jnp.asarray(epsilon_bar, float),
                                r["n_model"], r["n_sg"])
        Gam, Sig = np.asarray(Gam), np.asarray(Sig)
        if second:
            # Eq. 50 is now applied to the DRIVERS above, so the
            # detilted columns must NOT be used as well -- ONE bank feeds
            # every row (the tilt/detilt row split collapses).  Passing
            # the same columns in both slots keeps the kernel unchanged.
            # The bank is the ORIGINAL V1 (2026-09-08), not V1bar: the
            # kernel constants c_a of V1bar = V1 + kernel c_a are
            # invisible to Gamma_h (Eq. 63 path) but the Eq. 66 Gamma_l
            # VALUE terms turn c_a . eps,ab into a uniform membrane
            # strain, i.e. the classical recovery of a net resultant
            # N = A6 de the plate solution does not carry.  c_a is fixed
            # by the U* least squares only up to an exact null direction
            # and its equal-weight convention, so that term is gauge-
            # dependent and breaks exact similarity (x100 SG: max|sigma|
            # ratios 1e5..1e11 instead of 1).  V2t is sourced from V1
            # for the same reason (sg_homo.plate_shear_ladder).
            dGam, dSig = _v266_batch(
                cells_b, jnp.asarray(r["V0_ladder"]),
                jnp.asarray(r["V11"]), jnp.asarray(r["V12"]),
                jnp.asarray(r["V11"]), jnp.asarray(r["V12"]),
                jnp.asarray(r["V21t"]), jnp.asarray(r["V22t"]),
                jnp.asarray(r["V23t"]), jnp.asarray(r["V21t"]),
                jnp.asarray(r["V22t"]), jnp.asarray(r["V23t"]),
                x_b, C_b, dp_b, ph_b, d1, d2, d11, d12, d22,
                r["n_sg"])
            Gam = Gam + np.asarray(dGam)
            Sig = Sig + np.asarray(dSig)
        elif refined:
            dGam, dSig = _v2_batch(
                cells_b, jnp.asarray(r["V0_ladder"]),
                jnp.asarray(r["V11bar"]), jnp.asarray(r["V12bar"]),
                x_b, C_b, dp_b, ph_b, d1, d2, r["n_sg"])
            Gam = Gam + np.asarray(dGam)
            Sig = Sig + np.asarray(dSig)
        for q6, kv1, kv2 in qpairs:
            dGam, dSig = _vq_batch(
                cells_b, jnp.asarray(r[kv1]), jnp.asarray(r[kv2]),
                x_b, C_b, dp_b, ph_b, jnp.asarray(q6, float),
                r["n_sg"])
            Gam = Gam + np.asarray(dGam)
            Sig = Sig + np.asarray(dSig)
        if Q is not None and refined:
            J = jnp.einsum("end,qnp->eqdp", jnp.asarray(x_b), dp_b)
            detJ = (jnp.abs(jnp.linalg.det(J)) if r["n_sg"] > 1
                    else jnp.abs(J[..., 0, 0]))
            dV_b.append(np.asarray(detJ * W_b[None, :]))
        Gam_b.append(Gam)
        Sig_b.append(Sig)

    if Q is not None and refined:
        # Q-consistency: ONE global integral over ALL batches -- the
        # carried force is a property of the whole SG, so a single
        # factor rescales slot 4 (xz -> Q1) / slot 3 (yz -> Q2)
        Qv = np.asarray(Q, float).reshape(2)
        qmax = max(abs(Qv[0]), abs(Qv[1]), 1e-30)
        for qi, slot in ((0, 4), (1, 3)):
            I = sum(float((S[:, :, slot] * dV).sum())
                    for S, dV in zip(Sig_b, dV_b)) / r["omega"]
            if abs(I) > 1e-3 * qmax:
                for S in Sig_b:
                    S[:, :, slot] *= Qv[qi] / I

    u_flat = jnp.asarray(r["V0"]) @ jnp.asarray(epsilon_bar, float)
    if refined:
        u_flat = (jnp.asarray(r["V0_ladder"])
                  @ jnp.asarray(epsilon_bar, float)
                  + jnp.asarray(r["V11"]) @ d1
                  + jnp.asarray(r["V12"]) @ d2)
    if second:
        # the physical (tilted) V2 warping, as in _warp_terms' w_t.
        # DELIBERATE deviation from msgrm_warping_at_depth (which uses
        # the untilted V21/V22/V23): affects the .U export only, never
        # stress/strain.
        u_flat = (u_flat + jnp.asarray(r["V21t"]) @ d11
                  + jnp.asarray(r["V22t"]) @ d12
                  + jnp.asarray(r["V23t"]) @ d22)
    for q6, kv1, kv2 in qpairs:
        qv = jnp.asarray(q6, float)
        u_flat = (u_flat + jnp.asarray(r[kv1]) * qv[0]
                  + jnp.asarray(r[kv2]) @ qv[1:])
    U_b = [_u_at_gauss(u_flat, cells_b, ph_b)
           for (cells_b, _x, _C, _dp, ph_b, _W) in B]

    if not mixed:
        return Gam_b[0], Sig_b[0], U_b[0]
    return (np.concatenate([g.reshape(-1, 6) for g in Gam_b]),
            np.concatenate([s.reshape(-1, 6) for s in Sig_b]),
            np.concatenate([u.reshape(-1, 3) for u in U_b]))


def load_column_F(r: Dict[str, Any],
                  q_top: float = 0.0,
                  q_bot: float = 0.0,
                  dq_top: Sequence[float] = (0.0, 0.0),
                  dq_bot: Sequence[float] = (0.0, 0.0)):
    """The load-related constitutive term F, straight from Yu's Eq. 47.

    Yu, Hodges & Volovoi, Comput. Struct. 81 (2003) 439-454.  The
    Reissner-like energy is 2 Pi_R = R^T A R + gamma^T G gamma + 2 R^T F
    (Eq. 61), so the plate law carries one term more than a pure
    stiffness:

        {N; M} = [ABD] {eps; kappa} + F

    with, from Eq. 47,

        F = V0^T L - 1/2 (D1^T V1L,1 + V11^T L,1
                          + D2^T V1L,2 + V12^T L,2)
        P = V1L^T L                     (quadratic in the load; Yu drops
                                         it from Eq. 61 because it does
                                         not affect the 2-D equations)

    and L itself, from the line after Eq. 28,

        L = S+^T s - S-^T b - <S^T phi>

    the consistent nodal load of the top traction s, the bottom traction
    b and the body force phi.  That vector is assembled during
    homogenization and exported as r["L_faces"], one column per face.

    HOW THE STATION ENTERS.  L and V1L are LINEAR in the applied load, so
    for a pressure field q(x1, x2) on a face

        L(x) = q(x) L_u        V1L(x) = q(x) V1L_u
        L,a  = q,a  L_u        V1L,a  = q,a  V1L_u

    and Eq. 47 separates into SG-level blocks times station-level scalars:

        F = q F_unit - 1/2 ( q,1 G1_unit + q,2 G2_unit )

        F_unit  = V0^T L_u                          (6, 2)
        G1_unit = D1^T V1L_u + V11^T L_u            (6, 2)
        G2_unit = D2^T V1L_u + V12^T L_u            (6, 2)

    per face, summed over faces, PER UNIT WIDTH of the plate (L_u is
    assembled already divided by the SG measure omega, the same
    normalization as the ABD; until 2026-09-08 this function multiplied
    by omega once more and was omega times too large on every SG with
    omega != 1).  The three blocks are formed once in the
    homogenization (D1, D2 are the Eq. 43-44 right-hand sides of the
    V11/V12 solves) and the station supplies only q, q,1 and q,2 -- so a
    sinusoidal load costs nothing more than a uniform one.  For a uniform
    pressure q,a = 0 and the whole bracket drops: F = q F_unit.

    WHY THIS REPLACES AN INTEGRATION.  F was previously obtained by
    running a full dehomogenization at ZERO macro strain -- so the
    recovered field is the load column alone -- and then integrating
    sigma and sigma*z over the cell.  That costs a recovery solve and
    only ever yields F for the one load it was run with.  Eq. 47 gives
    the same number as a matrix product.  Verified on the Schwarz-P
    rho = 0.3 cell at q = 7946.1 Pa, uniform:

        integrated   F_N = (-567.876, -567.876)  F_M = (-90.908, -90.908)
        Eq. 47       F_N = (-567.876, -567.876)  F_M = (-90.923, -90.923)
        ratio             1.000000                    1.00016

    Yu's own validation (Sec. 6.1) is a SINUSOIDAL split load
    s3 = b3 = (p0/2) sin(pi x1/L), where q,1 is live and the G1 block
    matters; that is why it is carried here and not dropped.

    In:  r -- a plate_homo_2d dict carrying "F_unit" (present whenever
             the run was shear-refined with recovery); q_top, q_bot
             float [Pa] the pressures on the two faces at this station
             (positive pushes into the face, the deck convention);
             dq_top, dq_bot -- (q,1, q,2) [Pa/m] of each face's pressure
             at this station, default (0, 0) = uniform
    Out: {"F" (6,) [F_N11 F_N22 F_N12 F_M11 F_M22 F_M12] in N/m and N,
          "F_N" (3,), "F_M" (3,), "P" float}

    Raises KeyError when r has no "F_unit" -- rerun the homogenization
    with recovery enabled."""
    for k in ("F_unit", "G1_unit", "G2_unit", "L_faces"):
        if k not in r:
            raise KeyError("this homogenization carries no %s; rerun"
                           " plate_homo_2d with recovery=True so the"
                           " load columns are assembled" % k)
    # NO omega factor here (fixed 2026-09-08).  L_faces is assembled per
    # unit face pressure ALREADY divided by omega (see
    # compute_fluctuations_gpu: "f_faces ... already /omega"), so V0^T L
    # is the resultant PER UNIT WIDTH -- the same normalization as the
    # ABD (C_eff = (D_bar + D1)/omega).  Multiplying by omega made F
    # omega times too large on every SG whose measure is not 1: on the
    # HC honeycomb (omega = 7.5256 mm) F_N was 7.5x the integrated
    # zero-strain resultant, and under a x100 geometric scaling F grew
    # x1e4 instead of x100.  The TPMS unit cube (omega = 1) hid it.
    # Gate: Final_pipeline_metric/scripts/gate_load_column_omega.py.
    Fu = np.asarray(r["F_unit"], float)
    G1 = np.asarray(r["G1_unit"], float)
    G2 = np.asarray(r["G2_unit"], float)
    q = np.array([q_top, q_bot], float)
    q1 = np.array([dq_top[0], dq_bot[0]], float)
    q2 = np.array([dq_top[1], dq_bot[1]], float)
    F = Fu @ q - 0.5 * (G1 @ q1 + G2 @ q2)
    # P = V1L^T L, quadratic in the load, reported for completeness
    # (same per-unit-width normalization)
    L = np.asarray(r["L_faces"], float)
    V1L = (q_top * np.asarray(r["V1Lt"], float)
           + q_bot * np.asarray(r["V1Lb"], float))
    P = float(V1L @ (L @ q))
    return {"F": F, "F_N": F[:3], "F_M": F[3:], "P": P}


def plate_dehom_2d(r: Dict[str, Any],
                   epsilon_bar: Sequence[float]):
    """Recover the local 3-D strain/stress at every element Gauss point.

    In:  r (plate_homo_2d dict); epsilon_bar (6,) the MACRO plate
         strain [e11, e22, 2e12, k11, k22, 2k12] for n_model=2/3, or
         for n_model=1 the beam strain st [x1 ext, shear2, shear3,
         twist, bend2, bend3] of the generalized-Timoshenko recovery
         chain -- every beam state is a valid driver, the transverse
         shear included (a refined: 0 beam refuses the shear slots);
         a beam FORCE goes through dehom_fields(r, beam_force=...),
         the two beam drivers being epsilon_bar and beam_force
    Out: (Gamma_eqs, Sigma_eqs) -- (E, Q, 6) np each, SwiftComp order
         (xx, yy, zz, yz, xz, xy), SG-global."""
    Gam, Sig, _ = dehom_fields(r, epsilon_bar)
    return Gam, Sig


def gauss_coords(r: Dict[str, Any]) -> np.ndarray:
    """(P, n_sg) physical coordinates of every recovery point (a mixed
    SG concatenates its per-batch clouds in the same batch order as
    dehom_fields)."""
    if isinstance(r["x_end"], (list, tuple)):
        return np.concatenate([
            np.asarray(jnp.einsum('qn, end -> eqd', ph, x))
            .reshape(-1, r["n_sg"])
            for ph, x in zip(r["phi_qn"], r["x_end"])])
    g = jnp.einsum('qn, end -> eqd', r["phi_qn"], r["x_end"])
    return np.asarray(g).reshape(-1, r["n_sg"])


def _voigt_stress_T(M):
    """(..., 6, 6) Voigt stress transformation sigma' = T sigma for frames
    M (..., 3, 3) whose ROWS are the new axes in the old components
    (sigma'_ij = M_ik M_jl sigma_kl), SwiftComp storage xx yy zz yz xz xy.
    The engineering-strain twin is T(M^T)^T (= T^-T for orthonormal M)."""
    VO = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    M = np.asarray(M, float)
    T = np.zeros(M.shape[:-2] + (6, 6))
    for I_, (i, j) in enumerate(VO):
        for J_, (k, l) in enumerate(VO):
            T[..., I_, J_] = M[..., i, k] * M[..., j, l]
            if k != l:
                T[..., I_, J_] += M[..., i, l] * M[..., j, k]
    return T


def material_frame_fields(Gam, Sig, r):
    """Rotate the dehom Gauss clouds from the SG-global frame into each
    element's PLY MATERIAL frame (SwiftComp storage xx yy zz yz xz xy).

    The recovery output is SG-global on every model: the per-element
    frame (the yaml's `orientation` rows, or elem_rotation= of the API)
    and the block `angle: a` are both baked into the assembly stiffness,
    the block angle inside C_mat first, then the frame (C_ess =
    T(M^T) C_mat T(M^T)^T, sg_materials.get_heterogeneous_C_matrix and
    rotate_C_with_matrix).  The material frame undoes them in the
    reverse order:

      1. the element frame M (_element_frames; rows e1 e2 e3 in the
         solver's (x1, y2, y3) components): sigma_e = T_sig(M) sigma_g
         (= M sigma_g M^T) and the engineering strain eps_e =
         T_sig(M^T)^T eps_g.  A run whose frames are all the identity
         (no frames in the file, or the global triad) skips it, so the
         block-angle-only path is bit-identical; a frame that is not a
         proper rotation is refused (ValueError, no output);
      2. the ply angle: theta = +a about the element's 3-axis (the SG
         THICKNESS axis, the last SG coordinate, for a frameless file),
         a = the angle C_ess was built with, r["ply_angles"] (the
         angles= argument of plate_homo_2d when given, else the block's
         `angle`, sg_materials.ply_angles_used; a dict without it falls
         back to the blocks).  A type-2 block with no `angle` key under
         neither override (r["ply_angles_as_given"]) keeps its stored
         6x6 as written: its "ply" axes are the element frame, which are
         the ply axes only when that C was not pre-rotated.

    The sign tracks the unified VABS-sign convention of 2026-08-25
    (OpenSG `angle: a` == Abaqus `*Orientation ..., 3, a`); the pm45
    3-D material-frame gate (ply RMS 2.6-6.6 %, the model error, vs
    46-264 % with the wrong sign) was run under the pre-unification
    mirror PAIR (engine -a, deck `3, -a`) -- both sides flip together,
    so the gate parity holds for a deck regenerated from the same
    yaml.

    Strain columns are engineering (gamma = 2 eps); the shear pair
    (yz, xz) rotates as a vector so only the (xx, yy, xy) row needs the
    half/double bookkeeping, done inline below.

    In:  Gam, Sig -- (E, Q, 6) single-batch or flat (P, 6) mixed clouds
         (dehom_fields output, SG-global); r -- the plate_homo_2d dict
         ("sc" for mat_id/materials, "ply_angles" for the angles,
         "elem_rotation" or the sc's `orientation` for the frames,
         "batch_idx" for the mixed order).
    Out: (Gam_m, Sig_m) same shapes, material frame.  The fluctuation
         displacement is NOT rotated (a per-element vector rotation of
         a continuous field is meaningless) -- .U stays SG-global."""
    sc = r["sc"]
    M_e3 = _element_frames(r)
    ang = r.get("ply_angles")
    if ang is None:
        ang = {int(k): float(m.get("angle", 0.0) or 0.0)
               for k, m in sc["materials"].items()}
    ang = {int(k): float(v) for k, v in ang.items()}
    a_e = np.array([ang[int(m_)] for m_ in np.asarray(sc["mat_id"], int)])

    Gs, Ss = np.asarray(Gam, float), np.asarray(Sig, float)
    if Ss.ndim == 2:                      # mixed: flat, per-batch order
        ip = np.concatenate([
            np.repeat(np.asarray(idx), ph.shape[0])
            for idx, ph in zip(r["batch_idx"], r["phi_qn"])])
        th = a_e[ip]
    else:                                 # single batch: element order
        th = np.repeat(a_e, Ss.shape[1]).reshape(Ss.shape[:2])
    if M_e3 is not None and bool(np.any(M_e3 != np.eye(3))):
        # 1. SG-global -> element frame (stress T_sig(M), engineering
        #    strain T_sig(M^T)^T); identity frames are exact no-ops
        T_sig = _voigt_stress_T(M_e3)
        T_eps = np.swapaxes(_voigt_stress_T(np.swapaxes(M_e3, 1, 2)), 1, 2)
        if Ss.ndim == 2:
            Ss = np.einsum("pij,pj->pi", T_sig[ip], Ss)
            Gs = np.einsum("pij,pj->pi", T_eps[ip], Gs)
        else:
            Ss = np.einsum("eij,eqj->eqi", T_sig, Ss)
            Gs = np.einsum("eij,eqj->eqi", T_eps, Gs)
    # 2. element frame -> ply axes: the block angle about the 3-axis
    c = np.cos(np.radians(th))
    s = np.sin(np.radians(th))

    def rot(F, eng):
        """storage (xx yy zz yz xz xy).  eng flags ENGINEERING shear
        columns (gamma = 2 eps): the xy column enters the normal rows
        halved (k) and the (yy - xx) term enters the xy row doubled (m);
        the (yz, xz) pair rotates as a plain vector either way, the
        factor 2 cancels."""
        xx, yy, zz = F[..., 0], F[..., 1], F[..., 2]
        yz, xz, xy = F[..., 3], F[..., 4], F[..., 5]
        k = 1.0 if eng else 2.0
        m = 2.0 if eng else 1.0
        R = np.empty_like(F)
        R[..., 0] = c*c*xx + s*s*yy + k*c*s*xy
        R[..., 1] = s*s*xx + c*c*yy - k*c*s*xy
        R[..., 2] = zz
        R[..., 3] = c*yz - s*xz
        R[..., 4] = s*yz + c*xz
        R[..., 5] = m*c*s*(yy - xx) + (c*c - s*s)*xy
        return R

    return rot(Gs, True), rot(Ss, False)


def _write_field(path, name, unit, F, xyz, lattice_note, title):
    """The rm_plate_1D .SM/.EM/.U text layout (rm_dehom.write_field):
    rows x y z + components, printed order 11 22 33 12 13 23 (the SGIDX
    reorder happens HERE -- storage stays SwiftComp xx yy zz yz xz xy),
    or U1 U2 U3 for a 3-column field.  Strain shears are engineering
    (gamma = 2 eps), so the .EM labels them 2E12 2E13 2E23 (since
    2.1.1; 2.1.0 wrote E12 E13 E23 for the same numbers)."""
    F = np.asarray(F).reshape(-1, F.shape[-1])
    if F.shape[-1] == 6:
        cols = ["%s%s%s[%s]" % ("2" if name == "E" and c[0] != c[1]
                                else "", name, c, unit) for c in ORDER]
        F = F[:, [SGIDX[c] for c in ORDER]]
    else:
        cols = ["U1[m]", "U2[m]", "U3[m]"]
    with open(path, "w") as f:
        f.write("# %s\n# lattice: %s; z = 0 is the reference surface\n"
                % (title, lattice_note))
        f.write("# %12s %14s %14s" % ("x[m]", "y[m]", "z[m]")
                + "".join(" %14s" % c for c in cols) + "\n")
        np.savetxt(f, np.hstack([xyz, F]), fmt="%14.6e", delimiter=" ")


def _write_u_vtk(f, U, n_sg):
    """The displacement block of a legacy .vtk data section: SCALARS U1
    U2 U3 and VECTORS U (for ParaView's warp), one row per cell (or per
    point in the point-cloud fallback), %.6e like the other arrays.

    U1 U2 U3 are in the SG axes.  VECTORS U is the same displacement in
    the .vtk point axes: the points hold the n_sg SG coordinates in
    their FIRST slots, so slot k of a point is SG axis (3 - n_sg + k) % 3.
    A 2-D SG writes (U2, U3, U1), a 1-D SG (U3, U1, U2), a 3-D SG
    (U1, U2, U3).

    In:  f open text file; U (n, 3) displacement in the SG axes;
         n_sg int SG dimension (1, 2 or 3)."""
    for i in range(3):
        f.write("SCALARS U%d float 1\nLOOKUP_TABLE default\n" % (i + 1))
        np.savetxt(f, U[:, i], fmt='%.6e')
    f.write("VECTORS U float\n")
    np.savetxt(f, U[:, [(3 - n_sg + k) % 3 for k in range(3)]], fmt='%.6e')


def _vtk_corner_cell(n_sg, N):
    """VTK linear cell (type id, corner index list into the element's
    basix-ordered nodes) for an n_sg-dim N-node element.  Higher-order
    elements degrade to their CORNERS -- the painted field is
    element-constant, so nothing is lost visually.  quad4/hex8 undo the
    _to_basix_order tensor swap (self-inverse permutations); every other
    supported type keeps gmsh order with corners first.

    In:  n_sg int SG dimension; N int nodes per element.
    Out: (vtk_type, [corner indices]) | None when unmapped."""
    if n_sg == 1 and N >= 2:
        return 3, [0, 1]                          # VTK_LINE
    if n_sg == 2 and N in (3, 6):
        return 5, [0, 1, 2]                       # VTK_TRIANGLE
    if n_sg == 2 and N in (4, 9):
        return 9, [0, 1, 3, 2]                    # VTK_QUAD (de-basix)
    if n_sg == 3 and N in (4, 10):
        return 10, [0, 1, 2, 3]                   # VTK_TETRA
    if n_sg == 3 and N == 8:
        return 12, [0, 1, 3, 2, 4, 5, 7, 6]       # VTK_HEXAHEDRON
    return None


def _frame_kind(frame, frame_kind):
    """'global' | 'material': the frame of the clouds handed to
    export_gauss.  An explicit frame_kind wins; else the FIRST word of
    the `frame` note decides (never a substring: the material note says
    'U stays SG-global'); with neither, the clouds are SG-global -- what
    dehom_fields returns before material_frame_fields runs.  A free-text
    note whose first word is neither (2.1.0 took any note and named the
    files by the substring 'global') is read by its words, with a printed
    note, when they name ONE frame ('global'; 'material' or 'ply'), and
    refused when they name none or both."""
    if frame_kind is None:
        if frame is None:
            return "global"
        words = str(frame).strip().split()
        frame_kind = words[0].strip("(),;:").lower() if words else ""
        if frame_kind not in ("global", "material"):
            toks = re.findall(r"[a-z]+", str(frame).lower())
            g = "global" in toks
            m = "material" in toks or "ply" in toks
            if g != m:
                kind = "global" if g else "material"
                print("export_gauss: frame note %r read as %s by its words"
                      " -- pass frame_kind='global' or 'material' to say it"
                      % (frame, kind))
                return kind
    kind = str(frame_kind).strip().lower()
    if kind not in ("global", "material"):
        raise ValueError(
            "export_gauss: the frame must be 'global' or 'material' (got"
            " frame_kind=%r, frame=%r) -- pass frame_kind=" % (frame_kind,
                                                              frame))
    return kind


def export_gauss(r, Gamma_eqs, Sigma_eqs, prefix="gauss_results",
                 U_eqd=None, frame=None, frame_kind=None, u_rigid=False):
    """The .txt table + rendered .vtk of the recovered Gauss fields,
    PLUS the OpenSG dehom files <prefix>.SM (stress) / .EM (strain) and
    -- when U_eqd from dehom_fields is given -- .U (displacement).

    The .vtk is the EXPLODED parent-mesh rendering: every element is
    emitted with its OWN copy of its corner nodes and carries the
    per-element MEAN of its Q Gauss values, so ParaView draws a filled
    contour that stays discontinuous across ply/material boundaries
    (never node-averaged -- junction bleed).  Element-constant is the
    honest rendering of Gauss data on the SG mesh: a bilinear
    GP-to-corner extrapolation overshoots ~50x the element's own spread
    on thin plies.  The raw one-row-per-Gauss-point cloud stays in the
    .txt; an element type without a VTK map falls back to the old
    point-cloud .vtk with a printed note.

    File component order is the rm_plate_1D convention (11 22 33 12 13
    23; units follow the SG input system); the (x, y, z) columns carry
    the SG coordinates in the LAST n_sg slots (y3 = thickness/last SG
    coordinate -> the z column), leading slots zero.  The .vtk (like
    the .SM/.EM) is in whatever FRAME the caller recovered -- the
    `frame` string is stamped into its title line.

    frame_kind ('global' | 'material') names that frame and picks the
    file names: 'material' writes the bare <prefix>.SM/.EM, 'global'
    <prefix>_global.SM/.EM.  Without it the first word of `frame`
    decides (or, for a free-text note, its words when they name one
    frame); with neither the clouds are SG-global (the dehom_fields
    output), so an API call never writes SG-global stresses under the
    material-frame names (_frame_kind).  Since 2.1.1: 2.1.0 wrote the
    bare names unless the note contained 'global', so a frameless 2.1.0
    call's <prefix>.SM is now <prefix>_global.SM; a file of the other
    frame's name found next to the prefix is reported, never removed.

    Displacement (since 2.1.1): with U_eqd the .vtk also carries U1 U2
    U3 (SCALARS) and VECTORS U, after the strain, stress and mat_id
    arrays.  They are the same per-element Gauss mean (per Gauss point
    in the point-cloud fallback) and always in the SG axes: U is never
    rotated, whatever the frame of the strain and stress.  VECTORS U is
    the displacement in the .vtk point axes (the points hold the SG
    coordinates in their first slots): (U2, U3, U1) on a 2-D SG,
    (U3, U1, U2) on a 1-D SG, (U1, U2, U3) on a 3-D SG.  U_eqd is the
    fluctuation that dehom_fields returns unless the caller added the
    macro rigid motion u + (C - I) y of a .ff (the command line does
    when a .ff is given): u_rigid=True says so.  The .vtk title, the .U
    and the _elemental.U titles state which one the file holds.  The
    per-element strain is written too, <prefix>_elemental.EM (with the
    _global tag for SG-axes clouds), next to the _elemental.SM."""
    kind = _frame_kind(frame, frame_kind)
    if frame is None:
        frame = ("global (SG axes)" if kind == "global"
                 else "material (ply axes)")
    coords = gauss_coords(r)
    strains = np.asarray(Gamma_eqs).reshape(-1, 6)
    stresses = np.asarray(Sigma_eqs).reshape(-1, 6)
    d = coords.shape[1]
    num_pts = strains.shape[0]
    # the displacement rows, in the same flat Gauss order as the strains
    Uf = None if U_eqd is None else np.asarray(U_eqd, float).reshape(-1, 3)
    if Uf is not None and Uf.shape[0] != num_pts:
        raise ValueError("export_gauss: U_eqd has %d Gauss rows, the strain"
                         " %d" % (Uf.shape[0], num_pts))
    # the .vtk title states what U holds; no parenthesis here, so the
    # title still ends with the one '(frame)' group readers look for
    if Uf is None:
        u_tag = ""
    elif u_rigid:
        u_tag = (", U1-U3 in the SG axes = fluctuation + the .ff macro"
                 " rigid motion u + [C - I] y")
    else:
        u_tag = (", U1-U3 in the SG axes = fluctuation only, no macro"
                 " rigid motion")

    gp = np.arange(1, num_pts + 1).reshape(-1, 1)
    combined = np.hstack((gp, coords, strains, stresses))
    coord_h = "\t".join("Coord_%s" % c for c in "XYZ"[:d])
    header = ("GP_Index\t" + coord_h +
              "\tEps_xx\tEps_yy\tEps_zz\tEps_yz\tEps_xz\tEps_xy"
              "\tSig_xx\tSig_yy\tSig_zz\tSig_yz\tSig_xz\tSig_xy")
    np.savetxt(prefix + ".txt", combined,
               fmt="\t".join(['%d'] + ['%.6e'] * (d + 12)),
               header=header, comments='', delimiter='\t')

    names = ["xx", "yy", "zz", "yz", "xz", "xy"]

    def _cloud_vtk():
        """The pre-2026-08 point-cloud .vtk -- the fallback for an
        element type _vtk_corner_cell does not map."""
        coords3 = np.hstack((coords, np.zeros((num_pts, 3 - d)))) \
            if d < 3 else coords
        with open(prefix + ".vtk", "w") as f:
            f.write("# vtk DataFile Version 3.0\nGauss Point Voigt Data"
                    "%s (%s)\nASCII\nDATASET UNSTRUCTURED_GRID\n"
                    % (u_tag, frame or "frame unspecified"))
            f.write("POINTS %d float\n" % num_pts)
            np.savetxt(f, coords3, fmt='%.6e')
            f.write("\nCELLS %d %d\n" % (num_pts, num_pts * 2))
            np.savetxt(f, np.column_stack(
                (np.ones(num_pts, dtype=int),
                 np.arange(num_pts, dtype=int))), fmt='%d')
            f.write("\nCELL_TYPES %d\n" % num_pts)
            np.savetxt(f, np.ones(num_pts, dtype=int), fmt='%d')
            f.write("\nPOINT_DATA %d\n" % num_pts)
            for i, nm in enumerate(names):
                f.write("SCALARS Eps_%s float 1\nLOOKUP_TABLE default\n"
                        % nm)
                np.savetxt(f, strains[:, i], fmt='%.6e')
            for i, nm in enumerate(names):
                f.write("SCALARS Sig_%s float 1\nLOOKUP_TABLE default\n"
                        % nm)
                np.savetxt(f, stresses[:, i], fmt='%.6e')
            if Uf is not None:
                _write_u_vtk(f, Uf, d)         # the points: SG coords first

    # ---- the exploded parent-mesh .vtk (per-batch: a mixed SG's flat
    # clouds are consumed in the same batch order dehom_fields wrote)
    _l = lambda v: v if isinstance(v, (list, tuple)) else [v]  # noqa: E731
    xbs = [np.asarray(x) for x in _l(r["x_end"])]
    Qs = [ph.shape[0] for ph in _l(r["phi_qn"])]
    maps = [_vtk_corner_cell(r["n_sg"], x.shape[1]) for x in xbs]
    if any(m is None for m in maps):
        bad = [x.shape[1] for x, m in zip(xbs, maps) if m is None]
        print("export_gauss: no VTK cell map for n_sg=%d, %s-node"
              " elements -- point-cloud .vtk written instead"
              % (r["n_sg"], bad))
        _cloud_vtk()
    else:
        mat_e = None
        if r.get("sc") is not None and "mat_id" in r["sc"]:
            mids = np.asarray(r["sc"]["mat_id"], int)
            mat_e = ([mids[np.asarray(i)] for i in r["batch_idx"]]
                     if "batch_idx" in r else [mids])
        pts, conn, ctyp, e_val, e_mat, e_u = [], [], [], [], [], []
        off = row = 0
        for bi, (x_b, Q, (vt, corner)) in enumerate(zip(xbs, Qs, maps)):
            Eb, _N, dd = x_b.shape
            k = len(corner)
            xc = np.zeros((Eb, k, 3))
            xc[:, :, :dd] = x_b[:, corner, :]     # SG coords lead, like
            pts.append(xc.reshape(-1, 3))          # the old cloud .vtk
            base = off + k * np.arange(Eb)[:, None]
            conn.append(np.hstack([np.full((Eb, 1), k, int),
                                   base + np.arange(k)]))
            ctyp.append(np.full(Eb, vt, int))
            e_val.append(np.hstack([
                strains[row:row + Eb * Q].reshape(Eb, Q, 6).mean(1),
                stresses[row:row + Eb * Q].reshape(Eb, Q, 6).mean(1)]))
            if mat_e is not None:
                e_mat.append(mat_e[bi].astype(float))
            if Uf is not None:
                e_u.append(Uf[row:row + Eb * Q].reshape(Eb, Q, 3).mean(1))
            off += Eb * k
            row += Eb * Q
        pts = np.vstack(pts)
        ev = np.vstack(e_val)
        E_tot = ev.shape[0]
        with open(prefix + ".vtk", "w") as f:
            f.write("# vtk DataFile Version 3.0\n"
                    "OpenSG dehom, exploded SG mesh, per-element Gauss"
                    " mean%s (%s)\nASCII\nDATASET UNSTRUCTURED_GRID\n"
                    % (u_tag, frame or "frame unspecified"))
            f.write("POINTS %d float\n" % len(pts))
            np.savetxt(f, pts, fmt='%.8e')
            sz = sum(c.size for c in conn)
            f.write("\nCELLS %d %d\n" % (E_tot, sz))
            for c in conn:
                np.savetxt(f, c, fmt='%d')
            f.write("\nCELL_TYPES %d\n" % E_tot)
            np.savetxt(f, np.concatenate(ctyp), fmt='%d')
            f.write("\nCELL_DATA %d\n" % E_tot)
            for i, nm in enumerate(names):
                f.write("SCALARS Eps_%s float 1\nLOOKUP_TABLE default\n"
                        % nm)
                np.savetxt(f, ev[:, i], fmt='%.6e')
            for i, nm in enumerate(names):
                f.write("SCALARS Sig_%s float 1\nLOOKUP_TABLE default\n"
                        % nm)
                np.savetxt(f, ev[:, 6 + i], fmt='%.6e')
            if mat_e is not None:
                f.write("SCALARS mat_id float 1\nLOOKUP_TABLE default\n")
                np.savetxt(f, np.concatenate(e_mat), fmt='%.1f')
            if Uf is not None:
                _write_u_vtk(f, np.vstack(e_u), r["n_sg"])

    # the OpenSG dehom files: SG coords into the LAST n_sg of (x, y, z)
    xyz = np.zeros((num_pts, 3))
    xyz[:, 3 - d:] = coords
    model = {1: "beam", 2: "plate", 3: "solid"}.get(r["n_model"], "?")
    note = ("element Gauss points (%d), SwiftComp storage reordered to "
            "11 22 33 12 13 23 on write" % num_pts)
    if frame:
        # the frame tag makes the files self-describing: material-frame
        # and SG-global .SM are byte-identical in layout otherwise
        note += "; frame: %s" % frame
    # frame IN THE FILENAME for stress/strain: material-frame clouds (the
    # command line's DEFAULT, --material) keep the bare .SM/.EM names;
    # SG-global clouds (--global, and export_gauss's own default when no
    # frame is named -- dehom_fields' output) write _global.SM/_global.EM,
    # so a global-frame file can never be mistaken for the material-frame
    # output.  .U keeps its name in both modes -- displacement is never
    # rotated (always SG-global).
    ftag = "_global" if kind == "global" else ""
    other = prefix + ("" if kind == "global" else "_global")
    if os.path.exists(other + ".SM"):
        print("export_gauss: note: %s.SM (the %s-frame name) is also next"
              " to these files; this call did not write it"
              % (other, "material" if kind == "global" else "SG-global"))
    _write_field(prefix + ftag + ".SM", "S", "Pa", stresses, xyz, note,
                 "%s %s dehom stress (units follow the SG input system)"
                 % (prefix, model))
    _write_field(prefix + ftag + ".EM", "E", "-", strains, xyz, note,
                 "%s %s dehom strain" % (prefix, model))
    wrote_u = ""
    if U_eqd is not None:
        # the title says what U holds: 2.1.0 called it FLUCTUATION-ONLY
        # also when the command line had added the .ff rigid motion
        if u_rigid:
            u_title = ("%s %s dehom TOTAL displacement = fluctuation (beam"
                       " = w0 + w1s warping) + the .ff macro rigid motion"
                       " u + (C - I) y, SG axes" % (prefix, model))
        else:
            u_title = ("%s %s dehom FLUCTUATION-ONLY displacement "
                       "(no macro contribution at a unit-state SG "
                       "recovery; beam = w0 + w1s warping)"
                       % (prefix, model))
        _write_field(prefix + ".U", "U", "m", Uf, xyz, note, u_title)
        wrote_u = " / .U"

    # ---- per-ELEMENT export: the Gauss mean at the element centroid.
    # This is the elemental quantity that pairs with a CENTROIDAL 3-D
    # FEA stress (one value per element, piecewise constant) -- pairing
    # Gauss points across two codes is not meaningful, element means
    # are.  Same _write_field layout, so downstream readers are shared.
    def _batches(F, w):
        out = []
        for b in (F if isinstance(F, (list, tuple)) else [F]):
            a = np.asarray(b)
            out.append(a.reshape(a.shape[0], -1, w))
        return out

    row = 0
    Sc, Ec, Uc, Xc = [], [], [], []
    ub = (_batches(U_eqd, 3) if U_eqd is not None else None)
    gb = _batches(Gamma_eqs, 6)
    for bi, Sb in enumerate(_batches(Sigma_eqs, 6)):
        Eb, Qb = Sb.shape[:2]
        Sc.append(Sb.mean(axis=1))
        Ec.append(gb[bi].mean(axis=1))
        Xc.append(xyz[row:row + Eb * Qb].reshape(Eb, Qb, 3).mean(axis=1))
        if ub is not None:
            Uc.append(ub[bi].mean(axis=1))
        row += Eb * Qb
    note_e = (note + "; ELEMENTAL: unweighted mean of the element's Q"
              " Gauss values at the centroid (Q = quadrature count, 24"
              " for tet10 at degree 6 -- NOT 4)")
    _write_field(prefix + "_elemental" + ftag + ".SM", "S", "Pa",
                 np.vstack(Sc), np.vstack(Xc), note_e,
                 "%s %s dehom stress, per-element mean" % (prefix, model))
    _write_field(prefix + "_elemental" + ftag + ".EM", "E", "-",
                 np.vstack(Ec), np.vstack(Xc), note_e,
                 "%s %s dehom strain, per-element mean" % (prefix, model))
    if ub is not None:
        _write_field(prefix + "_elemental.U", "U", "m", np.vstack(Uc),
                     np.vstack(Xc), note_e,
                     "%s %s dehom displacement, per-element mean, %s"
                     % (prefix, model,
                        "fluctuation + the .ff macro rigid motion"
                        if u_rigid else "fluctuation only"))
    # every name after the first is a suffix of the prefix
    print("export_gauss: %d points -> %s.txt / .vtk / %s.SM / %s.EM%s"
          " / _elemental%s.SM%s (%s frame)"
          % (num_pts, prefix, ftag, ftag, wrote_u, ftag,
             "" if ub is None else " / _elemental.U", kind))
    print("export_gauss: also _elemental%s.EM; .vtk displacement: %s"
          % (ftag, "none (no U_eqd)" if Uf is None else
             "U1-U3 + VECTORS U, SG axes, %s"
             % ("fluctuation + the .ff macro rigid motion" if u_rigid
                else "fluctuation only")))
