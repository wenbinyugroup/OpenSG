"""opensg_solid command line -- the file is the whole problem:

    opensg_solid <sg.yaml>        homogenization (the default)
    opensg_solid <sg.yaml> D      dehomogenization: homogenize, then recover
    opensg_solid <sg.yaml> --mesh  the run above, AND force a redraw of
                                  <base>_mesh.png + emit the gmsh-2.2
                                  twin <base>.msh (mat_id as physical
                                  tags; an existing .msh is kept, never
                                  clobbered).  A flag, not an analysis:
                                  combines with H | D
    opensg_solid <sg.yaml> --solver F [N]  the linear solver of the
                                  fluctuation solves: family direct |
                                  iter (+ backend number), or a name
                                  (pardiso superlu cg amg stream gamg).
                                  Bare --solver prints the menu; no
                                  flag = auto by dofs.  A flag,
                                  combines with H | D

No flags, no codes: everything else lives in the yaml header (the
leading scalar keys above the mesh blocks), and every key has a default
-- a headerless mesh runs as a classical plate homogenization.

    msg: solid          # which ENGINE owns this file: `solid` = this one
                        #   (the general 1-D/2-D/3-D SG engine), `shell` =
                        #   opensg_shell.  Omit it and the mesh dialect
                        #   decides (nodes/cells/mat_id = solid), so older
                        #   files keep working; the unified `opensg`
                        #   command dispatches on exactly this.
    n_model: 2          # 1 = beam, 2 = plate, 3 = 3-D solid
    refined: 0          # 0 = classical (plate ABD 6x6 / beam EB 4x4)
                        # 1 = shear-refined (plate ABDG 8x8 / beam
                        #     Timoshenko 6x6); ignored for solid
    aperiodic: 1        # OPTIONAL, and only for an SG that is genuinely
                        #   not periodic: zero fluctuation on every
                        #   bounding-box-face node.  Periodic is the
                        #   default at every SG dimension -- omit the
                        #   key entirely for a periodic SG.
                        #   With n_model: 1 on a 3-D mesh it selects the
                        #   solid segment route: a beam segment (mesh z =
                        #   the beam axis) with aperiodic ends gives its
                        #   Timoshenko 6x6 and mass matrix in <base>.out
                        #   and each end section's 6x6 in <base>_ends.out
                        #   (H only).
                        #   Without it, n_model: 1 on a 3-D mesh is the
                        #   PERIODIC 3-D beam SG, on the same axes: mesh z
                        #   = the beam axis x1, mesh x = x2, mesh y = x3,
                        #   frame rows in the 2-D beam SG spelling, the
                        #   law about the mesh z axis (x = y = 0) per unit
                        #   length of the period (omega = the z span).
                        #   The end faces z = z_min and z = z_max must
                        #   pair node for node (1e-6 absolute; a taper is
                        #   refused: use aperiodic: 1); hex8, tet4 or
                        #   tet10; H only.  A prismatic bar gives its 2-D
                        #   section's law and mass matrix.
    omega: 1.0          # OPTIONAL user SG measure (3-D solid only).
                        #   The measure is normally taken from the mesh:
                        #   a 3-D SG is a periodic unit cell, so it is the
                        #   node BOUNDING-BOX volume, not the summed
                        #   element (material) volume.  Set this key only
                        #   when the equivalent continuum occupies
                        #   something else; it wins over the measurement.
    analysis: H         # the same H | D switch, when you would rather
                        #   carry it in the file than on the command
                        #   line (the argument wins)
    epsilon_bar: [...]  # (6,) macro state for D --
                        #   [e11 e22 2e12 k11 k22 2k12] (plate/solid) or
                        #   [ext sh2 sh3 twist bend2 bend3] (beam)

D drives the recovery from `epsilon_bar`.  A 1-D plate SG instead
recovers a whole FIELD from a `.ff` station table found next to the
yaml (or named by `ff:` in the header) -- see the 1-D dehom example.

D output frame: --material (the DEFAULT) rotates every element's
stress/strain into its own PLY axes: into the element frame of the
yaml's `orientation` rows first (when the file carries them), then by
theta = +angle about the element's 3-axis (the thickness axis of a
frameless file; the unified VABS-sign Abaqus equivalence `3, angle` --
what an Abaqus odb shows UNTRANSFORMED when the section carries
*Orientation); --global keeps the SG axes, the frame the recovery
computes in.  --material writes <base>_dehom.SM/.EM, --global
<base>_dehom_global.SM/.EM; the header names the frame; .U is never
rotated.  D refuses frames that are not proper rotations (orthonormal,
right-handed) to the precision of rows written with 6 decimals: max |M
M^T - I| up to 1.7321e-6 is accepted.  A type-2 material (a stored 6x6)
with no `angle` keeps its stored C under --material: its ply axes are
the element frame (a note names such materials).

A beam (n_model 1, refined: 1) recovers by the generalized-Timoshenko
chain of the msg-shell route: the `1:` force seeds it directly, F2/F3
included (zeroth-order V0 part + first-order V1 correction, F' = R1 F;
prismatic, untwisted, no distributed load).  The log prints the
resultants the field integrates to: the applied [F2 F3], and [F1 M1 M2
M3] plus Delta F_cl, the classical excess of this recovery (VABS 4.1
has the same; it depends on the section origin).  A refined: 0 beam
runs the classical recovery (V0, the 4x4 law) and refuses F2/F3 or a
shear strain.  A refused input ends the run with its one-line reason
(exit 1).

H writes the timed <base>.out (SwiftComp .K layout) + <base>_mesh.png
(redrawn whenever the PNG is older than the yaml, so a re-converted SG
never keeps the previous picture);
D additionally writes <base>_dehom.txt/.vtk/.SM/.EM/.U.
"""
import glob
import os
import sys

# XLA's C++ warnings (rematerialization etc.) are compiler internals the
# run cannot act on; must be set before jax first loads
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# (the no-preallocation rule lives in opensg_solid/__init__.py -- it is
# imported before jax by every entry point, CLIs and examples alike)

BANNER = """
 ============================================================================
 OpenSG -- a multiscale structural analysis tool based on the Mechanics of
 Structure Genome (MSG), developed by the Multiscale Structural Mechanics
 Group led by Prof. Wenbin Yu at Purdue University
 ============================================================================
"""

SOLVER_MENU = """\
 --solver <family> [n] | <name>     no flag = auto by dofs
                                    (wall: OPENSG_DIRECT_WALL, 1.2e6)

   auto       direct below the wall, amg above -- same on every machine
   direct 1   pardiso  MKL, multithreaded (direct default)
   direct 2   superlu  scipy fallback -- robust, slow
   iter 1     cg       matrix-free EBE Chebyshev CG
   iter 2     amg      AMG-preconditioned CG; runs on the GPU when
                       jax sees one (needs pyamg)
   iter 3     stream   host-streamed EBE CG for >10M dofs  [WIP]
   iter 4     gamg     PETSc GAMG-preconditioned CG via petsc4py
                       (needs petsc4py; explicit-only, auto never
                       picks it)

 names: --solver pardiso | superlu | cg | amg | stream | gamg
 every option returns the same law digits
"""


def main(argv=None):
    """Run the analysis the yaml (and an optional H|D argument) request.

    In:  argv (list[str] | None) -- [yaml_path, "H"|"D" (optional)];
         None reads sys.argv
    Out: int exit code (0 ok, 2 usage)."""
    print(BANNER)
    argv = sys.argv[1:] if argv is None else list(argv)
    # --mesh is a FLAG, not the analysis: strip it, keep the rest
    want_mesh = any(str(a).strip().lower() in ("--mesh", "-m", "mesh")
                    for a in argv)
    argv = [a for a in argv
            if str(a).strip().lower() not in ("--mesh", "-m", "mesh")]
    # --solver F [N] picks the linear-solver FAMILY of the fluctuation
    # solves (direct = assembled sparse factorization, CPU; iter =
    # matrix-free preconditioned CG, device-resident -- the GPU route)
    # and optionally the backend NUMBER inside it (`--solver direct 2`,
    # `--solver direct2`).  Bare `--solver` / `--solver help` prints the
    # menu.  --gpu / --solver cg = iter 1; pardiso / superlu = direct 1/2.
    solver_req, _kept, _i = None, [], 0
    while _i < len(argv):
        al = str(argv[_i]).strip().lower()
        if al in ("--solver_help", "--solver-help"):
            solver_req = "help"            # no value token to consume
        elif al.startswith("--solver"):
            if "=" in al:
                v = al.split("=", 1)[1]
            else:
                _i += 1
                v = (str(argv[_i]).strip().lower()
                     if _i < len(argv) else "")
            if (v in ("direct", "iter") and _i + 1 < len(argv)
                    and str(argv[_i + 1]).strip().isdigit()):
                _i += 1
                v += str(argv[_i]).strip()
            solver_req = v
        elif al in ("--gpu", "gpu"):
            solver_req = "iter1"
        else:
            _kept.append(argv[_i])
        _i += 1
    argv = _kept
    solver, force_superlu = None, False
    if solver_req is not None:
        _alias = {"direct": "direct1", "pardiso": "direct1",
                  "superlu": "direct2", "iter": "iter1", "cg": "iter1",
                  "cheb": "iter1", "amg": "iter2", "mumps": "direct3",
                  "cudss": "direct4", "stream": "iter3",
                  "gamg": "iter4"}
        s = _alias.get(solver_req, solver_req)
        if s in ("", "help", "list", "?"):
            print(SOLVER_MENU)
            return 2
        if s == "direct1":
            solver = "direct"
        elif s == "direct2":
            solver, force_superlu = "direct", True
        elif s == "iter1":
            solver = "cg"
        elif s == "iter2":
            solver = "amg"
        elif s == "iter3":
            solver = "stream"
        elif s == "iter4":
            solver = "gamg"
        elif s in ("direct3", "direct4"):
            raise SystemExit("--solver %s is on the menu but not wired"
                             " yet -- available today: direct 1"
                             " (pardiso, the default), direct 2"
                             " (superlu), iter 1 (cheb), iter 2 (amg),"
                             " iter 3 (stream), iter 4 (gamg)\n\n%s"
                             % (solver_req, SOLVER_MENU))
        else:
            print(SOLVER_MENU)
            raise SystemExit("unknown --solver %r" % solver_req)
    # D output frame: --material (ply axes, the DEFAULT) | --global (SG
    # axes, the frame every pre-flag .SM was written in).  A flag, not an
    # analysis -- strip it the same way; the last one given wins.
    frame = "material"
    for a in argv:
        if str(a).strip().lower() in ("--material", "--global"):
            frame = str(a).strip().lower().lstrip("-")
    argv = [a for a in argv
            if str(a).strip().lower() not in ("--material", "--global")]
    if not 1 <= len(argv) <= 2 or argv[0] in ("-h", "--help"):
        print(__doc__)
        print(SOLVER_MENU)
        return 2
    path = argv[0]
    if not os.path.exists(path):
        alt = os.path.splitext(path)[0] + ".yaml"
        raise SystemExit("no such file: %s%s" % (
            path, "" if not os.path.exists(alt) else
            "\ndid you mean %s ?" % alt))

    # an unfilled msh_to_yaml template: name the missing `materials:` fields
    # instead of failing deep inside the material parse (cheap line scan,
    # never a full parse)
    from .io.msh_to_yaml import check_filled
    _todo = check_filled(path)
    if _todo:
        raise SystemExit(_todo)

    from .sg_mesh import read_yaml_header, resolve_msg, sg_dim, node_span_dim
    from .sg_homo import plate_homo_2d

    hdr = read_yaml_header(path)
    analysis = str(argv[1] if len(argv) == 2
                   else hdr.get("analysis", "H")).strip().upper()
    if analysis not in ("H", "D"):
        raise SystemExit("the analysis argument must be H (homogenization)"
                         " or D (dehomogenization), got %r" % argv[1])
    if (analysis == "D" and str(hdr.get("n_model", "")) == "1"
            and str(hdr.get("aperiodic", "0")) not in ("0", "")
            and node_span_dim(path) == 3):
        raise SystemExit("refused: %s is a solid segment (n_model 1,"
                         " aperiodic 1, a 3-D mesh), and the segment route"
                         " has no recovery yet: run it without D"
                         % os.path.basename(path))
    if (analysis == "D" and str(hdr.get("n_model", "")) == "1"
            and node_span_dim(path) == 3):
        raise SystemExit("refused: %s is a periodic 3-D beam SG (n_model 1,"
                         " a 3-D mesh, beam axis mesh z), and the 3-D beam"
                         " SG has no recovery yet: run it without D for the"
                         " law, and recover the local fields on the 2-D"
                         " section SG of the same section"
                         % os.path.basename(path))
    import time as _time
    _t0 = _time.perf_counter()
    _MDL = {1: "beam", 2: "plate", 3: "3-D solid"}
    _ap = os.path.abspath(path).replace("\\", "/").split("/")
    print(" input     : %s" % (".../" + "/".join(_ap[-2:])
                               if len(_ap) > 2 else "/".join(_ap)))
    # engine, SG space and element type on ONE line; the mesh line below
    # then carries the dofs alone
    _eng, _dim, _otag, _d = resolve_msg(path), node_span_dim(path), "", None
    try:
        # mesh size up front (parse is npz-sidecar cached, so this costs
        # nothing the run would not pay later); guarded -- a print must
        # never kill an analysis on an exotic dialect
        from .sg_mesh import load_sg_input as _lsi
        _d = _lsi(path)
        _nc = _d.get("cells")
        # a list may be per-element ROWS (one connectivity list each, the
        # msh/sets dialect) or ragged BLOCKS of (Ei, npe_i) arrays (mixed
        # shell); rows count as themselves, blocks sum their cells
        if isinstance(_nc, (list, tuple)) and len(_nc):
            _c0 = _nc[0]
            _rows = (getattr(_c0, "ndim", None) == 1
                     or (isinstance(_c0, (list, tuple)) and len(_c0)
                         and not hasattr(_c0[0], "__len__")))
            _ne = len(_nc) if _rows else sum(len(c) for c in _nc)
            _npe = len(_c0) if _rows else None
        else:
            _ne = len(_nc)
            _npe = (int(_nc.shape[1])
                    if getattr(_nc, "ndim", 1) == 2 else None)
        # a 3-D cell arity names the element (the name alone carries the
        # order; other arities untagged)
        _otag = ({4: "- tet4", 10: "- tet10"}.get(_npe, "")
                 if _dim == 3 else "")
        del _ne
        _dofs = 3 * len(_d["nodes"])
    except Exception:
        _dofs = None
    # the conduction-only run (sg_thermal.conduction_only), decided from
    # the SG the header has just read (never a second read): its header
    # gives the conduction unknowns, and its dehomogenization is refused
    # here, before any solve and before any file is written.  A refused
    # input is left to plate_homo_2d, which names the reason.
    _cond = False
    if _d is not None:
        try:
            from .sg_thermal import conduction_only as _conduction_only
            _cond = _conduction_only(_d["materials"],
                                     int(hdr.get("n_model", 2)))
        except Exception:
            _cond = False
    print(" msg       : %s (%dD SG%s)" % (_eng, _dim, _otag))
    if _dofs is not None:
        if _cond:
            print(" dofs      : %d (conduction: one per node)"
                  % len(_d["nodes"]))
        else:
            print(" dofs      : %d" % _dofs)
    print(" analysis  : %s" % ("homo" if analysis == "H" else "dehom"))
    print(" macro     : %s, %s%s"
          % (_MDL.get(int(hdr.get("n_model", 2)), "?"),
             "conduction only" if _cond else
             "shear-refined" if int(hdr.get("refined", 0)) else "classical",
             ", aperiodic" if int(hdr.get("aperiodic", 0)) else ""))
    if _cond and analysis == "D":
        raise SystemExit("refused: %s gives no elastic constants, and"
                         " dehomogenization needs the elastic law"
                         % os.path.basename(path))
    if want_mesh:
        # --mesh does not replace the analysis, it GUARANTEES the figure:
        # drop the old PNG so the run's own plot step redraws it
        _png = os.path.splitext(path)[0] + "_mesh.png"
        if os.path.exists(_png):
            os.remove(_png)
    if force_superlu:
        from . import sg_assembly as _sga
        _sga.DIRECT_BACKEND = "superlu"
    if want_mesh and _d is not None:
        # --mesh also GUARANTEES the gmsh-2.2 twin <base>.msh (mat_id as
        # physical/elementary tags -- what the refinement chain and
        # `opensg msh_to_yaml` consume).  An existing .msh is KEPT: a
        # yaml is usually derived FROM a source mesh; never clobber it.
        _msh = os.path.splitext(path)[0] + ".msh"
        if not os.path.exists(_msh):      # keeping one is the silent case
            try:
                from .io.sc_to_yaml import write_msh as _write_msh
                _write_msh(_d, _msh)
                print(" mesh      : wrote %s" % os.path.basename(_msh))
            except Exception as _e:
                print(" mesh      : .msh export failed (%s)" % _e)
    # the solver line is printed by sg_homo once the family is RESOLVED
    # (an explicit --solver and an auto pick print identically)
    print("")

    # the terminal route is classical by default for EVERY macro model;
    # `refined: 1` in the file is the explicit upgrade.  For a dehom run
    # the .ff is peeked FIRST: its optional `q_reaction:` key is a
    # LOADING-side declaration the homogenization's load ladder consumes
    # (the yaml stays purely structural).
    base = os.path.splitext(path)[0]
    state = read_ff_state(base + ".ff") if analysis == "D" else None
    q_react = None if state is None else state.get("q_reaction")
    has_d2 = state is not None and any(
        state.get(k) is not None for k in ("dE11", "dE12", "dE22"))
    try:
        r = plate_homo_2d(path, refined=int(hdr.get("refined", 0)),
                          q_reaction=q_react,
                          solver=solver or "auto",
                          recovery=(analysis == "D"))
    except ValueError as _e:
        # an input the engine refuses (both frame-block spellings, ...):
        # its one-line reason, like the refusals above, not a traceback
        raise SystemExit("refused: %s" % _e)
    if r.get("conduction_only"):
        # no material gives elastic constants: the conductivity is the
        # whole result, and there is no elastic law to recover from
        print("Effective thermal conductivity  [y1 y2 y3]:")
        print(r["k_eff"])
        if analysis == "D":
            # reached only when the header could not read the SG: the
            # refusal above comes first on every SG it reads
            raise SystemExit("refused: %s gives no elastic constants, and"
                             " dehomogenization needs the elastic law"
                             % os.path.basename(path))
    else:
        print(r["law_title"] + ":")
        print(r["law"])
    if r.get("cte_eff") is not None:
        # the effective CTEs, when a material of the yaml mentions `cte`
        print("Effective CTE  [alpha11 alpha22 alpha33 2alpha23 2alpha13"
              " 2alpha12]:")
        print(r["cte_eff"])
    if r.get("thermal") is not None:
        # plate and beam laws: the thermal stress resultants and the free
        # thermal strains per unit temperature change
        _th = r["thermal"]
        print("Thermal stress resultants per unit temperature  [%s]:"
              % " ".join(_th["resultant_labels"]))
        print(_th["resultants"])
        print("Thermal strains per unit temperature  [%s]:"
              % " ".join(_th["strain_labels"]))
        print(_th["strains"])
    if analysis == "H":
        print("Homogenization stored in %s.out" % base)
        print("Time taken: %.2f sec" % float(r["solve_time"]))
        _print_gpu_peak()

    if analysis == "D":
        import numpy as np

        from .sg_dehom import dehom_fields, export_gauss, gauss_coords

        # state was already read above (its q_reaction fed the ladder)
        is_beam = int(r["n_model"]) == 1
        bforce = None
        if state is not None and state.get("EPS") is not None:
            # 0: strain identifier -- consumed DIRECTLY, the law never
            # enters the loading side
            eps = np.asarray(state["EPS"], float)
            print("macro state: 0: (global strain, used directly)")
        elif state is not None and is_beam:
            # the beam FORCE seeds the recovery chain itself (F' = R1 F
            # exact; sg_dehom.dehom_fields' beam_force driver)
            eps, bforce = None, np.asarray(state["FF"], float)
            if int(r.get("refined", 1)) == 0:
                print("macro state: 1:/FF (beam force; refined: 0 --"
                      " [F1 M1 M2 M3] through the 4x4 law, F2 = F3 = 0)")
            else:
                print("macro state: 1:/FF (beam force, seeds the recovery"
                      " chain directly)")
        elif state is not None:
            eps = np.linalg.solve(np.asarray(r["C_eff"], float),
                                  state["FF"])
            print("macro state: 1:/FF (force, inverted through C_eff)")
        else:
            eps = hdr.get("epsilon_bar")
            if eps is None or len(eps) != 6:
                raise SystemExit(
                    "analysis D needs the macro state: either %s.ff (u, theta,"
                    " C, FF) or `epsilon_bar:` in the yaml header"
                    % os.path.basename(base))
            eps = np.asarray([float(x) for x in eps], float)
        # the Eq. 63 refined recovery: strain-derivative + Q drivers
        # ride in the .ff as OPTIONAL keys; a classical run (refined: 0)
        # cannot consume them -- warn instead of silently dropping
        dE1 = dE2 = Qff = None
        if state is not None and (state.get("dE1") is not None
                                  or state.get("dE2") is not None):
            if r.get("V11bar") is None:
                print("note: %s.ff carries strain derivatives, but the"
                      " yaml ran classical (refined: 0) -- V2 recovery"
                      " skipped; set `refined: 1` to use them"
                      % os.path.basename(base))
            else:
                dE1, dE2 = state.get("dE1"), state.get("dE2")
                Qff = state.get("Q")
                print("V2 recovery: deps_dx1/deps_dx2 drive the Eq. 63"
                      " refined term%s" % ("" if Qff is None else
                                           ", Q-consistency rescale on"))
        qt6 = qb6 = None
        if state is not None and (state.get("qt6") is not None
                                  or state.get("qb6") is not None):
            if r.get("V1Lt") is None:
                print("note: %s.ff carries face pressures (qt6/qb6),"
                      " but this SG stores no load ladder (needs a"
                      " refined single-batch plate run) -- pressure"
                      " recovery skipped" % os.path.basename(base))
            else:
                qt6, qb6 = state.get("qt6"), state.get("qb6")
                print("q recovery: face pressure drives the load-ladder"
                      " term (qt %s, qb %s)"
                      % ("-" if qt6 is None else "%g" % qt6[0],
                         "-" if qb6 is None else "%g" % qb6[0]))
        dE11 = dE12 = dE22 = None
        if state is not None and any(
                state.get(k) is not None
                for k in ("dE11", "dE12", "dE22")):
            if r.get("V21") is None:
                print("note: %s.ff carries second strain derivatives"
                      " (d2eps_*), but this SG stores no V2 chains"
                      " (needs a refined single-batch plate run)"
                      " -- second-order recovery skipped"
                      % os.path.basename(base))
            else:
                dE11 = state.get("dE11")
                dE12 = state.get("dE12")
                dE22 = state.get("dE22")
                print("V2 second order: d2eps drive the Eq. 64-66"
                      " recovery (Yu Eq. 50 on the drivers; NO detilt)")
        # the higher-derivative families, keyed by their multi-index --
        # collected only if the .ff carries them (see read_ff_state)
        dEhi = {}
        if state is not None:
            for _k in ("111", "112", "122", "222",
                       "1111", "1112", "1122", "1222", "2222"):
                _v = state.get("dE" + _k)
                if _v is not None:
                    dEhi[_k] = _v
            if dEhi:
                print("Eq. 50 driver conversion: %d higher-derivative"
                      " families present (%s)"
                      % (len(dEhi), " ".join(sorted(dEhi))))
        if is_beam:
            if int(r.get("refined", 1)) == 0:
                print("recovery  : classical (refined: 0) -- zeroth-order"
                      " V0 warping, the 4x4 law; F2/F3 refused")
            else:
                print("recovery  : generalized Timoshenko, F' = R1 F --"
                      " zeroth-order V0 + first-order V1 warping"
                      " (prismatic, no distributed load)")
        try:
            Gam, Sig, U = dehom_fields(r, eps, dE1=dE1, dE2=dE2, Q=Qff,
                                       qt6=qt6, qb6=qb6,
                                       dE11=dE11, dE12=dE12, dE22=dE22,
                                       dEhi=(dEhi or None),
                                       beam_force=bforce)
        except ValueError as _e:
            # a refused macro state or frame (refined: 0 with F2/F3, a
            # frame that is not a rotation): its one-line reason
            raise SystemExit("refused: %s" % _e)
        if is_beam:
            # the resultants the field integrates to, from the law: what
            # a reader of the files gates the recovered field against
            from .sg_dehom import beam_expected_resultants
            _ex = beam_expected_resultants(
                r, epsilon_bar=(eps if bforce is None else None),
                beam_force=bforce)
            _f = lambda a: " ".join("%.10g" % x for x in a)  # noqa: E731
            print("expected resultants [F1 F2 F3 M1 M2 M3] = [%s]"
                  % _f(_ex["expected"]))
            if int(r.get("refined", 1)) != 0:
                print("  = applied [%s] + Delta F_cl on [F1 M1 M2 M3] ="
                      " [%s] (the classical excess of the generalized-"
                      "Timoshenko recovery, as in VABS 4.1; it depends on"
                      " the section origin)" % (_f(_ex["F"]),
                                                _f(_ex["dF_cl"])))
        # recovery computes in the SG-global frame (per-element frame
        # and block angle baked into C_ess); the default output rotates
        # each element into its PLY frame
        if frame == "material":
            from .sg_dehom import material_frame_fields
            Gam, Sig = material_frame_fields(Gam, Sig, r)
            frame_note = ("material (ply axes: the element frame, then"
                          " theta = +angle about its 3-axis; U stays"
                          " SG-global)")
            print("output frame: MATERIAL (ply) -- pass --global for the"
                  " SG axes")
            if r.get("ply_angles_as_given"):
                print("note: material%s %s: a stored 6x6 (type 2) with no"
                      " `angle` -- its C is used as written, so its ply"
                      " axes here are the element frame (right only if"
                      " that C is not pre-rotated)"
                      % ("s" if len(r["ply_angles_as_given"]) > 1 else "",
                         ", ".join(str(m) for m in
                                   r["ply_angles_as_given"])))
        else:
            frame_note = "global (SG axes)"
            print("output frame: GLOBAL (SG axes)")
        if state is not None:
            # total displacement = macro rigid motion + SG warping:
            # U_i = u_i + (C_ij - d_ij) y_j + w_i  (VABS recovery form)
            xy = np.asarray(gauss_coords(r))
            xy = xy.reshape(-1, xy.shape[-1])      # (N, n_sg), n_sg = 1..3
            # y in the U components: the SG coordinates take the LAST
            # n_sg slots, as in the x y z columns of the .U/.SM files (a
            # beam section is (0, y2, y3), a 1-D plate SG (0, 0, z)).
            # 2.1.0 put them in the first slots, wrong for theta or C.
            n_sg = min(3, xy.shape[1])
            y = np.zeros((xy.shape[0], 3))
            y[:, 3 - n_sg:] = xy[:, :n_sg]
            rig = state["u"] + y @ (state["C"] - np.eye(3)).T
            U = np.asarray(U).reshape(-1, 3) + rig
            U = U.reshape(np.asarray(Gam).shape[:-1] + (3,))
        # u_rigid: the .U, _elemental.U and .vtk titles say whether U
        # holds the .ff rigid motion added above
        export_gauss(r, Gam, Sig, base + "_dehom", U_eqd=U,
                     frame=frame_note, frame_kind=frame,
                     u_rigid=state is not None)
        print("Local field files are computed and stored.")
        print("Time taken: %.2f sec" % (_time.perf_counter() - _t0))
        _print_gpu_peak()
    return 0


def _print_gpu_peak():
    """One line of TRUE device usage after a GPU run -- the nvidia-smi /
    Colab gauge shows the XLA preallocation pool (75% of the card), not
    what the run needed.  Silent on CPU and on any backend that does not
    expose memory_stats."""
    try:
        import jax as _jax
        dev = _jax.local_devices()[0]
        if dev.platform != "gpu":
            return
        peak = dev.memory_stats().get("peak_bytes_in_use")
        if peak:
            print("GPU peak: %.1f GB" % (peak / 1e9))
    except Exception:
        pass


def read_ff_state(path):
    """The macro state of a dehomogenization, from <yaml stem>.ff.

    The file is the analysis's loading side, kept out of the SG yaml
    (which describes the structure alone).  Four blocks, all optional
    except FF:

        u:     [u1 u2 u3]          macro displacement
        theta: [t1 t2 t3]          macro rotation [rad], about y1 y2 y3
        C:     3x3 rows            direction cosines of the macro frame;
                                   defaults to the rotation `theta` builds
        FF:    [6 values]          generalized macro forces, in the same
                                   order as the model's stiffness --
                                   plate [N11 N22 N12 M11 M22 M12],
                                   beam  [F1 F2 F3 M1 M2 M3],
                                   solid [S11 S22 S33 S23 S13 S12]

    OPTIONAL refined-recovery drivers (plate, refined: 1 only):

        Q:         [Q1 Q2]         transverse shear resultants -- turns
                                   on the Q-consistency rescale of the
                                   recovered sigma_13/sigma_23
        deps_dx1:  [6 values]      d/dx1 of the plate strain measures
        deps_dx2:  [6 values]      d/dx2 -- both in the engineering
                                   order [e11 e22 2e12 k11 k22 2k12];
                                   they drive the Eq. 63 V2 term
        qt6:       [6 values]      TOP-face pressure and its in-plane
                                   derivatives [q q,1 q,2 q,11 q,12
                                   q,22], q positive pushing INTO the
                                   face -- drives the load-ladder
                                   recovery (sigma33 face content,
                                   sigma22 load content)
        qb6:       [6 values]      same for the BOTTOM face
        q_reaction: uniform | tau  how the pressure load column reacts
                                   its net face force inside the cell:
                                   'uniform' (default, the <w> = 0 KKT
                                   reaction) or 'tau' (along the cell's
                                   own sigma_xz path under unit Q1 --
                                   for in-plane-heterogeneous cells,
                                   see plate_homo_2d's q_reaction
                                   docstring).  A LOADING declaration,
                                   so it lives here, not in the yaml
        d2eps_dx1dx1: [6 values]   SECOND derivatives of the plate
        d2eps_dx1dx2: [6 values]   measures (E,11 E,12 E,22) -- drive
        d2eps_dx2dx2: [6 values]   the Eq. 64-66 second-order two-chain
                                   recovery (2-D plate SGs)

    The macro strain is C_eff^-1 FF, and u/C add the rigid motion to the
    recovered displacement.

    In:  path str -- <base>.ff
    Out: dict {u (3,), theta (3,), C (3, 3), FF (6,), dE1 (6,)|None,
         dE2 (6,)|None, Q (2,)|None, qt6 (6,)|None, qb6 (6,)|None} |
         None when the file is absent or is not this format (a
         whitespace station table, the 1-D plate field route, reads as
         None)."""
    import numpy as np
    import yaml as _yaml

    if not os.path.exists(path):
        return None
    try:
        d = _yaml.safe_load(open(path))
    except _yaml.YAMLError:
        return None
    # the macro state may be strain (key 0, PREFERRED -- consumed
    # directly, no C_eff^-1), force (key 1, or the legacy FF:), or both
    if not isinstance(d, dict) or not any(
            k in d for k in (0, 1, "FF")):
        return None
    if 0 not in d and 1 not in d and "FF" in d:
        # legacy force-only file: upgrade it on the spot so the 0:/1:
        # identifiers become the on-disk convention everywhere
        try:
            with open(path, "a") as fh:
                fh.write("# upgraded: 1: is the force identifier"
                         " (== FF)\n")
                fh.write("1: [%s]\n" % ", ".join(
                    "%.10g" % float(v) for v in d["FF"]))
            print("note: %s upgraded in place (legacy FF: -> 1:)"
                  % os.path.basename(path))
        except OSError:
            pass
    u = np.asarray(d.get("u", [0.0, 0.0, 0.0]), float).reshape(3)
    th = np.asarray(d.get("theta", [0.0, 0.0, 0.0]), float).reshape(3)
    if d.get("C") is not None:
        C = np.asarray(d["C"], float).reshape(3, 3)
    else:                                   # small-rotation frame from theta
        C = np.eye(3) + np.array([[0.0, -th[2], th[1]],
                                  [th[2], 0.0, -th[0]],
                                  [-th[1], th[0], 0.0]])
    opt = lambda k, n: (None if d.get(k) is None else       # noqa: E731
                        np.asarray(d[k], float).reshape(n))
    ff = d.get(1, d.get("FF"))
    return {"u": u, "theta": th, "C": C,
            # the RAW `C:` when the file states one, so a consumer that
            # needs a different frame convention (io.ff_to_glb wants the
            # SCManual transpose) can tell "the user gave me this frame"
            # from "I synthesised it from theta" -- None means synthesised
            "C_explicit": (None if d.get("C") is None else C),
            "EPS": opt(0, 6),
            "FF": (None if ff is None
                   else np.asarray(ff, float).reshape(6)),
            "dE1": opt("deps_dx1", 6), "dE2": opt("deps_dx2", 6),
            "Q": opt("Q", 2),
            "qt6": opt("qt6", 6), "qb6": opt("qb6", 6),
            "dE11": opt("d2eps_dx1dx1", 6),
            "dE12": opt("d2eps_dx1dx2", 6),
            "dE22": opt("d2eps_dx2dx2", 6),
            # THIRD/FOURTH derivatives, OPTIONAL.  Yu's Eqs. 63/64/66
            # are written in the CLASSICAL measure throughout, so the
            # DERIVATIVE drivers need the same Eq. 50 conversion the
            # zeroth-order one gets: eps,a = R,a - D_b c,ba costs a
            # third derivative of R, eps,ab = R,ab - D_b c,bab a fourth
            # (c is itself built from second derivatives).  When these
            # keys are absent the drivers keep their Reissner values and
            # the run is bit-identical to before.
            "dE111": opt("d3eps_dx1dx1dx1", 6),
            "dE112": opt("d3eps_dx1dx1dx2", 6),
            "dE122": opt("d3eps_dx1dx2dx2", 6),
            "dE222": opt("d3eps_dx2dx2dx2", 6),
            "dE1111": opt("d4eps_dx1dx1dx1dx1", 6),
            "dE1112": opt("d4eps_dx1dx1dx1dx2", 6),
            "dE1122": opt("d4eps_dx1dx1dx2dx2", 6),
            "dE1222": opt("d4eps_dx1dx2dx2dx2", 6),
            "dE2222": opt("d4eps_dx2dx2dx2dx2", 6),
            "q_reaction": (str(d["q_reaction"]).strip().lower()
                           if d.get("q_reaction") else None)}
