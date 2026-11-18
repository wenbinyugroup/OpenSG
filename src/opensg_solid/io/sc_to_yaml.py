"""sc_to_yaml.py -- SwiftComp `.sc` -> OpenSG solid SG yaml (+ gmsh `.msh`)
for ANY structure gene, so the SG examples never depend on a private
parser.  This module is the CANONICAL converter; the historical path
opensg_solid.rm_plate_1D.helper.sc_to_yaml re-exports it unchanged.

The .sc anatomy this reads (SwiftComp MSG-native input):

    <model header lines>            1-3 short records (submodel flags etc.);
                                    a beam deck has 4 records: submodel /
                                    k11 k12 k13 / cos11 cos21 / analysis
                                    elem_flag trans_flag temp_flag (THE
                                    3-D BEAM DECK)
    dim  n_nodes  n_elems  n_mats  ...   <- the META line (>= 5 integers)
    <n_nodes>  id  x [y [z]]
    <n_elems>  id  mat_id  conn... (zero-padded; the zeros are NOT nodes)

    Element slot conventions (MEASURED over the 20 Sandwich_SC_files decks,
    54 + 72,318 + 14,069 elements -- see the read_sc comments):
      1-D 5-node   [end, end, 25%, 75%, 50%]  -> reordered at read to the
                   gmsh/basix [end, end, 25%, 50%, 75%]
      2-D tri3     slots 1-3, CCW, kept as-is
      3-D tet10    corners in slots 1-4, slot 5 = 0, midsides in slots
                   6-11 on edges (12,23,13,14,24,34) -> midsides reordered
                   at read to the GMSH tet10 edge order (12,23,13,14,34,24);
                   the gmsh->basix hop happens in sg_homo._to_basix_order
      3-D 9-slot   a tet10 whose last midside COLUMN was zeroed at write
                   time (BCC/SW_2UC_45/90.sc): degraded to the 4 corner
                   nodes (straight tet4), orphan midside nodes compacted
    per material:
        mat_id  mat_type  n
        <aux line: temperature  density>
        mat_type 0: E  nu                     (isotropic)
        mat_type 1: E1 E2 E3 / G12 G13 G23 / v12 v13 v23  (orthotropic)
        mat_type 2: 21 constants, upper-triangular 6x6 C over SIX lines
                    (these are typically PRE-ROTATED ply stiffnesses)
    <trailing scale line>           (volume/thickness normalization; a
                                    3-D beam deck: the period length
                                    along y1)

WHAT THE EMITTED YAML CARRIES (the format opensg_solid reads today):

    n_model / refined   the analysis header, with the same trailing
                        comments the shipped example yamls use.  n_model
                        is guessed from the SG dimension -- a 3-D SG is a
                        solid (3), a 1-D/2-D SG a plate (2) -- and the
                        `n_model=` argument overrides the guess.
    omega               OPTIONAL, see the rule below.
    nodes/cells/mat_id/materials
                        the mesh, cells 0-based, mat_id 1-based.
                        Materials come out in the form build_material_C
                        accepts: `type` 0 (E/nu), 1 (nine `engineering`
                        constants) or 2 (stored 6x6 `C`), plus `angle`
                        (deg) and `density` when the .sc carries them.
                        The .sc `aux` line is NOT carried over: its only
                        payload is the density, which is emitted as the
                        `density:` key.

    NO `dim:`   -- load_sg_input infers the SG dimension from the mesh.
    NO `scale:` -- the SG measure omega is MEASURED from the mesh.

THE 3-D BEAM DECK (n_model 1 on a deck with nSG 3).  SwiftComp's beam
model takes y1 as the beam axis, so a 3-D beam SG lists its nodes as
`id y1 y2 y3`.  OpenSG's 3-D beam SG follows the solid segment route's
axes (sg_segment.py, THE CONTRACT): mesh z is the beam axis x1, mesh x is
x2, mesh y is x3.  convert() therefore writes such a deck as

    nodes        mesh (x, y, z) = (y2, y3, y1): the cyclic permutation
                 the 2-D beam deck already follows (y2 -> x, y3 -> y), so
                 hex8 / tet4 / tet10 connectivity keeps its orientation
                 (an even permutation, det J unchanged) and is copied as is
    orientation  one row per element in the 2-D beam SG spelling (each
                 axis e1, e2, e3 by its mesh components (x, y, z) =
                 (x2, x3, x1)): the global frame [0,0,1, 1,0,0, 0,1,0],
                 i.e. the material axes 1, 2, 3 = y1, y2, y3, SwiftComp's
                 own default.  A layer `angle:` stays on the material and
                 turns about material axis 3 = y3, as SwiftComp's layer
                 table does.
    header       n_model 1, `refined:` from the deck's submodel line
                 (0 classical -> 0, 1 Timoshenko -> 1) unless the caller
                 states it, and NO `aperiodic:` key: a SwiftComp beam SG
                 is periodic along y1.

The deck's beam header must be the one SwiftComp reads for a beam (the
vendor beam2D.sc1 and SwiftComp-solved 3-D beam decks): the submodel
line, the curvature line k11 k12 k13, the oblique pair cos11 cos21, the
control line analysis elem_flag trans_flag temp_flag.  The converter
refuses, before writing anything, a deck whose header is not that
(a plate or solid deck given n_model 1, or comment text in a header
record: comments are not read), a Vlasov or trapeze submodel,
an initial curvature or oblique section (the yaml has no slot for them),
and a nonzero control flag (a trans_flag 1 frame block, a thermal
material layout: read_sc reads neither).  2-D beam decks and every
plate / solid deck are written exactly as before.  An up-to-date
<base>.yaml of a 3-D beam deck is kept (hand edits win) only when it is
the deck's mesh on these axes; a yaml OpenSG 2.1.1 wrote (the deck's
own axes, no orientation block) or one that no longer matches the deck
is refused before anything is written (convert, beam3d_kept_cause).

THE `omega:` RULE.  The solver measures omega itself (sg_assembly:
3-D SG -> node bounding-box VOLUME, i.e. the periodic unit cell; a
plate SG -> the in-plane span(s); see compute_homogenized_constants) and
the yaml header key `omega:` is consumed in ONE case only -- n_model 3,
where sg_homo rescales C_eff by omega_measured/omega_user.  The .sc
trailing line is therefore written out only when it can be both used and
trusted: n_model 3 AND a 3-D SG (the branch whose measure is exactly the
node bounding box) AND a positive finite value differing from that
bounding-box volume by more than 1e-6 relative.  In every other case the
trailing value is dropped -- it is not an SG measure the solver would
consume, and in the shipped 1-D/2-D files it is variously the in-plane
span (RHC_SW_2UC_45.sc: 35.248 = the measured omega already) or a
left-over material constant -- and convert() prints a one-line note when
the dropped value disagrees with the measurement.  A 3-D beam deck is the
one case where the trailing value is not a volume: SwiftComp writes the
period length along y1 there, the same quantity the 3-D beam SG measures
(omega = the mesh z span after the permutation), so a matching value is
dropped without a note, and beam3d_omega_note (not header_omega) prints
one only when the two differ by more than 1e-6 relative.

# ----------------------------------------------------------------------------
# ALL VARIABLES USED IN THIS MODULE
# ----------------------------------------------------------------------------
# inputs
#   sc_path, out_base   the .sc input; basename of the emitted sidecars
#   n_model, refined    the yaml analysis header (n_model None = guess)
# working
#   lines, meta_idx     the whitespace-stripped .sc; index of the META line
#   dim, n_nodes, n_elems, n_mats   the META line integers
#   conn, mat_id        0-based element connectivity; 1-based material ids
#   aux                 the .sc per-material line [temperature, density]
#   meas                the bounding-box SG measure of the emitted n_model
#   scale               the .sc trailing value (read_sc; 1.0 when absent)
#   yml, msh            convert()'s output paths <base>.yaml, <base>.msh
#   note                convert()'s one-line note on a dropped trailing
#                       value (header_omega; beam3d_omega_note for a 3-D
#                       beam deck), None when there is nothing to say
#   head                the .sc records before the META line (token lists)
#   shape               beam_header's token count of each header record
#                       (a beam deck: [1, 3, 2, 4]; a plate deck [1, 2, 4],
#                       a solid deck [1, 4] or [4])
#   hdr                 convert()'s parsed beam header (beam_header's dict
#                       {submodel, curv, oblique, control}), stored as
#                       sc["header"] for a 3-D beam deck
#   beam_note           convert()'s note when a stated refined differs
#                       from the deck's submodel line
#   period              a 3-D beam deck's mesh z span (the y1 period) that
#                       the .sc trailing value is compared with
#   submodel, curv, oblique, control
#                       a beam deck's header: the submodel (0 classical,
#                       1 Timoshenko, 2 Vlasov, 3 trapeze), the initial
#                       curvatures k11 k12 k13, the oblique cosines
#                       cos11 cos21, the control flags analysis elem_flag
#                       trans_flag temp_flag
#   BEAM3D_PERM         node columns (y1, y2, y3) -> mesh (x, y, z) =
#                       (y2, y3, y1) of a 3-D beam deck
#   BEAM_GLOBAL_FRAME   the global frame row in the beam spelling
#   orientation         (E, 9) frame rows written for a 3-D beam deck
#   kept                convert()'s load_sg_input dict of an up-to-date
#                       <base>.yaml (the keep branch)
#   yaml_n_model        that yaml's `n_model:` header (yaml_header_int;
#                       None when absent)
#   cause               beam3d_kept_cause's reason why a kept 3-D beam
#                       yaml is not the deck's SG on the 3-D beam axes
#                       (None: keep it); raised with the remedy
#   raw, want, yn       the deck's nodes as read (deck_nodes), the same
#                       under BEAM3D_PERM, the kept yaml's nodes
#   n_cells, frames     the kept yaml's element count and orientation rows
#   tol, gap            the node match tolerance (_KEEP_NODE_RTOL of the
#                       largest deck coordinate) and the largest difference
#   _KEEP_NODE_RTOL     1e-12 of the largest deck coordinate: the kept
#                       nodes vs the deck's parsed nodes (finer than the
#                       printed digits: a hand-moved node is refused)
# outputs
#   sc                  {dim, nodes, cells, mat_id, materials, scale}
#                       (+ orientation, header for a 3-D beam deck)
#   <base>.yaml         header + nodes/cells/mat_id[/orientation]/materials
#   <base>.msh          gmsh v2.2, material id as physical/elementary tag
# ----------------------------------------------------------------------------
"""
import os

import numpy as np
import yaml

_HDR_MSG = ("msg: solid      # the ENGINE this SG belongs to (opensg_solid); "
            "`opensg <yaml>` dispatches on it\n")
_HDR_N_MODEL = ("n_model: %d      # 1 = beam, 2 = plate, 3 = solid -- the "
                "macro model this SG homogenizes to\n")
_HDR_REFINED = ("refined: %d      # 0 = classical (plate ABD / beam EB); "
                "1 = shear-refined (plate ABDG / beam Timoshenko)\n")
_HDR_OMEGA = ("omega: %.10g      # SG measure from the .sc trailing line "
              "(3-D solid; wins over the measured unit-cell volume)\n")

_OMEGA_RTOL = 1e-6

BEAM3D_PERM = [1, 2, 0]            # mesh (x, y, z) = (y2, y3, y1)
BEAM_GLOBAL_FRAME = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def read_sc(path):
    """Parse a .sc file.

    In:  path str -- the SwiftComp .sc
    Out: dict {dim int, nodes (n, 3) float, cells (list of 0-based
         connectivity lists), mat_id (n_elems,) int (1-based, as in the
         file), materials {id: {type, aux, E/nu | engineering | C}},
         scale float (the trailing normalization line, 1.0 when absent)}.
    """
    with open(path) as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]
    meta_idx = -1
    for i, ln in enumerate(lines):
        parts = ln.split()
        if len(parts) >= 5:
            meta_idx = i
            dim, n_nodes, n_elems, n_mats = (int(parts[0]), int(parts[1]),
                                             int(parts[2]), int(parts[3]))
            n_slave = int(parts[4])
            n_layer = int(parts[5]) if len(parts) >= 6 else 0
            break
    if meta_idx == -1:
        raise ValueError("no META line (>=5 integers) in %s" % path)

    nodes = np.zeros((n_nodes, 3))
    for ln in lines[meta_idx + 1: meta_idx + 1 + n_nodes]:
        p = ln.split()
        i = int(p[0]) - 1
        for d in range(dim):
            nodes[i, d] = float(p[1 + d])

    cells, mat_id = [], []
    n_degraded = 0
    e0 = meta_idx + 1 + n_nodes
    for ln in lines[e0: e0 + n_elems]:
        p = ln.split()
        mat_id.append(int(p[1]))
        conn = [int(n) - 1 for n in p[2:] if int(n) != 0]
        if dim == 3 and len(conn) == 10:
            # the .sc tet10 slot convention (measured on BCC/CoreUC.sc +
            # Plate_coarse.sc, 14,069/14,069 elements): 4 corners, slot 5
            # = 0, the 6 midsides in slots 6-11 on edges (12, 23, 13, 14,
            # 24, 34).  gmsh type 11 wants (12, 23, 13, 14, 34, 24), so
            # the last two midsides swap -> yaml/.msh carry GMSH order.
            raw = p[2:]
            conn = [int(n) - 1 for n in (raw[:4] + raw[5:11])]
            conn = conn[:8] + [conn[9], conn[8]]
        elif dim == 3 and len(conn) == 9:
            # e.g. SW_2UC_45.sc: a tet10 whose 6th midside COLUMN (slot
            # 11, edge 34) was zeroed at write time -- the stored slots
            # cannot make a complete quadratic tet, so keep the 4 corner
            # nodes (slots 1-4, verified right-handed) as a straight
            # tet4; the orphaned midside nodes are compacted out below.
            conn = conn[:4]
            n_degraded += 1
        elif dim == 3 and len(conn) not in (4, 8):
            # an element that is not tet4/hex8/tet10 under the measured
            # slot convention: refuse loudly instead of emitting phantom
            # node 0 / -1 entries.
            raise ValueError(
                "%s: 3-D element %s has %d nonzero connectivity slots -- "
                "not tet4/hex8/tet10 (nor a 9-slot truncated tet10); "
                "confirm this file's SwiftComp slot convention before "
                "converting" % (path, p[0], len(conn)))
        elif dim == 1 and len(conn) == 5:
            # the .sc 5-node interval order is [end, end, 25%, 75%, 50%]
            # (measured 54/54 elements over all six 1-D Sandwich decks);
            # gmsh type 27 AND the engine's equispaced basix interval-P4
            # both want [end, end, 25%, 50%, 75%] -- swap the last two.
            # Fed unswapped nothing raises: det J flips sign inside the
            # element and the ABD comes out silently wrong.
            conn = [conn[0], conn[1], conn[2], conn[4], conn[3]]
        cells.append(conn)

    if n_degraded:
        # the truncated-tet10 corners reference only part of the node
        # table; the unreferenced midside nodes would enter the periodic
        # boundary map as zero-stiffness DOFs, so compact them out
        used = sorted({n for c in cells for n in c})
        remap = {o: i for i, o in enumerate(used)}
        nodes = nodes[used]
        cells = [[remap[n] for n in c] for c in cells]
        print("read_sc: %s: %d truncated-tet10 elements (midside column "
              "zeroed at write time) degraded to their 4 corner nodes; "
              "%d orphaned midside nodes compacted out"
              % (os.path.basename(path), n_degraded, n_nodes - len(used)))

    # SCManual 8.2 block order after the elements: [nslave slave/master
    # pairs] then [nlayer `layer_id mate_id angle` lines] then the
    # material blocks.  With nlayer /= 0 the elements' second field just
    # read is a LAYER id, resolved to per-layer materials below.
    k = e0 + n_elems + n_slave
    layers = {}
    for _ in range(n_layer):
        p = lines[k].split()
        layers[int(p[0])] = (int(p[1]), float(p[2]))
        k += 1

    materials = {}
    for _ in range(n_mats):
        head = lines[k].split()
        mid, mtype = int(head[0]), int(head[1])
        aux = lines[k + 1].split()          # temperature  density
        m = {"type": mtype, "aux": [float(v) for v in aux]}
        if mtype == 0:
            p = lines[k + 2].replace("E+", "e+").replace("E-", "e-").split()
            m["E"], m["nu"] = float(p[0]), float(p[1])
            k += 3
        elif mtype == 1:
            vals = []
            j = k + 2
            while len(vals) < 9:
                vals += [float(v) for v in lines[j].split()]
                j += 1
            m["engineering"] = vals            # E1 E2 E3 G12 G13 G23 v12 v13 v23
            k = j
        else:                                   # type 2: upper-tri 6x6 C
            C = np.zeros((6, 6))
            j = k + 2
            for r in range(6):
                row = [float(v) for v in lines[j].split()]
                C[r, r:r + len(row)] = row
                C[r:r + len(row), r] = row
                j += 1
            m["C"] = C.tolist()
            k = j
        materials[mid] = m
    scale = float(lines[k].split()[0]) if k < len(lines) else 1.0

    if n_layer:
        # per-layer materials: the layer's material card with the layup
        # angle re-attached as `angle:` -- the exact inverse of
        # sg_input.write_sc's angle_mode="layers" (which writes the ids
        # 1:1, so a round trip reproduces the original numbering)
        lay = {}
        for lid in sorted(layers):
            mid, ang = layers[lid]
            blk = dict(materials[mid])
            if ang != 0.0:
                blk["angle"] = ang
            lay[lid] = blk
        materials = lay

    return {"dim": dim, "nodes": nodes, "cells": cells,
            "mat_id": np.array(mat_id, int), "materials": materials,
            "scale": scale}


def read_header(path):
    """The .sc records before the META line, as token lists (the META
    line found by read_sc's rule: the first record with >= 5 tokens).

    In:  path str -- the SwiftComp .sc
    Out: list[list[str]] -- one token list per nonblank header record."""
    head = []
    with open(path) as f:
        for ln in f:
            parts = ln.split()
            if not parts:
                continue
            if len(parts) >= 5:
                return head
            head.append(parts)
    raise ValueError("no META line (>=5 integers) in %s" % path)


def beam_header(path):
    """Parse and check a SwiftComp BEAM deck's header for the 3-D beam
    branch: submodel / k11 k12 k13 / cos11 cos21 / analysis elem_flag
    trans_flag temp_flag (the layout of the vendor beam2D.sc1 and of the
    SwiftComp-solved beam decks).  Refuses what the yaml cannot carry:
    a non-numeric (commented) header token, a header whose record token
    counts (`shape`) are not [1, 3, 2, 4], a submodel other than 0 or 1,
    nonzero curvatures, an oblique pair other than (1, 0) and any
    nonzero control flag.

    In:  path str -- the .sc
    Out: dict {submodel int (0 | 1), curv [3 float], oblique [2 float],
         control [4 int]}; ValueError naming the cause otherwise."""
    head = read_header(path)
    for rec in head:                        # comments first: a commented
        for tok in rec:                     # record also has the wrong shape
            try:
                float(tok)
            except ValueError:
                raise ValueError(
                    "%s: the header record %r before the size line is not "
                    "numeric -- comments are not read; remove the comment "
                    "text from the deck's header lines" % (path, " ".join(rec)))
    shape = [len(r) for r in head]
    if shape != [1, 3, 2, 4]:
        raise ValueError(
            "%s: n_model 1 on a 3-D SG needs a SwiftComp BEAM deck header "
            "(4 records before the size line: submodel / k11 k12 k13 / "
            "cos11 cos21 / analysis elem_flag trans_flag temp_flag), but "
            "the records before the size line hold %s values -- a plate "
            "deck has [1, 2, 4], a solid deck [1, 4] or [4].  Convert the "
            "deck with the n_model it was written for, or write its beam "
            "header" % (path, shape))
    try:
        submodel = int(head[0][0])
        curv = [float(v) for v in head[1]]
        oblique = [float(v) for v in head[2]]
        control = [int(v) for v in head[3]]
    except ValueError:
        raise ValueError(
            "%s: the beam deck header %r has a non-integer submodel or "
            "control flag; write them as integers" % (path, head))
    if submodel not in (0, 1):
        raise ValueError(
            "%s: the deck's submodel line is %d (%s); OpenSG's 3-D beam SG "
            "gives the classical (0) or the Timoshenko (1) model only -- set "
            "the submodel line to 0 or 1" % (
                path, submodel,
                {2: "Vlasov", 3: "trapeze"}.get(submodel, "unknown")))
    if any(k != 0.0 for k in curv):
        raise ValueError(
            "%s: the deck has the initial curvatures k11 k12 k13 = %s; the "
            "yaml has no slot for them and OpenSG's 3-D beam SG is "
            "straight -- refused (set them to 0 for a straight beam)"
            % (path, curv))
    if oblique != [1.0, 0.0]:
        raise ValueError(
            "%s: the deck's oblique line is cos11 cos21 = %s; OpenSG's 3-D "
            "beam SG is normal to its axis (1.0 0.0) and the yaml has no "
            "slot for an oblique section -- refused" % (path, oblique))
    if any(c != 0 for c in control):
        raise ValueError(
            "%s: the deck's control line analysis elem_flag trans_flag "
            "temp_flag = %s; this converter reads only 0 0 0 0 (an "
            "elastic deck without a per-element frame block or "
            "temperature data) -- a trans_flag 1 frame block or thermal "
            "material data would be read as the wrong records.  Write the "
            "frames as layer angles or pre-rotated type-2 materials"
            % (path, control))
    return {"submodel": submodel, "curv": curv, "oblique": oblique,
            "control": control}


def beam3d_to_contract(sc):
    """A 3-D beam deck's parsed mesh in the 3-D beam SG axes (sg_segment
    THE CONTRACT): nodes (y1, y2, y3) -> mesh (x, y, z) = (y2, y3, y1),
    connectivity unchanged (a cyclic permutation keeps det J > 0), and the
    global frame row in the beam spelling on every element.

    In:  sc dict (read_sc) of a deck with dim 3
    Out: a new dict with the same keys, nodes permuted, plus
         orientation (E, 9) float."""
    out = dict(sc)
    out["nodes"] = np.asarray(sc["nodes"], float)[:, BEAM3D_PERM]
    out["orientation"] = np.tile(np.asarray(BEAM_GLOBAL_FRAME, float),
                                 (len(sc["cells"]), 1))
    return out


def deck_meta(path):
    """The META line of a .sc (read_sc's rule: the first record with >= 5
    tokens), without reading past it.

    In:  path str -- the SwiftComp .sc
    Out: (dim, n_nodes, n_elems) ints; ValueError when there is none."""
    with open(path) as f:
        for ln in f:
            parts = ln.split()
            if len(parts) >= 5:
                return int(parts[0]), int(parts[1]), int(parts[2])
    raise ValueError("no META line (>=5 integers) in %s" % path)


def deck_nodes(path):
    """The node table of a .sc as read_sc reads it (columns beyond `dim`
    zero), without the elements and materials -- the cheap half of a
    re-parse, for checking a kept yaml against its deck.

    In:  path str -- the SwiftComp .sc
    Out: (dim int, n_elems int, nodes (n_nodes, 3) float)."""
    dim, n_nodes, n_elems = deck_meta(path)
    nodes = np.zeros((n_nodes, 3))
    seen, got = False, 0
    with open(path) as f:
        for ln in f:
            parts = ln.split()
            if not parts:
                continue
            if not seen:
                seen = len(parts) >= 5          # the META line
                continue
            if got == n_nodes:
                break
            i = int(parts[0]) - 1
            for d in range(dim):
                nodes[i, d] = float(parts[1 + d])
            got += 1
    return dim, n_elems, nodes


def yaml_header_int(path, key):
    """An integer header key of an SG yaml (`n_model:`, `refined:`) read
    from the file's first 64 KiB without parsing the mesh, or None when
    the key is absent there.

    In:  path str -- the yaml; key str
    Out: int | None."""
    import re
    with open(path) as f:
        text = f.read(65536)
    m = re.search(r"^%s:\s*(-?\d+)" % re.escape(key), text, re.M)
    return int(m.group(1)) if m else None


_KEEP_NODE_RTOL = 1e-12     # a kept yaml's nodes vs the deck's parsed nodes


def beam3d_kept_cause(sc_path, kept, yaml_n_model=1):
    """Why an up-to-date <base>.yaml is NOT this 3-D beam deck's SG on the
    3-D beam SG axes, or None when it is (and may be kept: hand-edited
    header keys and comments win).

    The yaml must carry the deck's node and element counts, the deck's
    nodes under BEAM3D_PERM (mesh (x, y, z) = (y2, y3, y1)) to
    _KEEP_NODE_RTOL of the largest coordinate (convert() writes the
    parsed doubles exactly, so a hand-moved node fails) and one orientation row
    per element.  A yaml whose nodes are the deck's (y1, y2, y3) as mesh
    (x, y, z) without an orientation block is the OpenSG 2.1.1 output and
    is named as such.  A node-count mismatch is confirmed with a full
    read_sc first (a 9-slot tet10 deck compacts orphan midside nodes).

    In:  sc_path str -- the .sc (dim 3); kept dict (load_sg_input of the
         yaml); yaml_n_model int | None -- the yaml's `n_model:` header
    Out: cause str | None."""
    dim, n_elems, raw = deck_nodes(sc_path)
    yn = np.asarray(kept["nodes"], float)
    n_cells = len(kept["cells"])
    if yn.shape[0] != raw.shape[0]:
        raw = np.asarray(read_sc(sc_path)["nodes"], float)
    if yn.shape != raw.shape or n_cells != n_elems:
        return ("it no longer matches the deck: %d nodes and %d elements in "
                "the yaml, %d and %d in the deck"
                % (yn.shape[0], n_cells, raw.shape[0], n_elems))
    tol = _KEEP_NODE_RTOL * (float(np.abs(raw).max()) or 1.0)
    frames = kept.get("orientation")
    if frames is None and float(np.abs(yn - raw).max()) <= tol:
        if yaml_n_model == 1:
            return ("it is in OpenSG 2.1.1's axes (the deck's y1 on mesh x, "
                    "y2 on mesh y, y3 on mesh z; no orientation block), not "
                    "the 3-D beam SG axes (mesh z = y1, mesh x = y2, mesh "
                    "y = y3)")
        return ("it is an n_model %s yaml in the deck's own axes (y1 on mesh "
                "x; no orientation block), not the 3-D beam SG axes (mesh "
                "z = y1, mesh x = y2, mesh y = y3)" % yaml_n_model)
    want = raw[:, BEAM3D_PERM]
    gap = float(np.abs(yn - want).max())
    if gap > tol:
        return ("its nodes are not the deck's nodes on the 3-D beam SG axes "
                "(mesh x, y, z = y2, y3, y1): largest difference %.6g -- it "
                "no longer matches the deck" % gap)
    if frames is None:
        return ("it has no orientation block (the 3-D beam SG carries one "
                "frame row per element)")
    if len(frames) != n_cells:
        return ("its orientation block has %d rows for %d elements"
                % (len(frames), n_cells))
    return None


_GMSH_1D = {2: 1, 3: 8, 4: 26, 5: 27}
_GMSH_2D = {3: 2, 4: 3, 6: 9, 9: 10}
_GMSH_3D = {4: 4, 8: 5, 10: 11}   # 8: hex8, read_sc keeps its 8 corners
                                  # in the file's order (one face, then the
                                  # opposite face) = the gmsh hex8 order


def write_msh(sc, path):
    """gmsh v2.2 with the material id as both physical/elementary tags
    (what the SG engine reads back as cell_domain_ids).

    In:  sc dict (read_sc); path str -- the .msh to write
    Out: None (writes path)."""
    dim, nodes = sc["dim"], sc["nodes"]
    with open(path, "w") as f:
        f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n%d\n"
                % len(nodes))
        for i, x in enumerate(nodes):
            f.write("%d %.8f %.8f %.8f\n" % (i + 1, x[0], x[1], x[2]))
        f.write("$EndNodes\n$Elements\n%d\n" % len(sc["cells"]))
        tmap = _GMSH_1D if dim == 1 else _GMSH_2D if dim == 2 else _GMSH_3D
        for e, (conn, mid) in enumerate(zip(sc["cells"], sc["mat_id"])):
            et = tmap.get(len(conn))
            if et is None:
                raise ValueError("element %d: %d nodes unsupported for %dD"
                                 % (e + 1, len(conn), dim))
            f.write("%d %d 2 %d %d %s\n"
                    % (e + 1, et, mid, mid,
                       " ".join(str(n + 1) for n in conn)))
        f.write("$EndElements\n")


def default_n_model(dim):
    """The macro model a bare .sc implies: a 3-D SG is a solid, a 1-D/2-D
    SG a plate.

    In:  dim int -- the SG spatial dimension
    Out: int n_model (2 plate | 3 solid)."""
    return 3 if int(dim) == 3 else 2


def bbox_measure(nodes, dim):
    """The node BOUNDING-BOX measure of an SG: the product of the
    coordinate spans over its own `dim` leading columns (a 3-D SG's cell
    volume -- what sg_assembly._solid_omega measures).

    In:  nodes (n, 3) float; dim int SG dimension
    Out: float measure."""
    nd = np.asarray(nodes, float)
    span = nd.max(axis=0) - nd.min(axis=0)
    return float(np.prod(span[:int(dim)]))


def header_omega(sc, n_model):
    """The `omega:` header value for the emitted yaml, or None.

    The .sc trailing normalization is kept ONLY where the solver both
    consumes it and measures the same quantity: n_model 3 on a 3-D SG,
    whose measure is exactly the node bounding-box volume, and only when
    it differs from that volume by more than 1e-6 relative.  See the
    module docstring for why the other cases are dropped.  A 3-D beam
    deck's trailing value is its y1 period, not a volume: convert() takes
    that deck's note from beam3d_omega_note instead of this one.

    In:  sc dict (read_sc); n_model int
    Out: (omega float | None, note str | None) -- note is a one-line
         explanation when a disagreeing trailing value is DROPPED."""
    scale = float(sc.get("scale", 1.0))
    dim = int(sc["dim"])
    meas = bbox_measure(sc["nodes"], dim)
    ok = np.isfinite(scale) and scale > 0.0
    same = abs(scale - meas) <= _OMEGA_RTOL * max(abs(meas), abs(scale))
    if same or not ok:
        return None, None
    if int(n_model) == 3 and dim == 3:
        # a trailing value that matches a REDUCED measure -- the product
        # of a proper subset of the coordinate spans -- is an in-plane
        # normalization (Plate_coarse.sc: 400 = 20x20 of a 20x20x50 SG),
        # not the unit-cell volume; emitting it would rescale C_eff by
        # meas/omega (50x there) through sg_homo, so drop it instead.
        nd = np.asarray(sc["nodes"], float)
        span = nd.max(axis=0) - nd.min(axis=0)
        for sub in ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2)):
            red = float(np.prod(span[list(sub)]))
            if abs(scale - red) <= _OMEGA_RTOL * max(abs(red), abs(scale)):
                return None, (
                    "the .sc trailing value %.6g equals the reduced "
                    "span measure %s = %.6g, not the unit-cell volume "
                    "%.6g -- dropped (an in-plane normalization, not an "
                    "SG measure)" % (scale,
                                     "*".join("span[%d]" % i for i in sub),
                                     red, meas))
        return scale, None
    return None, ("the .sc trailing value %.6g differs from the measured SG "
                  "measure %.6g -- dropped (omega: is read only by the 3-D "
                  "solid model on a 3-D SG)" % (scale, meas))


def beam3d_omega_note(sc):
    """The dropped-trailing-value note of a 3-D beam deck, or None.

    SwiftComp's trailing value of a 3-D beam SG is its period length along
    the beam axis y1 (= mesh z after beam3d_to_contract), not a volume.
    The 3-D beam SG measures that length from the mesh, so the value is
    never written; a note is printed only when it disagrees with the
    mesh's y1 span by more than 1e-6 relative.

    In:  sc dict -- a 3-D beam deck after beam3d_to_contract (mesh z = y1)
    Out: note str | None."""
    scale = float(sc.get("scale", 1.0))
    nd = np.asarray(sc["nodes"], float)
    period = float(nd[:, 2].max() - nd[:, 2].min())
    if (not np.isfinite(scale) or scale <= 0.0
            or abs(scale - period) <= _OMEGA_RTOL * max(abs(period),
                                                         abs(scale))):
        return None
    return ("the .sc trailing value %.6g differs from the beam SG's period "
            "along y1 (the mesh z span) %.6g -- dropped: the 3-D beam SG "
            "takes its period (omega) from the mesh; for a beam deck the "
            "trailing value should be that same period length, so check "
            "the deck" % (scale, period))


def yaml_materials(materials):
    """The `materials:` block in the form build_material_C accepts.

    Per material: `type` (0 isotropic E/nu, 1 the nine `engineering`
    constants, 2 the stored 6x6 `C`), then the optional `angle` (deg,
    when nonzero) and `density` (the .sc aux line's second entry, when
    positive).  The .sc `aux` pair itself is not carried over.

    In:  materials {id: {type, aux, ...}} (read_sc)
    Out: {int id: {ordered plain-python material dict}}."""
    out = {}
    for mid in sorted(materials):
        m = materials[mid]
        mtype = int(m["type"])
        d = {"type": mtype}
        if mtype == 0:
            d["E"] = float(m["E"])
            d["nu"] = float(m["nu"])
        elif mtype == 1:
            d["engineering"] = [float(v) for v in m["engineering"]]
        else:
            d["C"] = [[float(v) for v in row]
                      for row in np.asarray(m["C"], float)]
        angle = float(m.get("angle", 0.0))
        if angle != 0.0:
            d["angle"] = angle
        aux = list(m.get("aux", ()))
        rho = float(m.get("density", aux[1] if len(aux) > 1 else 0.0))
        if rho > 0.0:
            d["density"] = rho
        out[int(mid)] = d
    return out


def _num(v):
    """A yaml scalar for a number: round-tripping repr, ints stay ints."""
    return str(int(v)) if isinstance(v, (int, np.integer)) else repr(float(v))


def dump_materials(f, mats):
    """Write the `materials:` block in the shipped examples' spelling --
    block-style per material, the nine `engineering` constants on one
    flow line, the 6x6 `C` as six flow rows (yaml.dump would collapse a
    scalar-only material to `{type: 0, E: ..., nu: ...}`).

    In:  f open text file; mats {id: material dict} (yaml_materials)
    Out: None (writes to f)."""
    f.write("materials:\n")
    for mid in sorted(mats):
        f.write("  %d:\n" % int(mid))
        for k, v in mats[mid].items():
            if k == "C":
                f.write("    C:\n")
                for row in v:
                    f.write("    - [%s]\n" % ", ".join(_num(x) for x in row))
            elif isinstance(v, (list, tuple)):
                f.write("    %s: [%s]\n" % (k, ", ".join(_num(x) for x in v)))
            else:
                f.write("    %s: %s\n" % (k, _num(v)))


def write_yaml_file(sc, path, n_model=None, refined=0, omega=None,
                    orientation=None):
    """Write the SG yaml: the analysis header, then the mesh blocks.

    In:  sc dict (read_sc); path str -- the .yaml to write;
         n_model 1 beam | 2 plate | 3 solid (None -> default_n_model);
         refined 0 classical | 1 shear-refined;
         omega float SG-measure override or None (see header_omega);
         orientation (E, 9) frame rows written after mat_id, or None
         (no block: the output of every route but the 3-D beam deck)
    Out: None (writes path)."""
    try:                                     # libyaml C dumper: the pure-python
        from yaml import CSafeDumper as _YD  # emitter costs ~4x on a 3-D SG
    except ImportError:
        from yaml import SafeDumper as _YD
    n_model = default_n_model(sc["dim"]) if n_model is None else int(n_model)
    mesh = {"nodes": [[float(v) for v in row] for row in sc["nodes"]],
            "cells": [[int(n) for n in c] for c in sc["cells"]],
            "mat_id": [int(m) for m in sc["mat_id"]]}
    if orientation is not None:
        mesh["orientation"] = [[float(v) for v in row]
                               for row in np.asarray(orientation, float)]
    with open(path, "w") as f:
        f.write(_HDR_N_MODEL % n_model)
        f.write(_HDR_REFINED % int(refined))
        f.write(_HDR_MSG)
        if omega is not None:
            f.write(_HDR_OMEGA % float(omega))
        yaml.dump(mesh, f, Dumper=_YD, sort_keys=False,
                  default_flow_style=None)
        dump_materials(f, yaml_materials(sc["materials"]))


def convert(sc_path, out_base=None, n_model=None, refined=None):
    """Read a .sc, write <base>.yaml + <base>.msh, return the parsed dict.

    n_model 1 on a 3-D deck is the 3-D beam branch (module docstring, THE
    3-D BEAM DECK): the beam header is checked before anything is written,
    the nodes go to the 3-D beam SG axes with the global frame rows, and
    `refined` None takes the deck's submodel line (a stated value wins,
    with a note when it differs from the deck), and the trailing value
    (the y1 period) is dropped, with a note only when it differs from the
    mesh z span.  Every other deck: refined None = 0, the output
    unchanged.

    Up-to-date sidecars short-circuit the conversion: when <base>.yaml and
    <base>.msh are both newer than the .sc, the yaml is loaded back
    instead (through load_sg_input's npz cache, ~0.5 s) -- the .sc
    re-parse plus the yaml/msh rewrite of a 3-D SG costs ~40 s otherwise.
    An existing yaml therefore WINS over `n_model`/`refined`: the file may
    be hand-edited, and this converter never overwrites it.  Delete
    <base>.yaml to re-emit the header from the .sc.  One exception, a
    3-D deck asked as a beam (n_model 1) or whose kept yaml says
    `n_model: 1`: the yaml is kept only when it is the deck's mesh on the
    3-D beam SG axes (beam3d_kept_cause: the node and element counts, the
    permuted nodes to 1e-12 of the largest coordinate, an orientation row
    per element); otherwise -- an OpenSG 2.1.1 yaml in the deck's own
    axes, or one that no longer matches the deck -- a ValueError naming
    the cause and the remedy (delete <base>.yaml and <base>.msh, convert
    again) is raised before anything is written.  n_model 1 asked over
    the plate or solid yaml of a deck that is not a beam deck is refused
    too, leaving that yaml alone (convert without n_model 1 to keep it).

    In:  sc_path str -- the .sc; out_base str basename for the sidecars
         (None -> the .sc stem); n_model 1 beam | 2 plate | 3 solid
         (None -> default_n_model, i.e. the SG dimension's default);
         refined 0 classical | 1 shear-refined | None (the deck's
         submodel for a 3-D beam deck, else 0) -- both go into the
         emitted yaml header
    Out: dict {dim, nodes, cells, mat_id, materials, scale} (+ header,
         orientation for a 3-D beam deck, nodes in the mesh axes)."""
    if out_base is None:
        out_base = os.path.splitext(sc_path)[0]
    yml, msh = out_base + ".yaml", out_base + ".msh"
    if (os.path.exists(yml) and os.path.exists(msh)
            and os.path.getmtime(yml) >= os.path.getmtime(sc_path)
            and os.path.getmtime(msh) >= os.path.getmtime(sc_path)):
        from opensg_solid.sg_mesh import load_sg_input   # call-time: no cycle
        yaml_n_model = yaml_header_int(yml, "n_model")
        if (((n_model is not None and int(n_model) == 1)
                or yaml_n_model == 1) and deck_meta(sc_path)[0] == 3):
            # a 3-D beam deck: keep the yaml only when it IS the deck's
            # mesh on the 3-D beam SG axes (a v2.1.1 yaml in the deck's
            # own axes would run periodic along y3 with exit 0)
            if yaml_n_model is not None and yaml_n_model != 1:
                # n_model 1 asked over this deck's plate or solid yaml: a
                # deck that is not a beam deck cannot become one, so its
                # yaml (hand edits included) is left alone, no delete advice
                try:
                    beam_header(sc_path)
                except ValueError as e:
                    raise ValueError(
                        "%s: n_model 1 asks for a 3-D beam SG, but the deck is "
                        "not a SwiftComp beam deck (%s).  The existing %s "
                        "(n_model %d) is left as it is: convert without "
                        "n_model 1 to keep using it"
                        % (sc_path, e, yml, yaml_n_model))
            kept = load_sg_input(yml)
            cause = beam3d_kept_cause(sc_path, kept, yaml_n_model)
            if cause is not None:
                raise ValueError(
                    "%s: the existing %s is not this deck's 3-D beam SG: "
                    "%s.  It is newer than the deck, so it would be kept "
                    "(hand edits win) and run on the wrong axes or mesh -- "
                    "refused, nothing written.  Delete %s and %s, then "
                    "convert again" % (sc_path, yml, cause, yml, msh))
            return kept
        return load_sg_input(yml)
    sc = read_sc(sc_path)
    n_model = default_n_model(sc["dim"]) if n_model is None else int(n_model)
    orientation, beam_note = None, None
    if n_model == 1 and int(sc["dim"]) == 3:
        hdr = beam_header(sc_path)          # refuses before any write
        if refined is None:
            refined = hdr["submodel"]
        elif int(refined) != hdr["submodel"]:
            beam_note = ("refined %d as stated; the deck's submodel line "
                         "says %d" % (int(refined), hdr["submodel"]))
        sc = beam3d_to_contract(sc)
        sc["header"] = hdr
        orientation = sc["orientation"]
    refined = 0 if refined is None else int(refined)
    omega, note = header_omega(sc, n_model)
    if orientation is not None:
        note = beam3d_omega_note(sc)        # the trailing value = y1 period
    write_yaml_file(sc, yml, n_model=n_model, refined=refined, omega=omega,
                    orientation=orientation)
    write_msh(sc, msh)
    if orientation is not None:
        print("sc_to_yaml: 3-D beam deck: nodes (y1 y2 y3) -> mesh (z x y),"
              " the 3-D beam SG axes (mesh z = beam axis x1); global frame"
              " rows in the beam spelling; refined %d; periodic along y1"
              % refined)
        if beam_note is not None:
            print("sc_to_yaml: %s" % beam_note)
    print("sc_to_yaml: %dD SG, %d nodes, %d cells, %d materials, n_model %d"
          " -> %s.yaml/.msh"
          % (sc["dim"], len(sc["nodes"]), len(sc["cells"]),
             len(sc["materials"]), n_model, out_base))
    if note is not None:
        print("sc_to_yaml: %s" % note)
    return sc


SIGN3 = +1.0   # sign of the theta3 fiber rotation about the ply normal
               # (validated against the mh104 .sg.K off-diagonals)


def _sg_frame(t1, t3):
    """Material frame [e1(fiber), e2, e3(ply normal)] as a 9-list.

    theta1 sets the ply-plane in the x-y cross-section (e3 = normal,
    e2 = tangent, e1 = beam axis Z); theta3 then rotates the fiber about
    the ply normal e3, tilting e1 from Z toward the tangent e2."""
    c1, s1 = np.cos(np.deg2rad(t1)), np.sin(np.deg2rad(t1))
    c3, s3 = np.cos(np.deg2rad(SIGN3 * t3)), np.sin(np.deg2rad(SIGN3 * t3))
    e1 = [s3 * c1, s3 * s1, c3]
    e2 = [c3 * c1, c3 * s1, -s3]
    e3 = [-s1, c1, 0.0]
    return [float(v) for v in e1 + e2 + e3]


def sg_to_yaml(sg_path, out_path=None):
    """PreVABS/VABS `.sg` -> the 2-D solid mesh-dialect OpenSG yaml.

    The port of the VALIDATED OpenSG_io converter
    (scripts/convert_sg_to_yaml.py -- mh104: solid vs VABS to ~1e-5): the
    .sg PreVABS writes (e.g. from the pynumad `--xml` route) becomes the
    nodes/elements/sets/orientation/materials yaml the solid
    engine reads.  Per-element theta1 (contour angle) and per-layup-group
    theta3 (fiber angle) compose into the `orientation` frames --
    theta3 is NOT baked into the materials.  Material names come from the
    `<stem>.sg.mat` sidecar when PreVABS wrote one.

    The emitted yaml is the MESH dialect (node/element rows are
    space-separated strings, `materials` a LIST), so it is read back with
    io.sg_input.read_opensg_yaml -- NOT sg_mesh.load_sg_input, which takes
    the canonical dialect sc_to_yaml.convert writes.

    In:  sg_path str -- the VABS `.sg` (format_flag 1, curve/oblique off,
         orthotropic materials -- exactly what PreVABS 2.x writes);
         out_path str | None -- the yaml (None = `<stem>.yaml` beside it).
    Out: dict {yaml, n_nodes, n_elems, n_layups, n_mats, names}.
    """
    with open(sg_path) as f:
        data = [ln.rstrip("\n") for ln in f if ln.strip()]
    grp = int(data[0].split()[1])
    flags = [int(v) for v in data[2].split()]
    if len(flags) != 4 or flags[0] or flags[1]:
        raise ValueError(
            "%s: expected the PreVABS header (curve_flag oblique_flag "
            "trapeze_flag Vlasov_flag with the first two 0), got %r"
            % (sg_path, data[2]))
    nnode, nelem, nphases = [int(v) for v in data[3].split()]

    points = []                                    # (x2, x3)
    for i in range(nnode):
        d = data[4 + i].split()
        points.append((float(d[1]), float(d[2])))
    cells = []                                     # 0-based, zero-padding dropped
    for i in range(nelem):
        d = data[4 + nnode + i].split()
        cells.append([int(x) - 1 for x in d[1:] if int(x) != 0])
    p = 4 + nnode + 2 * nelem                      # layup group -> (mat, theta3)
    gmat = [int(data[p + i].split()[1]) - 1 for i in range(grp)]
    gth3 = [float(data[p + i].split()[2]) for i in range(grp)]
    p = 4 + nnode + nelem                          # element -> (group, theta1)
    sub, th1, th3 = [], [], []
    for e in range(nelem):
        _eid, g, t1 = data[p + e].split()
        sub.append(gmat[int(g) - 1])
        th1.append(float(t1))
        th3.append(gth3[int(g) - 1])
    p = 4 + nnode + 2 * nelem + grp                # materials: 5 rows/phase
    mat_par, density = [], []
    for m in range(nphases):
        head = data[p + 5 * m].split()
        if int(head[1]) != 1:
            raise ValueError(
                "%s: material %s is orth %s -- this converter handles the "
                "orthotropic (orth 1) blocks PreVABS writes" %
                (sg_path, head[0], head[1]))
        rows = [data[p + 5 * m + k].split() for k in (1, 2, 3)]
        density.append(float(data[p + 5 * m + 4].split()[0]))
        mat_par.append(np.array(rows, float).flatten().tolist())

    names = {}
    side = sg_path + ".mat"
    if os.path.exists(side):
        for ln in open(side):
            t = ln.split()
            if len(t) >= 2 and t[0].isdigit():
                names[int(t[0])] = t[1]
    name_of = lambda i: names.get(i + 1, "Material_%d" % (i + 1))  # noqa: E731

    class _Flow(list):
        pass

    class _D(yaml.SafeDumper):
        pass

    _D.add_representer(_Flow, lambda d, v: d.represent_sequence(
        "tag:yaml.org,2002:seq", v, flow_style=True))

    seg = {"nodes": [_Flow(["%.6f %.6f %.6f" % (x2, x3, 0.0)])
                     for (x2, x3) in points],
           "elements": [_Flow([" ".join(str(n + 1) for n in c)])
                        for c in cells],
           "sets": {"element": [
               {"name": name_of(mi),
                "labels": _Flow([e + 1 for e, s in enumerate(sub)
                                 if s == mi])}
               for mi in sorted(set(sub))]},
           "orientation": [_Flow(_sg_frame(a, b))
                           for a, b in zip(th1, th3)],
           "materials": [{"name": name_of(m),
                          "E": _Flow(mat_par[m][0:3]),
                          "G": _Flow(mat_par[m][3:6]),
                          "nu": _Flow(mat_par[m][6:9]),
                          "rho": float(density[m])}
                         for m in range(nphases)]}
    out_path = out_path or os.path.splitext(sg_path)[0] + ".yaml"
    with open(out_path, "w") as f:
        yaml.dump(seg, f, Dumper=_D, sort_keys=False,
                  default_flow_style=False)
    print("sg_to_yaml: %d nodes, %d elems, %d layup groups, %d materials"
          " -> %s" % (nnode, nelem, grp, nphases, out_path))
    return dict(yaml=out_path, n_nodes=nnode, n_elems=nelem, n_layups=grp,
                n_mats=nphases, names=[name_of(m) for m in range(nphases)])
