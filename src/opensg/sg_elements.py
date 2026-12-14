"""sg_elements.py -- the one table of OpenSG element types, keyed (element dimension, nodes).

dim:     element dimension 1 | 2 | 3 (int)
nn:      nodes per element (int)
use:     field of the table entry the caller needs, None for any entry (str)
xi:      parametric points of a surface element (P, 2)
"""
import numpy as np

from fe_jax.basis_quadrature import CellType
from opensg.sg_errors import MeshError

GAUSS_2 = 1.0 / np.sqrt(3.0)                                # 2-point Gauss-Legendre abscissa
_G3 = np.sqrt(0.6)
_TA, _TB = 0.445948490915965, 0.091576213509771            # 6-point triangle rule, degree 4 (Dunavant 1985)
_TWA, _TWB = 0.5 * 0.223381589678011, 0.5 * 0.109951743655322
_T7A, _T7B = (6.0 - np.sqrt(15.0)) / 21.0, (6.0 + np.sqrt(15.0)) / 21.0   # 7-point triangle rule, degree 5
_T7WA, _T7WB = (155.0 - np.sqrt(15.0)) / 2400.0, (155.0 + np.sqrt(15.0)) / 2400.0
_RULE_Q4 = (((-GAUSS_2, -GAUSS_2), (GAUSS_2, -GAUSS_2), (GAUSS_2, GAUSS_2), (-GAUSS_2, GAUSS_2)),
            (1.0, 1.0, 1.0, 1.0))
_RULE_Q9 = (tuple((a, b) for b in (-_G3, 0.0, _G3) for a in (-_G3, 0.0, _G3)),
            tuple(wa * wb for wb in (5 / 9, 8 / 9, 5 / 9) for wa in (5 / 9, 8 / 9, 5 / 9)))
# 3-node triangle: 7 points, the rule of the MITC3+ bubble (Lee, Lee and Bathe 2014, sec. 4)
_RULE_T3 = (((1 / 3, 1 / 3), (_T7A, _T7A), (1 - 2 * _T7A, _T7A), (_T7A, 1 - 2 * _T7A), (_T7B, _T7B),
             (1 - 2 * _T7B, _T7B), (_T7B, 1 - 2 * _T7B)), (9 / 80, _T7WA, _T7WA, _T7WA, _T7WB, _T7WB, _T7WB))
_RULE_T6 = (((_TA, _TA), (1 - 2 * _TA, _TA), (_TA, 1 - 2 * _TA), (_TB, _TB), (1 - 2 * _TB, _TB),
             (_TB, 1 - 2 * _TB)), (_TWA,) * 3 + (_TWB,) * 3)

# parametric corner and mid-edge nodes of the quads, gmsh order: corners counterclockwise, then the mid-edge nodes
_Q8_NODES = ((-1, -1), (1, -1), (1, 1), (-1, 1), (0, -1), (1, 0), (0, 1), (-1, 0))
_Q8_REF = tuple((float(a), float(b)) for a, b in _Q8_NODES)
# 6-node triangle, gmsh order: corners counterclockwise, then the midpoints of edges 01, 12, 20
_MID_EDGES_T6 = ((0, 1), (1, 2), (2, 0))
_T6_REF = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5))


def _basis_q9(r_p1, s_p1):
    """Basis of the 9-node Lagrange quad, gmsh order, centre node last.

    Parameters
    ----------
    r_p1, s_p1 : numpy.ndarray, shape (P, 1)
        Parametric coordinates.

    Returns
    -------
    phi_pn : numpy.ndarray, shape (P, 9)
        Basis values.
    dphi_dxi_pnp : numpy.ndarray, shape (P, 9, 2)
        Parametric basis gradients.
    """
    l1 = [(0.5 * t * (t - 1), t - 0.5) for t in (r_p1, s_p1)]
    l0 = [(1.0 - t * t, -2.0 * t) for t in (r_p1, s_p1)]
    l2 = [(0.5 * t * (t + 1), t + 0.5) for t in (r_p1, s_p1)]
    pick = {-1: l1, 0: l0, 1: l2}
    ph = [pick[a][0][0] * pick[b][1][0] for a, b in _Q8_NODES + ((0, 0),)]
    dr = [pick[a][0][1] * pick[b][1][0] for a, b in _Q8_NODES + ((0, 0),)]
    ds = [pick[a][0][0] * pick[b][1][1] for a, b in _Q8_NODES + ((0, 0),)]
    return np.concatenate(ph, 1), np.stack([np.concatenate(dr, 1), np.concatenate(ds, 1)], axis=-1)


def _basis_q8(r_p1, s_p1):
    """Basis of the 8-node serendipity quad, gmsh order.

    Parameters
    ----------
    r_p1, s_p1 : numpy.ndarray, shape (P, 1)
        Parametric coordinates.

    Returns
    -------
    phi_pn : numpy.ndarray, shape (P, 8)
        Basis values.
    dphi_dxi_pnp : numpy.ndarray, shape (P, 8, 2)
        Parametric basis gradients.
    """
    ph, dr, ds = [], [], []
    for c_r, c_s in _Q8_NODES:
        if c_r and c_s:
            ph.append(0.25 * (1 + c_r * r_p1) * (1 + c_s * s_p1) * (c_r * r_p1 + c_s * s_p1 - 1))
            dr.append(0.25 * c_r * (1 + c_s * s_p1) * (2 * c_r * r_p1 + c_s * s_p1))
            ds.append(0.25 * c_s * (1 + c_r * r_p1) * (c_r * r_p1 + 2 * c_s * s_p1))
        elif c_r == 0:
            ph.append(0.5 * (1 - r_p1 * r_p1) * (1 + c_s * s_p1))
            dr.append(-r_p1 * (1 + c_s * s_p1))
            ds.append(0.5 * c_s * (1 - r_p1 * r_p1))
        else:
            ph.append(0.5 * (1 + c_r * r_p1) * (1 - s_p1 * s_p1))
            dr.append(0.5 * c_r * (1 - s_p1 * s_p1))
            ds.append(-s_p1 * (1 + c_r * r_p1))
    return np.concatenate(ph, 1), np.stack([np.concatenate(dr, 1), np.concatenate(ds, 1)], axis=-1)


def _basis_t6(r_p1, s_p1):
    """Basis of the 6-node triangle, L1 = 1 - r - s, L2 = r, L3 = s, gmsh order.

    Parameters
    ----------
    r_p1, s_p1 : numpy.ndarray, shape (P, 1)
        Parametric coordinates.

    Returns
    -------
    phi_pn : numpy.ndarray, shape (P, 6)
        Basis values.
    dphi_dxi_pnp : numpy.ndarray, shape (P, 6, 2)
        Parametric basis gradients.
    """
    L = (1.0 - r_p1 - s_p1, r_p1, s_p1)
    dL = ((-1.0, -1.0), (1.0, 0.0), (0.0, 1.0))
    ph = [L[i] * (2 * L[i] - 1) for i in range(3)] + [4 * L[i] * L[j] for i, j in _MID_EDGES_T6]
    d = [[(4 * L[i] - 1) * dL[i][k] for i in range(3)] +
         [4 * (L[i] * dL[j][k] + L[j] * dL[i][k]) for i, j in _MID_EDGES_T6] for k in range(2)]
    return np.concatenate(ph, 1), np.stack([np.concatenate(d[0], 1), np.concatenate(d[1], 1)], axis=-1)


def _basis_q4(r_p1, s_p1):
    """Basis of the 4-node bilinear quad, gmsh order.

    Parameters
    ----------
    r_p1, s_p1 : numpy.ndarray, shape (P, 1)
        Parametric coordinates.

    Returns
    -------
    phi_pn : numpy.ndarray, shape (P, 4)
        Basis values.
    dphi_dxi_pnp : numpy.ndarray, shape (P, 4, 2)
        Parametric basis gradients.
    """
    xc_n, ec_n = np.array([-1., 1., 1., -1.]), np.array([-1., -1., 1., 1.])
    phi_pn = 0.25 * (1 + xc_n * r_p1) * (1 + ec_n * s_p1)
    return phi_pn, np.stack([0.25 * xc_n * (1 + ec_n * s_p1), 0.25 * ec_n * (1 + xc_n * r_p1)], axis=-1)


def _basis_t3(r_p1, s_p1):
    """Basis of the 3-node linear triangle.

    Parameters
    ----------
    r_p1, s_p1 : numpy.ndarray, shape (P, 1)
        Parametric coordinates.

    Returns
    -------
    phi_pn : numpy.ndarray, shape (P, 3)
        Basis values.
    dphi_dxi_pnp : numpy.ndarray, shape (P, 3, 2)
        Parametric basis gradients.
    """
    one_p1 = np.ones_like(r_p1)
    return (np.concatenate([1.0 - r_p1 - s_p1, r_p1, s_p1], axis=1),
            np.stack([one_p1 * [-1.0, 1.0, 0.0], one_p1 * [-1.0, 0.0, 1.0]], axis=-1))


_NBR_LINE = [[1], [0]]
_NBR_TRI = [[1, 2], [2, 0], [0, 1]]
_NBR_QUAD = [[1, 3], [2, 0], [3, 1], [0, 2]]
_NBR_TET = [[1, 2, 3], [2, 0, 3], [0, 1, 3], [1, 0, 2]]
_NBR_HEX = [[1, 3, 4], [2, 0, 5], [3, 1, 6], [0, 2, 7], [7, 5, 0], [4, 6, 1], [5, 7, 2], [6, 4, 3]]
_EDGES_TRI = ((0, 1, None), (1, 2, None), (2, 0, None))
_EDGES_QUAD = ((0, 1, None), (1, 2, None), (2, 3, None), (3, 0, None))
_EDGES_QUAD2 = ((0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7))
_FIELDS = ("name", "corners", "corner_nbr", "basix", "q_deg", "basix_order", "span", "flip", "faces",
           "xi_ref", "basis", "shell_rule", "edges", "tying", "vtk")


def _entry(**given):
    """One table entry, the fields not given set to None.

    Parameters
    ----------
    **given
        Fields of the entry, names from _FIELDS.

    Returns
    -------
    dict
        Every key of _FIELDS.
    """
    return {k: given.get(k) for k in _FIELDS}


# fields: name, corners (corner nodes, gmsh order first), corner_nbr (neighbours of each corner),
# basix (basix shape, degree of the solid basis), q_deg (quadrature degree of the solid kernel),
# basix_order (gmsh -> basix node order, None = same), span (corner edges from node 0 that span the element),
# flip (node order of the mirrored element), faces (local faces of a 3-D element, gmsh order),
# xi_ref (shell surface parametric nodes), basis (shell surface basis), shell_rule (Gauss points and weights),
# edges (shell surface edges: end, end, mid node), tying (shell strain tying scheme), vtk (VTK type, node order)
ELEMENTS = {
    (1, 2): _entry(name="line2", corners=2, corner_nbr=_NBR_LINE, basix=(CellType.interval, 1), q_deg=2,
                   span=[1], flip=[1, 0], vtk=(3, None)),
    (1, 3): _entry(name="line3", corners=2, corner_nbr=_NBR_LINE, basix=(CellType.interval, 2), q_deg=6,
                   span=[1], flip=[1, 0, 2], tying="mitc_line", vtk=(21, None)),
    (1, 4): _entry(name="line4", corners=2, corner_nbr=_NBR_LINE, basix=(CellType.interval, 3), q_deg=6,
                   span=[1], flip=[1, 0, 3, 2], tying="mitc_line", vtk=(35, None)),
    (1, 5): _entry(name="line5", corners=2, corner_nbr=_NBR_LINE, basix=(CellType.interval, 4), q_deg=6,
                   span=[1], flip=[1, 0, 4, 3, 2], tying="mitc_line", vtk=(68, None)),
    (2, 3): _entry(name="tri3", corners=3, corner_nbr=_NBR_TRI, basix=(CellType.triangle, 1), q_deg=2,
                   span=[1, 2], flip=[0, 2, 1], xi_ref=((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), basis=_basis_t3,
                   shell_rule=_RULE_T3, edges=_EDGES_TRI, tying="mitc3p", vtk=(5, None)),
    (2, 4): _entry(name="quad4", corners=4, corner_nbr=_NBR_QUAD, basix=(CellType.quadrilateral, 1), q_deg=2,
                   basix_order=[0, 1, 3, 2], span=[1, 3], flip=[0, 3, 2, 1], xi_ref=_Q8_REF[:4], basis=_basis_q4,
                   shell_rule=_RULE_Q4, edges=_EDGES_QUAD, tying="mitc4p", vtk=(9, None)),
    (2, 6): _entry(name="tri6", corners=3, corner_nbr=_NBR_TRI, basix=(CellType.triangle, 2), q_deg=6,
                   basix_order=[0, 1, 2, 4, 5, 3], span=[1, 2], flip=[0, 2, 1, 5, 4, 3], xi_ref=_T6_REF,
                   basis=_basis_t6, shell_rule=_RULE_T6, edges=((0, 1, 3), (1, 2, 4), (2, 0, 5)), tying="none",
                   vtk=(22, None)),
    (2, 8): _entry(name="quad8", corners=4, corner_nbr=_NBR_QUAD, xi_ref=_Q8_REF, basis=_basis_q8,
                   shell_rule=_RULE_Q9, edges=_EDGES_QUAD2, tying="mitc9", vtk=(23, None)),
    (2, 9): _entry(name="quad9", corners=4, corner_nbr=_NBR_QUAD, basix=(CellType.quadrilateral, 2), q_deg=6,
                   basix_order=[0, 1, 3, 2, 4, 7, 5, 6, 8], span=[1, 3], flip=[0, 3, 2, 1, 7, 6, 5, 4, 8],
                   xi_ref=_Q8_REF + ((0.0, 0.0),), basis=_basis_q9, shell_rule=_RULE_Q9, edges=_EDGES_QUAD2,
                   tying="mitc9", vtk=(28, None)),
    (3, 4): _entry(name="tet4", corners=4, corner_nbr=_NBR_TET, basix=(CellType.tetrahedron, 1), q_deg=2,
                   span=[1, 2, 3], flip=[0, 2, 1, 3], faces=[(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)],
                   vtk=(10, None)),
    (3, 8): _entry(name="hex8", corners=8, corner_nbr=_NBR_HEX, basix=(CellType.hexahedron, 1), q_deg=2,
                   basix_order=[0, 1, 3, 2, 4, 5, 7, 6], span=[1, 3, 4], flip=[0, 3, 2, 1, 4, 7, 6, 5],
                   faces=[(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
                   vtk=(12, None)),
    # a tet10 face lists its corners then the midsides of its edges 01, 12, 20
    (3, 10): _entry(name="tet10", corners=4, corner_nbr=_NBR_TET, basix=(CellType.tetrahedron, 2), q_deg=6,
                    basix_order=[0, 1, 2, 3, 8, 9, 5, 7, 6, 4], span=[1, 2, 3],
                    flip=[0, 2, 1, 3, 6, 5, 4, 7, 9, 8],
                    faces=[(0, 1, 2, 4, 5, 6), (0, 1, 3, 4, 9, 7), (0, 2, 3, 6, 8, 7), (1, 2, 3, 5, 8, 9)],
                    vtk=(24, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8])),
}
_USE_WORDS = {None: "OpenSG", "basix": "a solid SG", "span": "a solid SG", "faces": "the end faces of a solid SG",
              "shell_rule": "a shell surface SG", "basis": "a shell surface SG", "xi_ref": "a shell surface SG",
              "tying": "a shell SG", "vtk": "VTU output"}
LINE_NODES = tuple(nn for (dim, nn), e in ELEMENTS.items() if dim == 1 and e["tying"])    # shell line elements
SURFACE_ORDER = tuple(sorted((nn for (dim, nn), e in ELEMENTS.items() if dim == 2 and e["shell_rule"]),
                             key=lambda nn: (-ELEMENTS[(2, nn)]["corners"], -nn)))         # quads first


def element(dim, nn, use=None):
    """Table entry of one element type, the one place an unsupported element is refused.

    Parameters
    ----------
    dim : int
        Element dimension 1 | 2 | 3.
    nn : int
        Nodes per element.
    use : str or None
        Field the caller needs (a key of the entry), None for any entry.

    Returns
    -------
    dict
        Keys ``name`` (str), ``corners`` (int), ``corner_nbr`` (corners, k) list, ``basix`` (CellType, degree),
        ``q_deg`` (int), ``basix_order`` (nn,), ``span`` (dim,), ``flip`` (nn,), ``faces`` list of tuple,
        ``xi_ref`` (nn, 2), ``basis`` callable, ``shell_rule`` ((Q, 2), (Q,)), ``edges`` tuple of (end, end, mid),
        ``tying`` str, ``vtk`` (int, list or None). A field the element does not have is None.

    Raises
    ------
    MeshError
        No entry for (dim, nn), or the entry lacks the field use. Names the element and the supported ones.
    """
    entry = ELEMENTS.get((int(dim), int(nn)))
    if entry is None or (use is not None and entry[use] is None):
        name = entry["name"] if entry else "%d-D %d-node" % (dim, nn)
        ok = [e["name"] for e in ELEMENTS.values() if use is None or e[use] is not None]
        raise MeshError("msg: %s elements are not supported for %s, supported: %s"
                        % (name, _USE_WORDS[use], ", ".join(ok)))
    return entry


def shell_basis(nn, xi):
    """Basis values and parametric gradients of a surface element at given points.

    Parameters
    ----------
    nn : int
        Nodes of the element, 3 | 4 | 6 | 8 | 9.
    xi : numpy.ndarray, shape (P, 2)
        Parametric points.

    Returns
    -------
    phi_pn : numpy.ndarray, shape (P, N)
        Basis values.
    dphi_dxi_pnp : numpy.ndarray, shape (P, N, 2)
        Parametric basis gradients.

    Raises
    ------
    MeshError
        nn is not a surface element of the table.
    """
    return element(2, nn, "basis")["basis"](xi[:, 0:1], xi[:, 1:2])
