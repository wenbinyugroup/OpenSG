"""test_elements.py -- the element table of sg_elements gives the values each file kept in its own list before.

OLD_*:  the per-file element lists as they stood before the table (sg_mesh, sg_assembly, sg_constraints, sg_write,
        sg_homo), copied by value
"""
import struct

import numpy as np
import pytest
import jax

assert struct.calcsize("P") == 8
jax.config.update("jax_enable_x64", True)

from fe_jax.basis_quadrature import CellType  # noqa: E402
from opensg import sg_mesh as M  # noqa: E402
from opensg.sg_elements import ELEMENTS, LINE_NODES, SURFACE_ORDER, element, shell_basis  # noqa: E402
from opensg.sg_errors import MeshError  # noqa: E402

OLD_CELL_BASIS = {(1, 2): (CellType.interval, 1), (1, 3): (CellType.interval, 2), (1, 4): (CellType.interval, 3),
                  (1, 5): (CellType.interval, 4), (2, 3): (CellType.triangle, 1), (2, 4): (CellType.quadrilateral, 1),
                  (2, 6): (CellType.triangle, 2), (2, 9): (CellType.quadrilateral, 2),
                  (3, 4): (CellType.tetrahedron, 1), (3, 8): (CellType.hexahedron, 1),
                  (3, 10): (CellType.tetrahedron, 2)}
OLD_BASIX_ORDER = {(2, 4): [0, 1, 3, 2], (2, 6): [0, 1, 2, 4, 5, 3], (2, 9): [0, 1, 3, 2, 4, 7, 5, 6, 8],
                   (3, 8): [0, 1, 3, 2, 4, 5, 7, 6], (3, 10): [0, 1, 2, 3, 8, 9, 5, 7, 6, 4]}
OLD_SPAN = {(1, 2): [1], (1, 3): [1], (1, 4): [1], (1, 5): [1], (2, 3): [1, 2], (2, 4): [1, 3], (2, 6): [1, 2],
            (2, 9): [1, 3], (3, 4): [1, 2, 3], (3, 8): [1, 3, 4], (3, 10): [1, 2, 3]}
OLD_FLIP = {(1, 2): [1, 0], (1, 3): [1, 0, 2], (1, 4): [1, 0, 3, 2], (1, 5): [1, 0, 4, 3, 2],
            (2, 3): [0, 2, 1], (2, 4): [0, 3, 2, 1], (2, 6): [0, 2, 1, 5, 4, 3], (2, 9): [0, 3, 2, 1, 7, 6, 5, 4, 8],
            (3, 4): [0, 2, 1, 3], (3, 8): [0, 3, 2, 1, 4, 7, 6, 5], (3, 10): [0, 2, 1, 3, 6, 5, 4, 7, 9, 8]}
OLD_FACES = {(3, 8): [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
             (3, 4): [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)],
             (3, 10): [(0, 1, 2, 4, 5, 6), (0, 1, 3, 4, 9, 7), (0, 2, 3, 6, 8, 7), (1, 2, 3, 5, 8, 9)]}
OLD_KIND = {(3, 4): "tet4", (3, 8): "hex8", (3, 10): "tet10", (2, 3): "tri3", (2, 4): "quad4", (2, 6): "tri6"}
OLD_EDGES = {3: ((0, 1, None), (1, 2, None), (2, 0, None)),
             4: ((0, 1, None), (1, 2, None), (2, 3, None), (3, 0, None)),
             6: ((0, 1, 3), (1, 2, 4), (2, 0, 5)), 8: ((0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7)),
             9: ((0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7))}
_Q8 = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0))
OLD_REF = {4: _Q8[:4], 8: _Q8, 9: _Q8 + ((0.0, 0.0),), 3: ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
           6: ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5))}
_NBR = {(1, 2): [[1], [0]], (2, 3): [[1, 2], [2, 0], [0, 1]], (2, 4): [[1, 3], [2, 0], [3, 1], [0, 2]],
        (3, 4): [[1, 2, 3], [2, 0, 3], [0, 1, 3], [1, 0, 2]],
        (3, 8): [[1, 3, 4], [2, 0, 5], [3, 1, 6], [0, 2, 7], [7, 5, 0], [4, 6, 1], [5, 7, 2], [6, 4, 3]]}
OLD_N_CORNERS = {(1, 2): 2, (2, 3): 3, (2, 6): 3, (2, 4): 4, (2, 8): 4, (2, 9): 4, (3, 4): 4, (3, 10): 4, (3, 8): 8}
OLD_VTK = {(1, 2): (3, None), (1, 3): (21, None), (1, 4): (35, None), (1, 5): (68, None), (2, 3): (5, None),
           (2, 4): (9, None), (2, 6): (22, None), (2, 8): (23, None), (2, 9): (28, None), (3, 4): (10, None),
           (3, 8): (12, None), (3, 10): (24, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8])}
OLD_SHEAR = {9: "mitc9", 8: "mitc9", 6: "none", 4: "mitc4p", 3: "mitc3p"}


def _old_shell_rules():
    """Shell Gauss rules as sg_mesh built them, nodes counterclockwise."""
    gp, g3 = 1.0 / np.sqrt(3.0), np.sqrt(0.6)
    ta, tb = 0.445948490915965, 0.091576213509771
    twa, twb = 0.5 * 0.223381589678011, 0.5 * 0.109951743655322
    t7a, t7b = (6.0 - np.sqrt(15.0)) / 21.0, (6.0 + np.sqrt(15.0)) / 21.0
    t7wa, t7wb = (155.0 - np.sqrt(15.0)) / 2400.0, (155.0 + np.sqrt(15.0)) / 2400.0
    q3 = (tuple((a, b) for b in (-g3, 0.0, g3) for a in (-g3, 0.0, g3)),
          tuple(wa * wb for wb in (5 / 9, 8 / 9, 5 / 9) for wa in (5 / 9, 8 / 9, 5 / 9)))
    return {4: (((-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)), (1.0, 1.0, 1.0, 1.0)),
            3: (((1 / 3, 1 / 3), (t7a, t7a), (1 - 2 * t7a, t7a), (t7a, 1 - 2 * t7a), (t7b, t7b),
                 (1 - 2 * t7b, t7b), (t7b, 1 - 2 * t7b)), (9 / 80, t7wa, t7wa, t7wa, t7wb, t7wb, t7wb)),
            8: q3, 9: q3,
            6: (((ta, ta), (1 - 2 * ta, ta), (ta, 1 - 2 * ta), (tb, tb), (1 - 2 * tb, tb), (tb, 1 - 2 * tb)),
                (twa,) * 3 + (twb,) * 3)}


def _same(a, b):
    """Bit-for-bit equality of two nested float tuples."""
    return np.array(a, float).tobytes() == np.array(b, float).tobytes()


def test_solid_fields_equal_old_lists():
    """basix shape and degree, quadrature degree, basix order, span and flip as sg_mesh kept them."""
    for key, e in ELEMENTS.items():
        assert e["basix"] == OLD_CELL_BASIS.get(key)
        if e["basix"] is not None:
            assert e["q_deg"] == (6 if e["basix"][1] > 1 else 2)
        assert e["basix_order"] == OLD_BASIX_ORDER.get(key)
        assert e["span"] == OLD_SPAN.get(key)
        assert e["flip"] == OLD_FLIP.get(key)
        assert e["faces"] == OLD_FACES.get(key)
        if key in OLD_KIND:
            assert e["name"] == OLD_KIND[key]


def test_shell_fields_equal_old_lists():
    """Gauss rules, edges, reference nodes, tying names, line nodes and batch order of the shell files."""
    rules = _old_shell_rules()
    surface = sorted(nn for (dim, nn), e in ELEMENTS.items() if dim == 2 and e["shell_rule"])
    assert surface == sorted(rules)
    for nn in surface:
        e = ELEMENTS[(2, nn)]
        assert _same(e["shell_rule"][0], rules[nn][0]) and _same(e["shell_rule"][1], rules[nn][1])
        assert e["edges"] == OLD_EDGES[nn]
        assert _same(e["xi_ref"], OLD_REF[nn])
        assert e["tying"] == OLD_SHEAR[nn]
        assert e["corners"] == (4 if nn in (4, 8, 9) else 3)
    assert LINE_NODES == (3, 4, 5)
    assert SURFACE_ORDER == (9, 8, 4, 6, 3)


def test_corners_and_vtk_equal_old_lists():
    """Corner neighbours of sg_constraints and VTK cells of sg_write."""
    for key, n_c in OLD_N_CORNERS.items():
        assert ELEMENTS[key]["corners"] == n_c
        assert ELEMENTS[key]["corner_nbr"] == _NBR[(key[0], n_c)]
    for key, e in ELEMENTS.items():
        assert e["vtk"] == OLD_VTK[key]


@pytest.mark.parametrize("nn", [3, 4, 6, 8, 9])
def test_surface_basis(nn):
    """Each basis is one at its own node, sums to one, and its gradients match central differences."""
    ref = np.array(ELEMENTS[(2, nn)]["xi_ref"])
    assert np.allclose(shell_basis(nn, ref)[0], np.eye(nn), atol=1e-15)
    xi = np.random.default_rng(0).uniform(0.05, 0.4, (7, 2))
    phi, dphi = shell_basis(nn, xi)
    assert np.allclose(phi.sum(1), 1.0, atol=1e-14) and np.allclose(dphi.sum(1), 0.0, atol=1e-14)
    h = 1e-6
    for k in range(2):
        d = np.zeros(2)
        d[k] = h
        fd = (shell_basis(nn, xi + d)[0] - shell_basis(nn, xi - d)[0]) / (2 * h)
        assert np.allclose(fd, dphi[:, :, k], atol=1e-8)


def test_mesh_tables_use_the_table():
    """sg_mesh.shell_tables takes its weights from the entry."""
    for nn in (3, 4, 6, 8, 9):
        assert _same(M.shell_tables(nn)["W_q"], ELEMENTS[(2, nn)]["shell_rule"][1])


@pytest.mark.parametrize("dim, nn, use, name", [(2, 7, None, "2-D 7-node"), (2, 8, "basix", "quad8"),
                                                (1, 2, "tying", "line2"), (3, 20, "vtk", "3-D 20-node"),
                                                (2, 9, "faces", "quad9")])
def test_unsupported_element(dim, nn, use, name):
    """One MeshError that names the element and the supported ones."""
    with pytest.raises(MeshError, match="msg: %s elements are not supported for .*, supported: " % name):
        element(dim, nn, use)


def test_unsupported_element_in_callers():
    """fe_tables, shell_batches and line_order refuse through the table."""
    with pytest.raises(MeshError, match="quad8 elements are not supported for a solid SG"):
        M.fe_tables(2, 8)
    with pytest.raises(MeshError, match="2-D 5-node elements are not supported"):
        M.shell_batches([[0, 1, 2, 3, 4]], np.eye(5, 3))
    with pytest.raises(MeshError, match="line2 elements are not supported for a shell SG, supported: line3"):
        M.line_order([[0, 1]])
