"""test_errors.py -- the OpenSG error types are caught by except OpenSGError and by the built-in type they replace.

pts:  five points with a repeated point, for the degenerate element checks of sg_mesh
"""
import struct

import numpy as np
import pytest
import jax

assert struct.calcsize("P") == 8
jax.config.update("jax_enable_x64", True)

from opensg.sg_errors import InputError, MeshError, OpenSGError, SolverError  # noqa: E402
from opensg.sg_failure import failure_index  # noqa: E402
from opensg import sg_mesh as M  # noqa: E402

pts = np.array([[0., 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0]])


@pytest.mark.parametrize("err, builtin", [(InputError, ValueError), (MeshError, ValueError),
                                          (SolverError, RuntimeError)])
def test_type_caught_by_base_and_builtin(err, builtin):
    """Each type is an OpenSGError and keeps the built-in type the generic raise had."""
    for catch in (OpenSGError, builtin):
        try:
            raise err("message")
        except catch as e:
            assert str(e) == "message"


def test_input_error_from_failure_index():
    """An unknown failure criterion raises InputError, caught by both bases."""
    with pytest.raises(InputError, match="unknown failure criterion"):
        failure_index(np.zeros(6), {"Xt": 1.0, "Xc": 1.0, "S": 1.0}, "puck")
    for catch in (OpenSGError, ValueError):
        with pytest.raises(catch):
            failure_index(np.zeros(6), {"Xt": 1.0, "Xc": 1.0, "S": 1.0}, "puck")


def test_mesh_error_from_degenerate_element():
    """A degenerate element raises MeshError, caught by both bases."""
    for catch in (MeshError, OpenSGError, ValueError):
        with pytest.raises(catch, match="degenerate 4-node element 7 of the input"):
            M.check_element_edges(pts, [[0, 1, 2, 3]], [7])
