"""setup.py -- element-node arrays from a mesh, and the gather and scatter between global and element-node vectors.

vertices:        node coordinates (V, D)
cells:           element connectivity, node numbers (E, N)
periodic_cells:  element connectivity in the periodic (master) node numbers (E, N)
v_g:             global vector, nodes unraveled (V*U,)
v_en:            element-node values (E, N, U)
U:               dofs per node (int)
num_nodes:       number of global (periodic) nodes (int)
"""
from functools import partial
from typing import Any

import numpy as np

import jax
import jax.numpy as jnp


def mesh_to_jax(
    vertices: np.ndarray[Any, np.dtype[np.float32|np.float64]],
    cells: np.ndarray[Any, np.dtype[np.uint64]],
) -> jnp.ndarray:
    """Element node coordinates of a mesh as a jax array.

    Parameters
    ----------
    vertices : ndarray, shape (V, D)
        Node coordinates.
    cells : ndarray of int, shape (E, N)
        Element connectivity.

    Returns
    -------
    x_end : jax.Array, shape (E, N, D)
    """
    x_vd = jnp.array(vertices)
    cells_en = jnp.array(cells)
    x_end = x_vd[cells_en]
    return x_end


@partial(jax.jit, static_argnames=["U"])
def transform_global_unraveled_to_element_node(
    periodic_cells: jnp.ndarray, v_g: jnp.ndarray, U: int =3
):
    """Gather a global vector to element-node values.

    Parameters
    ----------
    periodic_cells : jax.Array of int, shape (E, N)
    v_g : jax.Array, shape (V*U,)
    U : int
        Dofs per node.

    Returns
    -------
    jax.Array, shape (E, N, U)
    """
    return v_g.reshape(-1, U)[periodic_cells]


@partial(jax.jit, static_argnames=["num_nodes"])
def transform_element_node_to_global_unraveled_sum(
    periodic_cells: jnp.ndarray, v_en: jnp.ndarray, num_nodes:int
):
    """Scatter-add element-node values to a global vector.

    Parameters
    ----------
    periodic_cells : jax.Array of int, shape (E, N)
    v_en : jax.Array, shape (E, N, U)
    num_nodes : int
        Number of global nodes V.

    Returns
    -------
    jax.Array, shape (V*U,)
    """
    ndof = v_en.shape[-1]
    v_vu = jnp.zeros((num_nodes, ndof), dtype=v_en.dtype)
    v_vu = v_vu.at[periodic_cells].add(v_en)
    return v_vu.ravel()
