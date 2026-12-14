"""setup.py -- element-node arrays from a mesh, and the gather and scatter between global and element-node vectors.

vertices:        node coordinates (V, D)
cells:           element connectivity, node numbers (E, N)
periodic_cells:  element connectivity in the periodic (master) node numbers (E, N)
v_g:             global vector, nodes unraveled (V*U,)
v_en:            element-node values (E, N, U)
U:               dofs per node
num_nodes:       number of global (periodic) nodes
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
    """In: vertices (V, D), cells (E, N).  Out: element node coordinates x_end (E, N, D)."""
    j_vertices = jnp.array(vertices)
    j_cells = jnp.array(cells)
    x_end = j_vertices[j_cells]
    return x_end


@partial(jax.jit, static_argnames=["U"])
def transform_global_unraveled_to_element_node(
    periodic_cells: jnp.ndarray, v_g: jnp.ndarray, U: int =3
):
    """In: periodic_cells (E, N), v_g (V*U,), U.  Out: element-node values (E, N, U)."""
    return v_g.reshape(-1, U)[periodic_cells]


@partial(jax.jit, static_argnames=["num_nodes"])
def transform_element_node_to_global_unraveled_sum(
    periodic_cells: jnp.ndarray, v_en: jnp.ndarray, num_nodes:int
):
    """In: periodic_cells (E, N), v_en (E, N, U), num_nodes.  Out: summed global vector (num_nodes*U,)."""
    ndof = v_en.shape[-1]
    v_g_nodes = jnp.zeros((num_nodes, ndof), dtype=v_en.dtype)
    v_g_nodes = v_g_nodes.at[periodic_cells].add(v_en)
    return v_g_nodes.ravel()
