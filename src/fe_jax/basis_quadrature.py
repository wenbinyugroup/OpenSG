"""basis_quadrature.py -- element bases and quadrature rules from basix.

fe_type:  element type, family, basis degree, Lagrange variant, quadrature type and degree (FiniteElementType)
xi_qp:    parametric points (Q, P)
"""
import numpy as np

from basix import (
    CellType,
    ElementFamily,
    LagrangeVariant,
    QuadratureType,
    create_element,
    make_quadrature,
)

from dataclasses import dataclass
from typing import Any


@dataclass
class FiniteElementType:
    """Element and quadrature of a finite element formulation.

    Parameters
    ----------
    cell_type : basix.CellType
        Reference element shape.
    family : basix.ElementFamily
        Element family.
    basis_degree : int
        Polynomial degree of the basis.
    lagrange_variant : basix.LagrangeVariant
        Node placement of the Lagrange basis.
    quadrature_type : basix.QuadratureType
        Quadrature rule.
    quadrature_degree : int
        Degree the quadrature integrates exactly.
    """
    cell_type: CellType
    family: ElementFamily
    basis_degree: int
    lagrange_variant: LagrangeVariant
    quadrature_type: QuadratureType
    quadrature_degree: int


def eval_basis_and_derivatives(
    fe_type: FiniteElementType, xi_qp: np.ndarray[Any, np.dtype[np.float64]]
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.float64]]
]:
    """Basis functions and their first parametric derivatives at the given points (basix numbering).

    Parameters
    ----------
    fe_type : FiniteElementType
        Element of the basis.
    xi_qp : ndarray, shape (Q, P)
        Parametric points.

    Returns
    -------
    phi_qn : ndarray, shape (Q, N)
        Basis functions.
    dphi_dxi_qnp : ndarray, shape (Q, N, P)
        First derivatives.
    """
    e = create_element(
        family=fe_type.family,
        celltype=fe_type.cell_type,
        degree=fe_type.basis_degree,
        lagrange_variant=fe_type.lagrange_variant,
    )
    tab_dqnv = np.array(e.tabulate(n=1, x=xi_qp))  # (derivatives, points, basis functions, value dimension)

    return (tab_dqnv[0, :, :, 0], tab_dqnv[1:, :, :, 0].transpose((1, 2, 0)))


def get_quadrature(
    fe_type: FiniteElementType,
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.float64]]
]:
    """Quadrature points and weights of an element type (basix).

    Parameters
    ----------
    fe_type : FiniteElementType
        Element the quadrature is for.

    Returns
    -------
    xi_qp : ndarray, shape (Q, P)
        Parametric points.
    W_q : ndarray, shape (Q,)
        Weights.
    """
    xi_qp, W_q = make_quadrature(
        cell=fe_type.cell_type,
        degree=fe_type.quadrature_degree,
        rule=fe_type.quadrature_type,
    )
    return (np.array(xi_qp), np.array(W_q))
