# Units of the solve and the linear solvers

Notation: $L$ is the largest extent of the SG, $E_s$ the stiffness scale and $n_{\mathrm{model}}$ the macro model
(1 beam, 2 plate, 3 solid).

## Units of the solve

The SG problem is solved in units of the SG size, so that thin plies in SI units lose no digits:

- lengths are divided by $L$,
- moduli are divided by $E_s$, the power of 2 nearest to the largest modulus, so the division is exact in floating
  point,
- the shell wall law is divided by $E_s L^{1 + p_i + p_j}$, with $p = (0, 0, 0, 1, 1, 1)$ for the membrane and
  bending rows, and $G$ by $E_s L$.

After the solve every result returns to the units of the yaml: the law entry $(i, j)$ times
$E_s L^{3 - n_{\mathrm{model}} + p_i + p_j}$ with $p_i = 1$ for a curvature, $V_0$ times $L^{r + p_j}$ and $V_1$ times
$L^{r + 1 + p_j}$, with $r = 1$ for a displacement row and 0 for a rotation row. The Reissner-Mindlin fit
({doc}`plate`) runs in the same scaled units.

Implementation: `sg_constitutive.unit_scale`, `sg_constitutive.scale_back`.

## Solvers

Every solver solves $E X = B$ under the constraint rows of {doc}`constraints` and keeps one factorization or one
preconditioner for every later solve of the run ($V_0$, $V_1$ and the thermal columns).

| `solver:` | method | constraints |
|---|---|---|
| `direct` | PARDISO, symmetric indefinite with scaling and weighted matching, up to 4 steps of iterative refinement, residual check $10^{-8}$ | saddle-point matrix |
| `superlu` | SciPy SuperLU, for a Python without PARDISO | saddle-point matrix |
| `cg_amg` | conjugate gradients with a smoothed-aggregation algebraic multigrid preconditioner, Chebyshev smoothing of degree 3 and the rigid modes as the near-null space | projected |
| `cg_cheb` | conjugate gradients with block Jacobi and a degree-4 Chebyshev preconditioner, matrix-free on the element matrices | projected |
| `iterative` | the same as `cg_amg` | projected |
| `auto` (default) | `direct` below 1,200,000 unknowns and for shell SGs and mixed meshes, `cg_amg` above | |

The projected solvers work on $P E P + (I - P)$ with $P = I - Q Q^T$ and $Q$ an orthonormal basis of the constraint
rows. They stop at a relative residual of $10^{-10}$ per column and return the last iterate at the iteration cap
(500 for `cg_amg`, 10000 for `cg_cheb`). PARDISO needs the scaling and weighted matching above to factor the
saddle-point matrices of the shell SGs.

Implementation: `sg_solvers.make_solver`, `sg_solvers.resolve_auto_solver`, `sg_solvers.direct.make_direct`,
`sg_solvers.cg_amg.make_cg_amg`, `sg_solvers.cg_cheb.make_cg_cheb`.

## References

- Schenk, O., and Gärtner, K. (2004). Solving unsymmetric sparse systems of linear equations with PARDISO. *Future
  Generation Computer Systems*, 20(3), 475–487. <https://doi.org/10.1016/j.future.2003.07.011>
