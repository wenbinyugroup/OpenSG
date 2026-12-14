# Units of the solve and the linear solvers

## Units of the solve

The fluctuation system is solved in the units of the SG, so that thin plies in SI units lose no digits
(SPEC UPDATE 35 and 41). In `sg_homo:homo_solid` and `sg_homo:homo_shell`:

- lengths are divided by $L$, the largest extent of the SG,
- moduli are divided by $E_s$, the power of 2 nearest to the largest modulus (`sg_constitutive:unit_scale`, a power
  of 2 so the division is exact in floating point),
- the shell wall law is divided by $E_s L^{1 + p_i + p_j}$, $p = (0, 0, 0, 1, 1, 1)$ for the membrane and bending
  rows, and $G$ by $E_s L$.

After the solve `sg_constitutive:scale_back` returns every result in the units of the yaml: the law entry $(i, j)$
times $E_s L^{3 - n_{\mathrm{model}} + p_i + p_j}$ with $p_i = 1$ for a curvature, $V_0$ times $L^{r + p_j}$, $V_1$
times $L^{r + 1 + p_j}$ ($r = 1$ for a displacement row, 0 for a rotation row). The refined plate fit
(`rm_reduction`) also runs in these units (SPEC UPDATE 41).

## Solvers

All solvers live in `src/opensg/sg_solvers` behind one interface: `make_solver(name, J_euu=..., n_unique=...,
C=..., g=..., pin_dofs=..., modes=...)` returns `solve(B)`, with $K X = B$ and $C^T X = g$ (or $X = 0$ on the pinned
dofs), and keeps one factorization or one AMG hierarchy for every later solve of the run ($V_0$, $V_1$, thermal
columns). The pipeline files only call it (SPEC UPDATE 37 and 41).

| `solver:` | method | constraints | code |
|---|---|---|---|
| `direct` | PARDISO (pypardiso), symmetric indefinite with scaling and weighted matching, up to 4 steps of iterative refinement, residual guard 1e-8 | KKT matrix | `sg_solvers.direct:make_direct`, `kkt_upper`, `DirectFactor` |
| `superlu` | SciPy SuperLU, for a Python without PARDISO | KKT matrix | `sg_solvers.direct:make_superlu` |
| `cg_amg` | CG with a smoothed-aggregation AMG preconditioner (pyamg setup), Chebyshev smoothing of degree 3, the rigid modes as the near-null space of the coarse levels. On a GPU the fine level runs element by element | projected CG | `sg_solvers.cg_amg:make_cg_amg`, `near_nullspace`, `build_hierarchy` |
| `cg_cheb` | CG with block-Jacobi and a degree-4 Chebyshev preconditioner, matrix-free on the element tangents | projected CG | `sg_solvers.cg_cheb:make_cg_cheb` |
| `iterative` | the same as `cg_amg` (`ITERATIVE_DEFAULT`) | | `sg_solvers:make_solver` |
| `auto` (default) | `direct` below 1,200,000 dofs or for shell SGs and mixed meshes, `cg_amg` above (`_DIRECT_WALL`) | | `sg_solvers:resolve_auto_solver` |

The iterative solvers stop at a relative residual of 1e-10 per column and return the last iterate at the iteration
cap (cg_amg 500, cg_cheb 10000, `SOLVERS`, SPEC UPDATE 22 and 24). The projected CG works on
$PKP + (I - P)$ with $P = I - QQ^T$ and $Q$ an orthonormal basis of the constraint columns (`sg_solvers:_projected`,
`sg_solvers.cg_cheb` header). PARDISO with the default settings refused the KKT matrices of the shell SGs with
Lagrange rows, and the scaling and matching settings above fixed it (`work/S1/README.md`, SPEC UPDATE 19 and 41).

The `auto` rule: the direct factorization is the default for shells and beams because no SG of the test set passes
1.2 million dofs (SPEC UPDATE 35). Which iterative solver suits which size is compared in the benchmark tier
({doc}`../developer`). Timings measured during the rebuild under shared load are not reported here: a quiet rerun
before the release replaces them (SPEC UPDATE 32).
