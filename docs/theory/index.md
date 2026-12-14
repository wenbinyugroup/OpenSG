# Theory

OpenSG implements the linear elastic form of the Mechanics of Structure Genome (MSG) (Yu 2016, Yu 2025). The pages
below give the theory from the bottom up, one page per macroscopic model, in the symbols of Yu (2025).

Notation: $\epsilon$ is the small parameter and $\varepsilon$ a strain. $\langle\cdot\rangle$ is the average and
$\langle\langle\cdot\rangle\rangle$ the integral over the SG.

## What MSG does

- The structure genome (SG) is the smallest mathematical building block of the structure: a line through a
  laminate, a cross-section or a unit cell (Yu 2025, Sec. 1.11).
- The macroscopic model is the model the structure is analysed with: a beam, a plate or a 3-D solid. MSG gives its
  constitutive law.
- The displacement inside the SG is that of the macroscopic model plus a fluctuation $w$, the unknown of the SG
  problem (Yu 2025, Sec. 7.2).
- Homogenization finds $w$ by minimizing the strain energy of the SG for given macro strains. The energy that remains
  is the effective law (Yu 2025, Sec. 7.3).
- Dehomogenization turns the macro strains of the structural analysis back into the local displacement, strain and
  stress inside the SG (Yu 2025, Sec. 7.3).

| macroscopic model | `n_model` | law, `refined: 0` | law, `refined: 1` | SG dimension |
|---|---|---|---|---|
| beam | 1 | Euler-Bernoulli $4\times4$ | Timoshenko $6\times6$ | 2 or 3 |
| plate | 2 | Kirchhoff-Love $6\times6$ ($A$, $B$, $D$) | Reissner-Mindlin $8\times8$ (adds $G$) | 1, 2 or 3 |
| 3-D solid | 3 | Cauchy continuum $6\times6$ | | 1, 2 or 3 |

## Reading order

{doc}`basics` sets up the SG problem common to every model. {doc}`beam`, {doc}`plate` and {doc}`solid` give the
operators and the laws of each macroscopic model. {doc}`shell` replaces the solid elements of the SG by shell walls,
and {doc}`mitc` gives the shell elements of those walls. {doc}`thermal`, {doc}`constraints` and {doc}`units_solvers`
complete the SG problem.

```{toctree}
:maxdepth: 2

basics
beam
plate
solid
shell
mitc
thermal
constraints
units_solvers
```

## References

- Yu, W. (2016). A unified theory for constitutive modeling of composites. *Journal of Mechanics of Materials and
  Structures*, 11(4), 379–411. <https://doi.org/10.2140/jomms.2016.11.379>
- Yu, W. (2025). *Multiscale structural mechanics: Top-down modeling of composite structures using mechanics of
  structure genome*. John Wiley & Sons, Hoboken, NJ. <https://doi.org/10.1002/9781119092704>
