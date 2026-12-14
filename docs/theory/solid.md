# 3-D solid model (`n_model: 3`)

Notation: $\varepsilon$ is a strain and $\langle\langle\cdot\rangle\rangle$ the integral over the SG. The SG problem is
that of {doc}`basics`.

## SG and macro strains

The 3-D solid keeps all three macro coordinates, and the macroscopic model is the Cauchy continuum. Its SG is a 1-D
line through a laminate, a 2-D cell such as a fiber composite in $(y_2, y_3)$, or a 3-D unit cell (Yu 2025,
Sec. 1.11). The macro strains carry engineering shears (Yu 2025, Sec. 7.2):

$$
\bar\varepsilon = [\varepsilon_{11}\ \varepsilon_{22}\ \varepsilon_{33}\ 2\varepsilon_{23}\ 2\varepsilon_{13}\
2\varepsilon_{12}]^T .
$$

## Operators

Every macro strain is a local strain of the same name, so $\Gamma_\varepsilon$ is the $6\times6$ identity (Yu 2025,
Sec. 7.2):

$$
\Gamma_\varepsilon = I_6 .
$$

Implementation: `sg_gamma._macro_Ge` (`n_model` 3).

$\Gamma_h$ is that of {doc}`basics` for the dimension of the SG. The solid model is classical only, so $\Gamma_l$ does
not enter.

## Law

The zeroth-order problem of {doc}`basics` gives the $6\times6$ stiffness (Yu 2025, Sec. 4.11.3)

$$
\bar\sigma = \bar C\, \bar\varepsilon, \qquad
\bar C = \frac{1}{\omega}\left( D_{\varepsilon\varepsilon} + V_0^T D_{h\varepsilon} \right) .
$$

$\omega$ is the length, area or volume that the SG spans, voids included: the length along $y_3$ for a 1-D SG, the
area in $(y_2, y_3)$ for a 2-D SG and the volume for a 3-D SG (Yu 2025, Sec. 7.3). The yaml key `omega` overrides
it, for an SG with voids at its boundary.

## Constraints and periodicity

The constraints are $\langle w_i\rangle = 0$. The SG is periodic along each direction that it spans: $w$ takes equal
values on each pair of opposite faces (Yu 2025, Sec. 4.11.3). A pair that is not periodic is allowed only along
$x_1$, for the elastic law ({doc}`constraints`).

## Shell SGs

A solid law can also come from an SG of shell walls ({doc}`shell`): a line-element SG periodic in its plane, or a
surface-element SG periodic along $x_1$, $x_2$ and $x_3$.

## Dehomogenization

The macro strains, or the stresses turned into strains by $\bar C^{-1}$, give the local fields of {doc}`basics`:
$\Gamma = \Gamma_h S V_0 \bar\varepsilon + \bar\varepsilon$ and $\sigma = C\Gamma$.

## References

- Yu, W. (2025). *Multiscale structural mechanics: Top-down modeling of composite structures using mechanics of
  structure genome*. John Wiley & Sons, Hoboken, NJ. <https://doi.org/10.1002/9781119092704>
