# Thermal properties

OpenSG computes two thermal properties of an SG. Both are requested in the yaml, by a material key, and
nothing thermal runs when no material gives the key.

- The thermal expansion (`cte`) is one more load case of the elastic SG problem, in every model: the
  effective coefficients of thermal expansion of the solid model, and the thermal stress resultants
  and free thermal strains of the plate and beam models.
- The thermal conductivity (`conductivity`) is a field problem of its own, after Liu, Peng and Yu
  (2021). It gives the effective 3x3 conductivity of the solid model.

The keys, their forms and the refusals are in {doc}`../user_guide/materials_and_layups`. This page
gives the equations, what is checked and what is not computed. The notation follows
{doc}`constitutive`: y1 y2 y3 are the SG axes, ω is the SG measure, ⟨⟨·⟩⟩ is the integral over the
SG and ⟨·⟩ = ⟨⟨·⟩⟩/ω the average.

## The temperature inside the SG

Liu, Peng and Yu (2021) write the temperature as the macro temperature plus a small fluctuation,
θ(x, y) = θ̄(x) + ε w(x, y), with x the macro coordinates, y the SG coordinates and ε the ratio of the
SG size to the macro size. Two things follow.

- To the order of the macro models the temperature is uniform over the SG. The thermoelastic SG
  problem therefore takes one temperature change θ̄ for the whole SG.
- The fluctuation w is driven by the macro temperature gradient ∇θ̄. Solving for it gives the
  effective conductivity.

## Thermal expansion: one more load case

### The law of a point

    σ = C (ε − α θ) = C ε − b θ,    b = C α

| term | meaning |
|---|---|
| σ, ε | the 3-D stress and strain, Voigt order 11 22 33 23 13 12, engineering shears |
| C | the 6x6 stiffness of the material at the point |
| α | the CTE column [α11 α22 α33 2α23 2α13 2α12], the free thermal strain per unit temperature |
| θ | the temperature change from the stress-free state |
| b | the free thermal stress per unit temperature, C α |

α is a strain per degree, so the ply angle and the element frame turn it as a strain.

### The SG problem

The fluctuating displacement is w = S V (S the shape functions, V the nodal values), as in the elastic
problem. With the temperature change θ̄ the SG functional has one more load term, and stationarity
in V gives

    E V = −Dhε ε̄ + Dhθ θ̄,    Dhθ = ⟨⟨(Γh S)ᵀ C α⟩⟩

| term | meaning |
|---|---|
| E, Dhε | the SG stiffness matrix and the strain load matrix of the elastic problem |
| ε̄ | the macro strains of the model (solid, plate or beam) |
| Dhθ | the thermal load column: the free thermal stress pushed onto the nodes |
| Γh | the derivatives in the SG coordinates that turn w into a strain |

V = V0 ε̄ + Vθ θ̄. V0 is the elastic solution, and Vθ solves E Vθ = Dhθ: one more right-hand side on
the same matrix as the unit macro strains. With the direct solver the matrix is factorized once for all
the load cases.

### The macro law

    σ̄ = C̄ ε̄ − β̄ θ̄ = C̄ (ε̄ − ᾱ θ̄)
    β̄ = (Dεθ + V0ᵀ Dhθ) / ω,    Dεθ = ⟨⟨Γεᵀ C α⟩⟩
    ᾱ = C̄⁻¹ β̄

| term | meaning |
|---|---|
| C̄ | the effective stiffness of the model (6x6 solid, ABD plate, 4x4 or 6x6 beam) |
| Γε | the operator that maps the macro strains onto the 3-D strain (the identity for the solid model) |
| β̄ | the effective thermal stress coefficients, the macro stress of a unit temperature change with the macro strain held at zero, with the sign reversed |
| ᾱ | the macro strain of a free unit temperature change |

What each model prints, per unit temperature change:

| model | block | entries |
|---|---|---|
| solid (`n_model: 3`) | The Effective Coefficients of Thermal Expansion | ᾱ = alpha11 alpha22 alpha33 2alpha23 2alpha13 2alpha12, SG axes |
| plate, Kirchhoff-Love | The Effective Thermal Stress Resultants per Unit Temperature Change | β̄ = N11T N22T N12T M11T M22T M12T |
| plate, Reissner-Mindlin | the same | the six above, then Q1T = Q2T = 0 |
| beam, Euler-Bernoulli | the same | β̄ = F1T M1T M2T M3T |
| beam, Timoshenko | the same | F1T F2T F3T M1T M2T M3T, with F2T = F3T = 0 |
| plate and beam | The Effective Thermal Strains per Unit Temperature Change | ᾱ, the law's compliance times the resultants |

The transverse shear entries of the refined laws are zero because the temperature is uniform along the
plate or beam: a temperature that varies along it would load the shear through its gradient. For the
laminate (a 1-D plate SG) the resultants are the thickness integrals of classical lamination theory,
NT = ∫ Q αe dy3 and MT = ∫ y3 Q αe dy3, with Q the plane-stress stiffness and αe the in-plane CTEs.

### The sign convention

OpenSG prints β̄ as the resultant of the free thermal stress C α. It is positive where the material
expands, the sign of classical lamination theory:

    N = A ε + B κ − NT θ̄,    M = B ε + D κ − MT θ̄

SwiftComp 2.1 prints the plate and beam thermal resultants with the opposite sign. The CTEs of the
solid model agree with SwiftComp's in sign and value.

## Thermal conductivity

The formulation is that of Liu, Peng and Yu (2021), equations (6) to (14) and (18).

### The SG problem

Steady conduction with Fourier's law, q = −K ∇θ. The temperature gradient at a point of the SG is the
macro gradient plus the gradient of the fluctuation:

    ∇θ = ∇θ̄ + Γh w

The fluctuation w is periodic on the SG and has zero average. It is the one that makes the conduction
"energy" stationary:

    Π = ½ ⟨(∇θ̄ + Γh w)ᵀ K (∇θ̄ + Γh w)⟩ = ½ ∇θ̄ᵀ K̄ ∇θ̄

| term | meaning |
|---|---|
| K | the 3x3 conductivity of the material at the point, in the SG axes |
| ∇θ̄ | the macro temperature gradient [∂θ̄/∂x1, ∂θ̄/∂x2, ∂θ̄/∂x3] |
| w | the temperature fluctuation, one unknown per node |
| Γh | the gradient in the SG coordinates [∂/∂y1, ∂/∂y2, ∂/∂y3]. A 2-D SG has no ∂/∂y1, a 1-D SG keeps ∂/∂y3 only |
| K̄ | the effective conductivity |

Π is not the thermodynamic free energy. It is the quadratic form whose stationary point is steady
conduction: inside each material div q = 0, the normal flux is continuous across a material
interface, and it is antiperiodic on opposite faces of the SG.

### Finite elements

With w = S V:

    E = ⟨⟨(Γh S)ᵀ K (Γh S)⟩⟩       (N x N, the conduction matrix of the SG)
    D_hg = ⟨⟨(Γh S)ᵀ K⟩⟩           (N x 3, the load of the three unit gradients)
    D_gg = ⟨⟨K⟩⟩                    (3 x 3, the integral of the conductivity)
    E V0 = −D_hg                    (three right-hand sides)
    K̄ = (D_gg + V0ᵀ D_hg) / ω

N is the number of independent nodes after the periodic node map. D_gg/ω alone is the volume average
of K, the upper bound that ignores the fluctuation. V0ᵀ D_hg/ω = −D_hgᵀ E⁻¹ D_hg/ω is the correction
the fluctuation brings. It is negative semidefinite: the fluctuation never raises the conductivity in
any direction.

The structure is that of the elastic SG problem with one unknown per node in place of three, K in
place of C and the three unit gradients in place of the six unit strains. OpenSG solves it on its own
matrix, with the elastic solve's periodic node map, SG measure ω, element batches of a mixed SG, and a
sparse direct solver. One node is pinned, because w is defined up to a constant and the constant does
not change K̄. In the aperiodic mode the boundary nodes take w = 0, as the elastic unknowns do.

### Rotation

The conductivity is a second-order tensor like α. A ply angle a about y3 turns it as

    K′ = R K Rᵀ,    R = [[cos a, −sin a, 0], [sin a, cos a, 0], [0, 0, 1]]

and the element frame of `orientation` turns the result in the direction the stiffness uses. Liu,
Peng and Yu (2021) write the same rule as K = βᵀ K′ β, with β the direction cosines of a yarn path.
The six yaml values are tensor components: k23, k13 and k12 are not doubled.

### What K̄ reduces to

Three closed forms hold exactly and the tests check them.

- One material, any SG: K̄ is the material's K after its rotation.
- A 1-D SG (layers along y3): K̄33 = 1/⟨1/K33⟩ (layers in series), K̄i3 = K̄33 ⟨Ki3/K33⟩ and
  K̄ij = ⟨Kij − Ki3 K3j/K33⟩ + K̄i3 K̄3j/K̄33, with i, j = 1, 2.
- A 2-D SG in y2 y3 whose materials have K12 = K13 = 0: K̄11 = ⟨K11⟩ (phases in parallel along y1).

Liu, Peng and Yu (2021) give a target for a fibre yarn: T700S carbon fibre (10.2 W/(m K) along the
fibre, 1.256 across) in epoxy (0.18), hexagonal packing, fibre volume fraction 0.6, K̄11 = 6.157 and
K̄22 = K̄33 = 0.473 W/(m K).

## What is checked against SwiftComp

### Thermal expansion

SwiftComp 2.1 and OpenSG ran the same 15 thermoelastic SGs, written from the same arrays:

| cases | model | SG |
|---|---|---|
| S1, S2 | solid | two isotropic phases, a 2-D SG and a 3-D SG of hex8 |
| P2 | Kirchhoff-Love plate | two isotropic layers (a bimetal) |
| B1 | Euler-Bernoulli and Timoshenko beam | a square section, one quadrant of the second material |
| R01, R02, R03 | solid | a unidirectional carbon/epoxy square pack, a silicon carbide particle in aluminium, a quasi-isotropic laminate as a 1-D SG |
| R04, R05, R07 | Kirchhoff-Love plate | a quasi-isotropic laminate, an unsymmetric cross-ply, a chip package |
| R06 | Reissner-Mindlin plate | a sandwich with glass faces on a foam core |
| R08 | Timoshenko beam | a box spar with carbon caps and ±45 glass webs |
| R09, R10 | Euler-Bernoulli beam | a steel I-beam with a bonded carbon strip, a bimetal thermostat strip |

Every block both programs print agrees to 1e-6 per entry: the stiffness and compliance, the solid
engineering constants and CTEs, the thermal resultants (with the opposite sign) and the beam mass
matrix. The largest entry difference is 2.0e-8, in R08's classical 4x4, which is the inverse of printed
numbers. Every other block agrees to 1.7e-9 or better. Each entry is judged on its own scale: a matrix
entry on the square root of the product of its two diagonal entries, a resultant on its own size. The
15 cases are a test of the suite, `tests/msg_k_reference/test_swiftcomp_thermal.py`, and
`tests/unit/test_cte_laminates_clt.py` checks six laminates against classical lamination theory.

Three differences are expected and are not errors.

- The 2-node plate D block. On 2-node line elements SwiftComp integrates with one point, so its plate
  D block is the midpoint value. On P2 its D66 is exactly 15/16 of OpenSG's and its D11 and D22 are
  0.93154 of OpenSG's. Neither program gives the exact lamination D on linear elements, so a 1-D plate
  SG needs elements of higher order for an exact D. The A and B blocks and the resultants agree.
- The extension stiffness line. SwiftComp's line "The extension stiffness EA" holds 1/S11, not K11.
- The printed blocks. For a Timoshenko beam SwiftComp prints only F1T M1T M2T M3T. For a
  Reissner-Mindlin plate run with temperature it prints only the classical 6x6. Those are compared
  where both print them.

A plain-weave SG with yarn frames (44,544 tet4 elements) also agrees with SwiftComp in the 6x6 and the
six CTEs in every printed digit.

### Thermal conductivity

A SwiftComp benchmark of the conductivity is being prepared: SwiftComp conduction runs and the matching
OpenSG yamls on 2-D and 3-D SGs, among them the yarn of Liu, Peng and Yu (2021). Until it has run, the
conductivity is checked by the closed forms above.

## What is not computed

- The effective specific heat.
- Conduction in the plate and beam models. Their runs print one NOTE line and ignore `conductivity`.
- Recovery of local thermal fields. The D route recovers no thermal strain or stress, no temperature
  fluctuation and no heat flux.
- A temperature that varies through the thickness of a plate, across a beam section, or along the
  plate or beam. The thermal load is one uniform θ̄.
- The shell engine (`msg: shell`). It has no thermal capability.
- The solid segment route (aperiodic beam segment). It prints one NOTE line and ignores `cte`.
- The `gamg` solver refuses a non-zero `cte`.

## References

- X. Liu, B. Peng, W. Yu, "Multiscale modeling of the effective thermal conductivity of 2D woven
  composites by mechanics of structure genome and neural networks", International Journal of Heat and
  Mass Transfer 179 (2021) 121673. doi:
  [10.1016/j.ijheatmasstransfer.2021.121673](https://doi.org/10.1016/j.ijheatmasstransfer.2021.121673).
