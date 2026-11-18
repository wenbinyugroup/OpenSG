# The solid segment route

The solid segment route gives the beam properties of a 3-D solid beam segment with aperiodic ends. The segment is any
piece of a beam you mesh in solid elements: prismatic or tapered, from a CAD model or from a generator. OpenSG returns
the Timoshenko $6\times6$, the Euler-Bernoulli $4\times4$ and the $6\times6$ mass matrix of the segment, and the
Timoshenko $6\times6$ of each end section. Without `aperiodic: 1` the same yaml is a periodic 3-D beam SG on the same
axes ({ref}`sec-ug-periodic-beam-sg3d`).

## The header

A solid yaml selects the route with three header keys and a 3-D mesh.

% source: src/opensg_solid/sg_homo.py (plate_homo_2d), src/opensg_solid/sg_segment.py
```{code-block} yaml
:caption: Header of a solid beam segment.
:name: lst-ug-segment-header

msg: solid      # the solid engine
n_model: 1      # the beam model
refined: 1      # 1 = Timoshenko 6x6 in <base>.out, 0 = Euler-Bernoulli 4x4
aperiodic: 1    # the ends carry their own warping: the solid segment route
```

The mesh blocks are those of any solid yaml in the mesh dialect: `nodes`, `elements`, `sets` paired with the
`materials` by name, one `orientation` row per element, and a `density` in every material block. The same header on a
2-D beam SG (a cross-section) is refused with a message that names this route. Drop `aperiodic: 1` to run a
cross-section.

## Axes, ends and elements

- **Axes.** Mesh $z$ is the beam axis $x_1$, mesh $x$ is $x_2$ and mesh $y$ is $x_3$. This is the convention of the
  2-D beam SG, whose nodes are $[y_2\ y_3\ 0]$, extended to 3-D.
- **Frames.** Each `orientation` row lists the axes $e_1$, $e_2$, $e_3$ with their mesh components $(x, y, z)$, the
  spelling of the 2-D beam SG. A material block's `angle:` is applied as on the other routes.
- **Ends.** The two end sections are the element faces that lie in the planes $z = z_{min}$ and $z = z_{max}$. A hex8
  face is a quad4, a tet4 face a tri3 and a tet10 face a tri6. Each face keeps the material and the frame of its
  element. A segment with no element face in one of the end planes is refused.
- **Elements.** hex8, tet4, mixed hex8 and tet4, and tet10 for curved geometry. A tet10 mesh takes no linear
  elements. The node order is gmsh's.
- **Origin.** The nodes are used as given. The law is referred to the line $x = y = 0$ of the mesh: the strains of the
  $6\times6$ are the beam strains of that line, and the mass moments are taken about it.

## What the route computes

Each end section is solved as a 2-D beam SG: its Timoshenko $6\times6$ and its warping fields. The warping is pinned
as on the 2-D beam route: zero area mean of the displacement and of the rotation of the section. The 3-D segment is
then solved with the end warping as Dirichlet data on the end-face nodes, and the Timoshenko reduction gives the
segment's $6\times6$. Every energy term is divided by the segment length $L = z_{max} - z_{min}$, so the law is per unit
length of the segment.

:::{note}
How the end warping is pinned does not change an end section's law, but it changes the law of a tapered segment,
because the two ends then carry different rigid parts. The route pins it by the area means, as FEniCS OpenSG v1.2
does. Pinning it to the nodal rigid modes instead moved the test segments by $10^{-4}$ to $2\times10^{-2}$ of the
largest entry.
:::

The mass matrix integrates $\rho$, $\rho x_2$, $\rho x_3$, $\rho x_3^2$, $\rho x_2^2$ and $\rho x_2 x_3$ over the
segment volume and divides them by $L$. It is the mass per unit length averaged over the segment, about the line
$x = y = 0$, in the layout of the 2-D beam route (VABS). A material without `density` counts as density 0. A segment
with no density at all gets the zero matrix, and the log says so.

The route solves with SuperLU (`scipy.sparse.linalg.splu`) whatever `--solver` names. An iterative solver is refused.

## What the route writes

% source: src/opensg_solid/sg_segment.py (segment_homo, write_ends_out)
```{table} Files and log lines of the solid segment route. base is the yaml name without its extension.
:name: tab-ug-segment-out

| output | content |
|---|---|
| `<base>.out` | the law in the layout of the 2-D beam route: the Timoshenko $6\times6$ (`refined: 1`) or the Euler-Bernoulli $4\times4$ (`refined: 0`), its compliance, and the 6X6 mass matrix. The banner reads `msg-solid beam segment model, omega L, aperiodic ends at z ... and z ...` |
| `<base>_ends.out` | each end section's Timoshenko $6\times6$, its compliance and its section mass matrix, one block per end |
| `<base>_mesh.png` | the mesh, elements coloured by material, as on the other solid routes |
| ` route     :` | one log line with the length, both end planes and the faces of each end, for example `solid segment, length 2, ends z = 0 (16 quad4) and z = 2 (16 quad4)` |
| ` reference :` | the line the law is referred to |
| ` mass      :` | the mass per unit length and the mass centre, or the note that no density was given |
```

A dehomogenization (`opensg <segment.yaml> D`) is refused with one line: the route has no recovery yet.

## Python

`plate_homo_2d` runs the route from the header, or from its arguments for a file without them:

```python
from opensg_solid.sg_homo import plate_homo_2d

r = plate_homo_2d("segment.yaml")                       # the header selects the route
r = plate_homo_2d("mesh.yaml", n_model=1, boundary="aperiodic", refined=1)
r["C_eff"], r["C_eff_EB"], r["Mass"]                    # 6x6, 4x4, 6x6 per unit length
[e["C_eff"] for e in r["ends"]]                         # each end section's 6x6
```

(sec-ug-periodic-beam-sg3d)=
## The periodic 3-D beam SG

Drop `aperiodic: 1` from the header and the same yaml runs as a periodic 3-D beam SG: one period of a beam that
repeats along its axis. The axes, frames and origin are those of the segment route above: mesh $z$ is the beam axis
$x_1$, mesh $x$ is $x_2$, mesh $y$ is $x_3$, the `orientation` rows use the 2-D beam SG spelling, and the law is
referred to the line $x = y = 0$ of the mesh.

% source: src/opensg_solid/sg_homo.py (plate_homo_2d, check_periodic_beam_ends, periodic_beam_mass)
- **Period.** The period is the $z$ span $L = z_{max} - z_{min}$ (`omega` in the `.out` banner). Every energy term and
  the mass integrals are divided by $L$, so the law and the mass matrix are per unit length.
- **Periodic ends.** The nodes of the end face $z = z_{max}$ are tied to those of $z = z_{min}$. Both faces must carry
  the same nodes, shifted by $L$, within OpenSG's periodic tolerance ($10^{-6}$, absolute). A taper, a twist or any
  mesh whose end faces differ is refused before the solve, with the largest gap and the advice to add
  `aperiodic: 1` (the segment route) or to mesh one period whose end faces match.
- **Elements.** hex8, tet4 or tet10, one type per mesh. Mixed hex8 and tet4 runs on the segment route only.
- **Outputs.** `<base>.out` in the layout of the 2-D beam route: the Timoshenko $6\times6$ (`refined: 1`) or the
  Euler-Bernoulli $4\times4$ (`refined: 0`), its compliance and the 6X6 mass matrix when a material has a density. The
  banner reads `msg-solid beam model, omega L, periodic 3-D SG along mesh z (x1), x2 = mesh x, x3 = mesh y`, and the
  log has the lines ` beam axis : mesh z (x1), x2 = mesh x, x3 = mesh y, periodic along z, period L` and
  ` reference :`.
- **Recovery.** A dehomogenization (`D`) is refused with one line: the 3-D beam SG has no recovery yet. Recover the
  local fields on the 2-D section SG of the same section.

A prismatic bar gives the law and the mass matrix of its 2-D section. A section whose material changes along $z$
(layers along the beam axis) gives the series law of the period: with $\nu = 0$ the extension stiffness is
$A$ times the harmonic mean of $E$ exactly, and the bending stiffnesses approach $I$ times that mean as the mesh is
refined along $z$ (linear hex8 elements cannot hold the quadratic deflection inside the period).

Up to OpenSG 2.1.1 this route gave no law: the beam macro map took the beam axis for $x_3$ (NaN in all 36 terms at
`refined: 1`, a singular $4\times4$ at `refined: 0`), the periodic map tied the mesh $x$ faces, and the mass matrix
integrated a hex8 as the quad of its first four nodes.

## Checks

The periodic 3-D beam SG is tested in `tests/unit/test_beam_sg3d_periodic.py`, with a gate of $10^{-8}$ of the
largest entry against the 2-D section and the segment route. The levels measured on the test meshes:

- A prismatic hex8 or tet4 bar of one material equals its 2-D section and the segment route to between $10^{-16}$
  and $2\times10^{-15}$ of the largest entry (law and mass), and so do the tests with two isotropic materials across
  the section, an off-origin section and orthotropic frame rows turned 30 degrees about $x_3$.
- The levels grow with the contrast and the frames: on a bar of an orthotropic and an isotropic material, the
  orthotropic half under a general frame row (turned about all three axes), with the section off the origin, an
  independent check measured the Timoshenko $6\times6$ at $7.6\times10^{-13}$ of the largest entry from its 2-D
  section and $1.1\times10^{-12}$ from the segment route, the Euler-Bernoulli $4\times4$ at $2.4\times10^{-15}$ and
  $1.3\times10^{-15}$, the mass at $6\times10^{-16}$.
- A tet10 bar differs from its tri6 section by $3\times10^{-5}$ (the discretization: the 3-D quadratic space holds
  warping the tri6 section does not).
- The aluminium bar of the knowledge base equals SwiftComp 2.1 on the same periodic 3-D deck to every printed digit.
- A taper is refused before the solve.

A section that varies along $z$ converges slowly in bending with linear hex8 elements: with two layers of
$\nu = 0$ materials ($E$ = 70 and 210 GPa) in one period, $EI_2$ came out $+24\,\%$ above $I$ times the harmonic mean
of $E$ at 2 elements per period and $+1.5\,\%$ at 16 ($EI_3$ $+10\,\%$ and $+0.26\,\%$, with $EA$ and the mass exact
at every level), so mesh each layer with several elements along $z$. Quadratic tet10 elements, which hold a quadratic
deflection inside one element, should also help (not measured on a layered bar).

The segment route is tested in `tests/unit/test_solid_segment.py` on small generated segments.

- A prismatic hex8, tet4 or mixed segment equals its end section to $10^{-14}$ of the largest entry, and each end
  section equals OpenSG's 2-D beam route on the same face mesh to $2\times10^{-15}$.
- A prismatic tet10 segment differs from its end section by the discretization: $6.3\times10^{-4}$ on the test mesh,
  smaller on finer meshes. The isotropic $EA$, $EI$ and their couplings are exact.
- On two tapered tubes the segment law equals FEniCS OpenSG v1.2 to $6\times10^{-14}$ at the same quadrature, and to
  $0.22\times10^{-6}$ at the higher degree FEniCS picks for the non-affine hexes. The mass matrices agree to
  $2\times10^{-14}$.
- With the nodal pinning of the JAX port the route comes from, the segment and end laws equal the port's to
  $4\times10^{-15}$, prismatic and tapered.
- The mass matrix of a tapered segment equals its closed form, and rotated frame rows equal the block-angle twin.

## Where the algorithm comes from

The route is FEniCS OpenSG v1.2's tapered solid segment (`compute_stiffness` with `Taper=True`, `compute_timo_boun` and
`get_mass_solid` with `Taper=True`), through its JAX port in the OpenSG-TW-claude repository
(`opensg_jax/fe_jax/solid_taper.py`). The mass matrix has $-i_{23}$ in its product-of-inertia entries, as the 2-D beam
route and VABS do. FEniCS v1.2 writes $+i_{23}$ there. The two agree for a section symmetric about either axis.

## See also

- {doc}`analysis_settings` for the header keys and the other routes.
- {doc}`coordinate_systems` for the frame rows and the order of the beam strains.
- {doc}`output_files` for the `.out` layout.
