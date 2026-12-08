# SwiftComp 2.1 conduction results: the fixtures of test_swiftcomp_conduction.py

Each folder is one case and one test. It holds:

- `<case>.yaml`: the OpenSG input of the solid model (`n_model: 3`) with `conductivity` and `density` per material
  and no elastic constants, so OpenSG solves the conduction problem alone (the conduction-only run).
- `<case>.sc`: the SwiftComp 2.1 conduction deck of the same SG (control line `2 0 trans_flag 0`, analysis 2):
  the same nodes, elements, materials, frames and layer angles.
- `<case>.sc.k`: SwiftComp's result, run with `SwiftComp <case>.sc 3D H`. These files arrive after Akshat's
  SwiftComp runs on a licensed machine. Until then the gate test of a folder is skipped with the run line. Only a
  missing `.sc.k` skips: a `.sc.k` of 0 bytes fails with one line ("<case>.sc.k is empty: SwiftComp failed on this
  deck, see <case>.sc.ech"), because a failed SwiftComp run leaves exactly such a file. Copy the `.sc.ech` in too
  when a run fails.

The decks and the source yamls come from the SwiftComp benchmark of OpenSG's effective thermal conductivity
(sets 1 to 3 of 2026-12-03 and 2026-12-07): set 1 the basic SGs, set 2 the yarn SGs of CompositesAI's gmsh mesher,
set 3 the quadratic elements, an anisotropic material, tilted layers and a laminate. Each fixture yaml is the
benchmark yaml with the elastic keys (`type`, `E`, `nu`, `G`, `engineering`, `C`, `elastic`) taken out of its
material blocks and nothing else changed. The benchmark ran each yaml with those keys on OpenSG 2.2.2, and the
fixture yaml prints the same conductivity rows on the conduction-only run. Each `.sc` is a byte copy of the
benchmark deck, so a `.sc.k` of the benchmark belongs to the fixture deck. The decks of sets 1 and 3 have CR LF line
ends and the two yarn decks LF, and git keeps them as they are. Conductivities in W/(m K), lengths as in each yaml.

| case | SG | elements | materials | frames or layer angles | exact |
|---|---|---|---|---|---|
| L0_two_layer_1d | 1-D | 4 line2 | k 10 below y3 = 0.5, k 1 above, isotropic | none, the two ends a slave-master pair | K11 = K22 = 5.5, K33 = 1/0.55 |
| S1_two_phase_2d | 2-D | 16 quad4 | k 10 in the middle 2 x 2, k 1 around | none | K11 = 3.25 |
| S2_two_phase_3d | 3-D | 8 hex8 | k 10 in one corner hex, k 1 in seven | none | K11 = K22 = K33 |
| R01_square_pack_2d | 2-D | 256 quad4 (O-grid) | k 10 in the fibre (fraction 0.6), k 1 in the matrix | none | K11 = 6.4 |
| R02_SiC_Al_particle_3d | 3-D | 1000 hex8 | voxel SiC sphere 125.6 in Al 6061-T6 167 | none | K11 = K22 = K33 |
| S5_frames_3d | 3-D | 8 hex8 | orthotropic 10 / 2 / 0.5 in six, k 1 in two | six element frames, a layer angle of 25 deg in three | K equal to S5g |
| S5g_frames_resolved_3d | 3-D | 8 hex8 | S5's six turned tensors as anisotropic materials, k 1 in two | none | K equal to S5 |
| yarn_vf060_a20 | 2-D | 1838 tri3 | T700S fibre 10.2 / 1.256 / 1.256 along y1, epoxy 0.18, yarn fibre fraction 0.60, hexagonal pack | the global frame in every element | K11 = the area average of k11 |
| yarn_vf085_a20 | 2-D | 1808 tri3 | the same at yarn fibre fraction 0.85 | the global frame in every element | K11 = the area average of k11 |
| Q1_two_phase_tri6_2d | 2-D | 32 tri6 | S1's layout, each quad split into two triangles | none | K11 = 3.25, K22 = K33, K23 = 0 |
| Q1_twin_tri3_2d | 2-D | 32 tri3 | the same triangles without midside nodes | none | K11 = 3.25 |
| Q2_two_phase_tet10_3d | 3-D | 48 tet10 | S2's layout, each hex split into six tets | none | K11 = K22 = K33, off-diagonals equal |
| Q2_twin_tet4_3d | 3-D | 48 tet4 | the same tets without midside nodes | none | K11 = K22 = K33, off-diagonals equal |
| A1_anisotropic_one_material_3d | 3-D | 8 hex8 | one material [k11 k22 k33 k23 k13 k12] = [5, 3, 2, 0.4, -0.3, 0.7] | none | K = that tensor |
| A2_tilted_layers_3d | 3-D | 8 hex8 | two layers normal to y3, the yarn 6.157 / 0.473 / 0.473 turned +30 and -60 deg about y2, given as six values | none | layered formulas: K11 1.4876326, K22 0.473, K33 2.7058775, K13 -1.0550311 |
| L4_qi_laminate_3d | 3-D | 16 hex8 | [0/45/-45/90] plies of the yarn 6.157 / 0.473 / 0.473 | the deck's layer table, the yaml's `angle` | K11 = K22 = 3.315, K33 = 0.473, K12 = 0 |

What the cases check, beyond the agreement of the two programs: the 1-D SG (L0), isotropic phases on quad4, hex8 and
an O-grid (S1, S2, R01, R02), element frames and layer angles turning the conductivity (S5 against S5g), the yarn of
CompositesAI's woven conductivity route (the two yarns), tri6 and tet10 against their linear twins (Q1, Q2), all six
entries of an anisotropic tensor (A1), a K13 from layers turned out of the plane (A2) and the layer table (L4).
In the Q2 pair the off-diagonals are a discretization error of the six-tet split, the same mesh in both programs.

## How the test compares

The test runs `opensg <case>.yaml` and reads OpenSG's 3x3 "The Effective Thermal Conductivity". From the `.sc.k` it
reads SwiftComp's 3x3 under "The Effective Stiffness Matrix" (SwiftComp's title for the conductivity of a conduction
run) and under "The Effective Compliance Matrix" (the resistivity). Every entry of OpenSG's K is compared with
SwiftComp's conductivity, and every entry of inv(K) with SwiftComp's resistivity, on sqrt(|Kii Kjj|) of OpenSG's
matrix (of inv(K) for the resistivity) against 1e-6. Both programs print 8 significant digits, so equal results
differ by about 1e-7. A `.sc.k` with bytes that holds no 3x3 pair (blank lines, a 6x6, an error message) fails.

test_deck_and_yaml_are_the_same_sg reads every deck back against its yaml: nodes, connectivity, the conductivity of
every element in its material axes, the yaml's `angle` against the deck's layer table, and omega.

## Adding a SwiftComp result

Run `SwiftComp <case>.sc 3D H` beside the benchmark deck, then copy `<case>.sc.k` into the case's folder, only when
the benchmark deck equals the fixture deck byte for byte. The test of that folder then runs without a code change.
