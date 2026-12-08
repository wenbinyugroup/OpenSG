# SwiftComp 2.1 thermoelastic results: the fixtures of test_swiftcomp_thermal.py

Each folder is one case and one test. It holds three files:

- `<case>.yaml`: the OpenSG input, with the key `cte` in its material blocks.
- `<case>.sc`: the SwiftComp 2.1 deck of the same SG (thermoelastic analysis, uniform temperature).
- `<case>.sc.k`: SwiftComp's result, run with `SwiftComp <case>.sc 3D H` (solid model), `2D H` (plate) or `1D H`
  (beam).

SwiftComp 2.1 ran these decks on 2026-12-03. The decks and yamls were made by the OpenSG-AI study
cte_msg/benchmark_swiftcomp, which also holds the comparison script these tests follow.

| Case | Model | SG |
|---|---|---|
| S1_two_phase_2d | solid | 2-D, two isotropic phases |
| S2_two_phase_3d | solid | 3-D, two isotropic phases |
| R01_UD_AS4_epoxy_square | solid | 2-D, AS4 fibre in 3501-6 epoxy, square pack, fibre fraction 0.60 |
| R02_SiC_Al_particle | solid | 3-D, SiC particle in Al 6061-T6, 1000 hex8 |
| R03_QI_laminate_solid | solid | 1-D, [0/45/90/-45]s AS4/3501-6, the 3-D properties of the stack |
| P2_bimetal_KL | plate, Kirchhoff-Love | 1-D, two isotropic layers, 2-node line elements |
| R04_QI_plate_KL | plate, Kirchhoff-Love | 1-D, [0/45/-45/90]s AS4/3501-6, one 5-node element per ply |
| R05_crossply_unsym_KL | plate, Kirchhoff-Love | 1-D, [0/0/90/90] T300/914C |
| R06_sandwich_RM | plate, Reissner-Mindlin | 1-D, E-glass [0/90] faces on a 10 mm PVC foam core |
| R07_chip_package_KL | plate, Kirchhoff-Love | 1-D, copper, die attach and silicon |
| B1_two_material_EB | beam, Euler-Bernoulli | 2-D, two isotropic materials |
| B1_two_material_Timo | beam, Timoshenko | 2-D, the same section |
| R08_box_spar_Timo | beam, Timoshenko | 2-D, 40 x 20 mm box spar, carbon caps and +-45 glass webs |
| R09_CFRP_steel_Ibeam_EB | beam, Euler-Bernoulli | 2-D, steel I-beam with a bonded CFRP strip |
| R10_thermostat_strip_EB | beam, Euler-Bernoulli | 2-D, Invar 36 and brass bimetal strip |

## How the test compares

Every block both programs print is compared entry by entry at 1e-6: a matrix entry on sqrt(|Cii Cjj|) (the plate
matrix block by block, A, B and D), a vector entry on its own size with the floors of `swiftcomp_k_parse.py`.
The rules that come from SwiftComp's output:

- SwiftComp prints the plate and beam thermal stress resultants with the opposite sign of OpenSG's (OpenSG prints the
  resultants of the free thermal stress C alpha). They are compared with -OpenSG.
- For a Timoshenko beam SwiftComp prints the thermal resultants F1T M1T M2T M3T only, and its classical 4x4 is
  compared with OpenSG's Euler-Bernoulli run of the same yaml.
- SwiftComp integrates a 2-node line element with one point, so its plate D block on such a mesh is the midpoint
  value. P2_bimetal_KL asserts the D ratios as numbers (D66 exactly 15/16) instead of skipping them.
- The line "The extension stiffness EA" holds 1/S11, not K11, and is not compared.

The module docstring of `test_swiftcomp_thermal.py` lists the blocks only one program prints.

## Adding a case

Put a new folder `<case>/` with `<case>.yaml`, `<case>.sc` and `<case>.sc.k` here. It becomes a new test without any
code change.
