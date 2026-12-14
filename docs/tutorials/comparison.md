# Comparison with SwiftComp and VABS

One line per tutorial. Largest difference: the largest 100 |OpenSG - reference| / |reference| over the unique entries with |reference| >= 1e-6 max|reference|. OpenSG time: the time the opensg command prints, second call in one Python session. Reference time: begin and end times of the SwiftComp log where one is stored (one run on a shared server).

| tutorial | element | elements | dofs | reference | largest % difference | OpenSG time (s) | reference time (s) |
|---|---|---|---|---|---|---|---|
| [Airfoil section](airfoil_section.ipynb) | tri3 | 55399 | 90759 | VABS | 1.9e-01 | 8.20 | - |
| [Tapered blade segment](tapered_segment.ipynb) | hex8 | 42100 | 158541 | FEniCSx OpenSG | 1.1e-07 | 22.81 | - |
| [Laminate plate](laminate_plate.ipynb) | line5 | 9 | 111 | SwiftComp | 3.8e-06 | 0.020 | 0.26 |
| [Sandwich plate](sandwich_plate.ipynb) | tri3 | 6640 | 12753 | SwiftComp | 2.3e-06 | 0.42 | 3.10 |
| [Unidirectional composite](ud_composite.ipynb) | tri3 | 1536 | 2403 | SwiftComp | 2.8e-06 | 0.12 | 1.05 |
| [Square tube](square_tube.ipynb) | tri3 | 5384 | 9684 | SwiftComp | 2.4e-06 | 0.35 | 4.03 |
| [3-D SG sample](sg_3d_sample.ipynb) | tet4 | 545741 | 350553 | SwiftComp | 4.9e-06 | 85.39 | - |
| [Unidirectional composite thermal expansion](thermal_expansion.ipynb) | tri3 | 1018 | 1650 | SwiftComp | 1.7e-06 | 0.090 | 0.75 |
| [Unidirectional yarn conductivity](thermal_conductivity.ipynb) | tri3 | 1838 | 979 | SwiftComp | 5.0e-07 | 0.080 | - |
| [Cellular solid](cellular_solid.ipynb) | shell line3 | 60 | 726 | SwiftComp | 1.8e+00 | 0.050 | - |
| [Hierarchical square](hierarchical_square.ipynb) | shell line3 | 120 | 1440 | SwiftComp | 1.2e+01 | 0.080 | - |
| [Schwarz P lattice](schwarz_p_lattice.ipynb) | shell tri3 | 26360 | 81216 | the stored OpenSG result | 4.6e-07 | 7.44 | - |
| [Solvers](solvers.ipynb) | tri3 | 6640 | 12753 | SwiftComp | 2.3e-06 | 1.00 | 4.16 |
