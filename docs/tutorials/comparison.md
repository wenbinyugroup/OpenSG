# Time Compare with Benchmark

One line per tutorial. Largest difference: the largest 100 |OpenSG - reference| / |reference| over the unique entries with |reference| >= max|reference| / 1000. OpenSG time: the time the opensg command prints, second call in one Python session. Reference time: start to end of the SwiftComp or VABS run in the timing kit, run on a Windows desktop computer, not the server OpenSG ran on (one run on a shared server).

| tutorial | element | elements | dofs | reference | largest % difference | OpenSG time (s) | reference time (s) |
|---|---|---|---|---|---|---|---|
| [Airfoil section](airfoil_section.ipynb) | tri3 | 6658 | 11835 | VABS | 1.5e-06 | **0.54** | 147.31 |
| [Tapered blade segment](tapered_segment.ipynb) | hex8 | 42974 | 162060 | OpenSG FEniCSx | 6.5e-03 | **15.48** | 33.20 |
| [Laminate plate](laminate_plate.ipynb) | line5 | 9 | 111 | SwiftComp | 1.0e-06 | **0.030** | 0.26 |
| [Sandwich plate](sandwich_plate.ipynb) | tri3 | 6640 | 12753 | SwiftComp | 2.3e-06 | **0.44** | 3.10 |
| [Unidirectional composite](ud_composite.ipynb) | tri3 | 1536 | 2403 | SwiftComp | 2.8e-06 | **0.13** | 1.05 |
| [Square tube](square_tube.ipynb) | tri3 | 5384 | 9684 | SwiftComp | 2.4e-06 | **0.43** | 4.03 |
| [3D SG sample](sg_3d_sample.ipynb) | tet4 | 545741 | 350553 | SwiftComp | 4.9e-06 | **82.72** | 1667.50 |
| [Unidirectional composite thermal expansion](thermal_expansion.ipynb) | tri3 | 1018 | 1650 | SwiftComp | 1.7e-06 | **0.12** | 0.75 |
| [Unidirectional yarn conductivity](thermal_conductivity.ipynb) | tri3 | 1838 | 979 | SwiftComp | 5.0e-07 | **0.080** | 0.76 |
| [Cellular solid](cellular_solid.ipynb) | shell line3 | 60 | 726 | SwiftComp | 1.8e+00 | **0.060** | - |
| [Hierarchical square](hierarchical_square.ipynb) | shell line3 | 120 | 1440 | SwiftComp | 1.2e+01 | **0.070** | - |
| [Schwarz P lattice](schwarz_p_lattice.ipynb) | shell tri3 | 26360 | 81216 | the stored OpenSG result (the SwiftComp result is to be added) | 1.1e-12 | **7.44** | - |
| [Solvers](solvers.ipynb) | tri3 | 6640 | 12753 | SwiftComp | 2.3e-06 | **1.00** | 4.16 |
