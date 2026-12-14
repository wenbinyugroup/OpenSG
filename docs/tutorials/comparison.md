# Comparison with SwiftComp

One line per tutorial. Percent error: the largest 100 |OpenSG - reference| / |reference| over the law entries with |reference| >= 1e-6 max|reference|. Times in seconds, the second call of msg_homo in one Python process (under load, to be rerun quietly before release). SwiftComp time: begin and end times of its homogenization log.

| tutorial | case | model | element | elements | dofs | reference | % error vs reference | direct | superlu | cg_cheb | cg_amg | SwiftComp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [01](01_general_beam_sandwich.ipynb) | beam_rhc_tri3_r1 | Timoshenko beam | tri3 | 6640 | 12753 | SwiftComp .k | 1.4e-06 | 0.47 | 4.53 | 68.93 | 9.01 | 3.29 |
| [02](02_beam_classical.ipynb) | beam_prism_quad4_r0 | Euler-Bernoulli beam | quad4 | 8 | 45 | SwiftComp .k | 7.9e-07 | 0.013 | 0.011 | 0.012 | 0.018 | 0.25 |
| [03](03_beam_timoshenko_quad9.ipynb) | beam_isorect_quad9_r1 | Timoshenko beam | quad9 | 2 | 45 | SwiftComp .k | 2.1e-06 | 0.015 | 0.014 | 0.015 | 0.026 | 0.24 |
| [04](04_plate_classical_layup.ipynb) | plate_layup_line5_r0 | classical plate | line5 | 9 | 111 | SwiftComp .k | 3.8e-06 | 0.011 | 0.011 | 0.015 | 0.024 | 0.27 |
| [05](05_plate_refined_layup.ipynb) | plate_layup_line5_r1 | Reissner-Mindlin plate | line5 | 9 | 111 | SwiftComp .k | 3.8e-06 | 0.021 | 0.021 | 0.029 | 0.040 | 0.26 |
| [06](06_plate_classical_2d.ipynb) | plate_rhc_tri3_r0 | classical plate | tri3 | 6640 | 12753 | SwiftComp .k | 2.3e-06 | 0.40 | 4.35 | 41.10 | 13.25 | 3.10 |
| [07](07_plate_refined_3d.ipynb) | plate_cube_tet10_r1 | Reissner-Mindlin plate | tet10 | 48 | 375 | SwiftComp .k | 3.1e-06 | 0.063 | 0.066 | 0.11 | 0.31 | 0.36 |
| [08](08_solid_3d.ipynb) | solid_cube_bilayer_tet10 | 3-D solid | tet10 | 48 | 375 | SwiftComp .k | 1.6e-06 | 0.030 | 0.028 | 0.040 | 0.039 | 0.28 |
| [09](09_solid_element_frames.ipynb) | solid_udcomp_frames_tri3 | 3-D solid | tri3 | 1536 | 2403 | SwiftComp .k | 2.8e-06 | 0.10 | 0.28 | 0.38 | 0.37 | 1.05 |
| [10](10_thermal_cte.ipynb) | thermal_solid_two_phase_hex8 | 3-D solid | hex8 | 8 | 81 | SwiftComp .k | 4.9e-07 | 0.015 | 0.014 | 0.019 | 0.023 | - |
| [11](11_conduction.ipynb) | cond_two_phase_tet10 | heat conduction | tet10 | 48 | 125 | SwiftComp .k | 2.2e-06 | 0.022 | 0.021 | 0.021 | 0.021 | - |
| [12](12_void.ipynb) | plate_void_quad4_2d | classical plate | quad4 | 42 | 189 | SwiftComp .k | 2.9e-06 | 0.015 | 0.015 | 0.022 | 0.021 | 0.20 |
| [13](13_shell_line.ipynb) | line_laminate_square | 3-D solid | shell line3 | 112 | 1350 | stored OpenSG | 7.1e-09 | 0.065 | 0.094 | refused | 2.54 | - |
| [14](14_shell_surface.ipynb) | surface_schwarz_p | 3-D solid | shell tri3 | 26360 | 81216 | stored OpenSG | 1.4e-07 | 8.52 | not run | not run | 424.30 | - |
| [15](15_tapered_segment.ipynb) | seg_taper_bar_urc_segment12 | Timoshenko beam | hex8 | 42100 | 158541 | FEniCSx OpenSG | 2.1e-08 | 21.15 | not run | not run | 527.97 | - |
| [16](16_solvers.ipynb) | plate_rhc_tri3_r1 | Reissner-Mindlin plate | tri3 | 6640 | 12753 | SwiftComp .k | 2.3e-06 | 1.54 | 5.86 | 113.74 | 31.88 | 4.16 |

"not run": the shell surface and the tapered segment were timed with direct and cg_amg only. "refused": cg_cheb refuses shell SGs (6 dofs per node with drilling rows). SwiftComp "-": no SwiftComp log with begin and end times is stored for this SG, or SwiftComp has no such model (shell elements, the tapered segment).
