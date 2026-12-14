# Code map

How the code of `src/opensg` fits together, drawn from a code graph of the source (graphify, built from the Python syntax tree) and checked against it. The {doc}`Python API <../api>` describes each function.

## Architecture

The data path of one SG, one box per module with its main functions. Homogenization reads the SG, builds the element batches and the constraints (periodic map, Lagrange rows), assembles the element stiffness with the MSG strain operators, solves one KKT system for the fluctuations V0 (and V1 for the refined models) and forms the constitutive law. It saves the result in `<base>.npz`. Dehomogenization takes V0 and V1 from there, with the same element batches and periodic map, and recovers the local strain and stress of each load case without a new solve. The failure analysis evaluates the criteria on those stresses. `homo_solid` and `homo_shell` (`sg_homo`) call the homogenization steps in turn, `dehom_solid` and `dehom_shell` (`sg_dehom`) the dehomogenization steps.

```{mermaid}
%%{init: {"themeVariables": {"fontSize": "22px"}}}%%
flowchart TB
  subgraph H["Homogenization: opensg case.yaml"]
    Y(["SG yaml"])
    R["<b>sg_utilities</b><br/><i>nodes, elements, materials, header</i><br/>read_sg"]
    M["<b>sg_mesh</b><br/><i>element batches, SG measure</i><br/>build_batches<br/>type_groups<br/>sg_measure"]
    C["<b>sg_constraints</b><br/><i>periodic map, Lagrange rows, boundary SG values</i><br/>detect_periodicity<br/>periodic_remap<br/>rigid_body_rows<br/>boundary_values"]
    G["<b>sg_gamma</b><br/><i>MSG strain operators</i><br/>_grad_rows<br/>_macro_Ge<br/>_operator_rows"]
    A["<b>sg_assembly</b><br/><i>element stiffness and the operator columns</i><br/>solid_system<br/>element_tables<br/>system_columns"]
    S["<b>sg_solvers</b><br/><i>one KKT solve: V0, then V1</i><br/>make_solver"]
    L["<b>sg_constitutive</b><br/><i>constitutive law</i><br/>classical<br/>timoshenko<br/>rm_plate_law<br/>mass_law"]
    W["<b>sg_main, sg_write</b><br/><i>.out, .ech, .npz</i><br/>save_homo<br/>write_sc_K"]
  end
  subgraph DF["Dehomogenization and failure: opensg case.yaml D, F"]
    D["<b>sg_dehom</b><br/><i>macro strains of the load cases, local strain and stress</i><br/>macro_states<br/>dehom_solid<br/>dehom_shell"]
    F["<b>sg_failure</b><br/><i>failure index, strength ratio, first failure, envelope</i><br/>msg_failure"]
    O["<b>sg_write</b><br/><i>_dehom.txt, VTU, _failure.txt</i><br/>write_dehom<br/>write_failure"]
  end
  Y --> R
  R --> M
  R --> C
  M --> A
  G --> A
  A --> S
  C --> S
  S --> L
  L --> W
  W --> D
  M --> D
  C --> D
  D --> F
  D --> O
  F --> O
```

The sections below open each step: the entry function in a bold box and, one box per module, the public functions it calls. Private helpers and the helpers for timing, errors and number formats are left out.

## The opensg command

`opensg case.yaml [D | F]` calls `run(path, mode)`. Mode H (no letter) homogenizes and saves the result, D dehomogenizes, F runs the failure analysis. D and F read the saved homogenization.

```{mermaid}
flowchart LR
  e["run"]
  m0["<b>sg_dehom</b><br/>msg_dehom<br/>read_dehom"]
  e --> m0
  m1["<b>sg_failure</b><br/>msg_failure"]
  e --> m1
  m2["<b>sg_homo</b><br/>msg_homo"]
  e --> m2
  m3["<b>sg_main</b><br/>load_homo<br/>save_homo<br/>shell_layups"]
  e --> m3
  m4["<b>sg_nonlinear</b><br/>msg_nonlinear"]
  e --> m4
  m5["<b>sg_utilities</b><br/>read_sg"]
  e --> m5
  m6["<b>sg_write</b><br/>write_dehom<br/>write_envelope<br/>write_failure<br/>write_nonlinear<br/>write_strength<br/>write_vtu"]
  e --> m6
  style e stroke-width:3px
```

## Homogenization

`msg_homo` reads the yaml and dispatches on `msg` to the solid route or the shell route. Each route builds the element batches, the constraint rows and the kernel columns, solves the KKT system once and forms the constitutive law.

```{mermaid}
flowchart LR
  e["msg_homo"]
  m0["<b>sg_homo</b><br/>homo_shell<br/>homo_solid"]
  e --> m0
  m1["<b>sg_utilities</b><br/>read_sg"]
  e --> m1
  style e stroke-width:3px
```

## Solid route

The solid route: periodicity check, element tables, the system columns of the operators, the solve, the law algebra (classical, Timoshenko, Reissner-Mindlin), the thermal and mass blocks.

```{mermaid}
flowchart LR
  e["homo_solid"]
  m0["<b>sg_assembly</b><br/>conduction_system<br/>gamma_l_columns<br/>solid_system<br/>thermal_columns"]
  e --> m0
  m1["<b>sg_constitutive</b><br/>classical<br/>conductivity_law<br/>mass_law<br/>rm_H_blocks<br/>rm_first_order_rhs<br/>rm_plate_law<br/>tapered_timoshenko<br/>thermal_entries<br/>timoshenko<br/>timoshenko_rhs"]
  e --> m1
  m2["<b>sg_constraints</b><br/>boundary_values<br/>detect_periodicity<br/>dirichlet_lift<br/>expand_columns<br/>macro_axes<br/>periodic_remap<br/>reduced_node_map<br/>restore_dirichlet<br/>rigid_body_rows"]
  e --> m2
  m3["<b>sg_mesh</b><br/>build_batches<br/>sg_measure<br/>solid_end_faces<br/>type_groups"]
  e --> m3
  m4["<b>sg_solvers</b><br/>make_solver"]
  e --> m4
  m5["<b>sg_solvers.direct</b><br/>assemble_csr"]
  e --> m5
  m6["<b>sg_types</b><br/>Result<br/>SG"]
  e --> m6
  m7["<b>sg_utilities</b><br/>material_arrays<br/>periodic_beam_points"]
  e --> m7
  style e stroke-width:3px
```

## Shell route

The shell route: the layup SGs of the walls (1-D solid SGs), the wall strips and junctions, the shell system, the solve and the law. A segment that is not periodic along the beam axis solves its two ends first as short periodic strips (segment_end_strips) and prescribes their fields on the segment, as the solid route does.

```{mermaid}
flowchart LR
  e["homo_shell"]
  m0["<b>sg_assembly</b><br/>gamma_l_columns<br/>shell_C_ess<br/>shell_system<br/>shell_system_columns"]
  e --> m0
  m1["<b>sg_constitutive</b><br/>classical<br/>mass_law<br/>timoshenko<br/>timoshenko_from_blocks<br/>timoshenko_rhs"]
  e --> m1
  m2["<b>sg_constraints</b><br/>boundary_values<br/>detect_periodicity<br/>dirichlet_lift<br/>expand_columns<br/>lagrange_parts<br/>periodic_remap<br/>reduced_node_map<br/>restore_dirichlet<br/>rigid_link_rows<br/>shell_constraint_rows"]
  e --> m2
  m3["<b>sg_homo</b><br/>end_field<br/>homo_solid<br/>solve_ends"]
  e --> m3
  m4["<b>sg_mesh</b><br/>is_line_mesh<br/>line_junctions<br/>line_order<br/>line_strip<br/>segment_axis<br/>segment_end_strips<br/>sg_measure<br/>shell_batches<br/>strip_tables<br/>surface_e1<br/>type_groups"]
  e --> m4
  m5["<b>sg_solvers</b><br/>make_solver"]
  e --> m5
  m6["<b>sg_solvers.direct</b><br/>assemble_csr"]
  e --> m6
  m7["<b>sg_types</b><br/>Result"]
  e --> m7
  m8["<b>sg_utilities</b><br/>element_sections<br/>layup_sgs"]
  e --> m8
  style e stroke-width:3px
```

## Dehomogenization

`msg_dehom` turns each load case into macro strains, then recovers the local strain and stress, by the solid route or by the two-step shell route (wall resultants, then the plies).

```{mermaid}
flowchart LR
  e["msg_dehom"]
  m0["<b>sg_dehom</b><br/>dehom_shell<br/>dehom_solid<br/>read_dehom"]
  e --> m0
  m1["<b>sg_homo</b><br/>msg_homo"]
  e --> m1
  m2["<b>sg_main</b><br/>load_homo<br/>shell_layups"]
  e --> m2
  m3["<b>sg_utilities</b><br/>read_sg"]
  e --> m3
  style e stroke-width:3px
```

## Failure

`msg_failure` recovers the stresses of each load case through `msg_dehom`, rotates them to the material axes and evaluates the criterion of each material: the failure index and strength ratio, the first-failure loads and the failure envelope.

```{mermaid}
flowchart LR
  e["msg_failure"]
  m0["<b>sg_dehom</b><br/>msg_dehom"]
  e --> m0
  m1["<b>sg_failure</b><br/>element_frames<br/>failure_envelope<br/>per_unit<br/>sr_min"]
  e --> m1
  m2["<b>sg_homo</b><br/>msg_homo"]
  e --> m2
  m3["<b>sg_utilities</b><br/>read_sg"]
  e --> m3
  style e stroke-width:3px
```

## Solvers

One solver interface: the direct solvers (PARDISO, SuperLU) and the conjugate-gradient solvers with an algebraic-multigrid or a Chebyshev preconditioner.

```{mermaid}
flowchart LR
  e["make_solver"]
  m0["<b>sg_solvers</b><br/>K_mv<br/>hints<br/>inner<br/>resolve_auto_solver<br/>solve"]
  e --> m0
  m1["<b>sg_solvers.cg_amg</b><br/>amg_precond<br/>ebe_level<br/>ebe_route<br/>make_cg_amg<br/>near_nullspace<br/>pyamg_available"]
  e --> m1
  m2["<b>sg_solvers.cg_cheb</b><br/>device_batches<br/>ebe_matmul<br/>make_cg_cheb"]
  e --> m2
  m3["<b>sg_solvers.direct</b><br/>assemble_csr<br/>make_direct<br/>make_superlu<br/>pardiso_available"]
  e --> m3
  style e stroke-width:3px
```

## Modules

Each module of `src/opensg`, its role and the opensg modules it imports (at the top of the file or inside a function). The finite-element core `fe_jax` is imported by `sg_mesh`, `sg_elements`, `sg_assembly`, `sg_nonlinear` and `sg_solvers/cg_cheb`.

| module | role | imports from opensg |
|---|---|---|
| `opensg` | OpenSG: multiscale structural mechanics by the Mechanics of Structure Genome (MSG), in JAX. | `sg_dehom`, `sg_failure`, `sg_homo`, `sg_main`, `sg_utilities` |
| `sg_assembly` | element residuals of SGs meshed with solid elements and with shell elements, and their assembly. | `sg_errors`, `sg_gamma`, `sg_mesh`, `sg_utilities` |
| `sg_constitutive` | constitutive-law algebra of the SG from block products (no solve, no assembly). | `sg_elements`, `sg_errors`, `sg_mesh` |
| `sg_constraints` | periodicity of the SG faces, periodic renumbering, Dirichlet values and Lagrange rows. | `sg_assembly`, `sg_elements`, `sg_errors` |
| `sg_dehom` | linear dehomogenization of one SG: local strain and stress from the macro strains or forces. | `sg_assembly`, `sg_constitutive`, `sg_constraints`, `sg_errors`, `sg_homo`, `sg_main`, `sg_mesh`, `sg_solvers`, `sg_utilities` |
| `sg_elements` | the one table of OpenSG element types, keyed (element dimension, nodes). | `sg_errors` |
| `sg_errors` | the error types OpenSG raises. | - |
| `sg_failure` | initial failure of one SG: failure index and strength ratio from the dehomogenized stresses. | `sg_constitutive`, `sg_dehom`, `sg_errors`, `sg_homo`, `sg_utilities` |
| `sg_gamma` | MSG strain operators of solid and shell elements and the shell tying, fixed unless the theory changes. | `sg_elements`, `sg_errors`, `sg_mesh` |
| `sg_homo` | linear homogenization of one SG: its constitutive law, read from one yaml. | `sg_assembly`, `sg_constitutive`, `sg_constraints`, `sg_errors`, `sg_mesh`, `sg_solvers`, `sg_solvers/direct`, `sg_types`, `sg_utilities` |
| `sg_main` | the opensg command and run(yaml). | `sg_dehom`, `sg_errors`, `sg_failure`, `sg_homo`, `sg_nonlinear`, `sg_solvers`, `sg_utilities`, `sg_write` |
| `sg_mesh` | basis and quadrature tables, basix node order, element batches of mixed meshes and the boundary SGs of an aperiodic direction. | `sg_elements`, `sg_errors` |
| `sg_nonlinear` | geometrically nonlinear classical beam on a 2-D cross-section SG meshed with solid elements. | `sg_assembly`, `sg_constitutive`, `sg_constraints`, `sg_errors`, `sg_homo`, `sg_main`, `sg_mesh`, `sg_solvers`, `sg_utilities` |
| `sg_solvers` | linear solvers of the fluctuation system K X = B, one interface (make_solver -> solve). | `sg_constraints`, `sg_errors`, `sg_solvers/cg_amg`, `sg_solvers/cg_cheb`, `sg_solvers/direct` |
| `sg_solvers/cg_amg` | smoothed-aggregation AMG (pyamg setup) preconditioned CG in jax, fine level element by element on GPU. | `sg_solvers/cg_cheb` |
| `sg_solvers/cg_cheb` | block-Jacobi + Chebyshev preconditioned CG, matrix-free on the element tangents. | - |
| `sg_solvers/direct` | stiffness csr from the element tangents and a sparse direct solve, one factorization per system. | `sg_errors` |
| `sg_types` | the SG and the homogenization result as typed objects. | - |
| `sg_utilities` | SG input and its key table, materials, element properties, the 1-D layup SG, profiling, batch run. | `sg_constitutive`, `sg_errors`, `sg_main`, `sg_solvers`, `sg_types` |
| `sg_write` | the files of an opensg run: .out, .ech, dehomogenization and nonlinear text tables, VTU files. | `sg_constitutive`, `sg_constraints`, `sg_elements`, `sg_errors`, `sg_mesh`, `sg_utilities` |
