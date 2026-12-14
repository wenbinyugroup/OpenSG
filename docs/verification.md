# Verification

OpenSG is checked against independent references at three levels. The numbers live in the tests, so one pytest
command repeats every comparison after any change ({doc}`developer`).

## Tutorials

The tutorials are generated from the test cases: for each SG the mesh, the law, the percent error against the
SwiftComp `.sc.k` result and the time per solver (SPEC UPDATE 45). They are written by the tutorial generator into
`docs/tutorials/` and listed under *Tutorials* in the navigation.

```{toctree}
:maxdepth: 1
:glob:

tutorials/inde[x]
```

## Comparison with SwiftComp

The table of every test case against SwiftComp (law entries, percent error per entry) is part of the tutorials,
`docs/tutorials/`. The SwiftComp inputs and results are stored with the tests: `tests/swiftcomp/<case>/` and the
`swiftcomp/` folder of each case under `tests/solid/yaml` and `tests/shell/yaml`. The comparison runs with

```console
$ python -m pytest -m swiftcomp
```

SwiftComp's homogenization of an aperiodic SG uses free end faces with six average-strain constraints, a different
model from OpenSG's boundary-SG route ({doc}`theory/constraints`): those cases are a trend check, not a 1e-6 gate
(SPEC UPDATE 17).

## Other references

| reference | cases | where |
|---|---|---|
| OpenSG FEniCSx version (stored outputs) | tapered shell and solid segments | `tests/shell/manifest.json`, `tests/solid/manifest.json` |
| closed-form 1-D SG transverse shear G and Pagano's exact cylindrical bending | refined plate | `tests/analytical_g/`, to be added (SPEC UPDATE 43) |
| the previous OpenSG code (2.2.3 with fixes), saved numbers | every module | `tests/unit/data` |

Gate: every constitutive-law entry within $\max|C_{ij}^{new} - C_{ij}^{ref}| / \sqrt{C_{ii}C_{jj}} \le 10^{-10}$
against the saved references of the previous code, except the differences Akshat accepted one by one in the
design record (SPEC UPDATE 17 and 22).
