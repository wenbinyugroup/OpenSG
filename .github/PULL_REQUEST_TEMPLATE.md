## What this changes

<!-- One topic per pull request. Link the issue: "Closes #123". -->

## Checklist

- [ ] `pytest tests/unit -m "not slow"` and `pytest -m ci tests/solid tests/swiftcomp` pass locally, and the GitHub
      workflow passes.
- [ ] Every change of behavior has a new or updated test. New test cases have a reference and their provenance in
      `manifest.json` (`source`).
- [ ] Test references are unchanged, or every changed reference is listed below with its old and new numbers and
      the reason.
- [ ] New and changed functions have NumPy-style docstrings (Parameters with shapes, Returns), and the module
      headers list only their inputs.
- [ ] No unused functions, arguments or files are left, and constraints are Lagrange rows only.
- [ ] No case is slower than on `main` (median of 3 runs after a warm-up, fixed thread counts), or the timings are
      given below.
- [ ] A line is added under "Unreleased" in `CHANGELOG.md`.

## Changed references and timings

<!-- case | quantity | old | new | reason. Timings: case | main (s) | this branch (s). Delete if not needed. -->
