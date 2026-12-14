# Getting help with OpenSG

## Where to ask

- **A question on using OpenSG** (setting up a yaml, choosing a model, reading the `.out`): open a thread in
  [GitHub Discussions](https://github.com/wenbinyugroup/OpenSG/discussions), category Q&A. Search the existing
  threads and the [documentation](docs/index.md) first.
- **A bug** (an error, a crash, a wrong or changed number): open a
  [bug report](https://github.com/wenbinyugroup/OpenSG/issues/new?template=bug_report.yml).
- **A new capability or a change of behavior**: open a
  [feature request](https://github.com/wenbinyugroup/OpenSG/issues/new?template=feature_request.yml).
- **A conduct problem**: follow [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Do not use a public issue for it.

## What to include

- The OpenSG version (`pip show opensg`), the Python version, the operating system, and CPU or GPU.
- The SG yaml that shows the problem, as small as possible, and the exact command (`opensg case.yaml`).
- The full screen output or traceback as text, and the `.out` and `.ech` files the run wrote.
- For a number you believe is wrong: the reference you compare with (SwiftComp, VABS, a closed-form result or a
  3-D finite-element model), its version, its input, and both numbers side by side.

A difference from a verified reference is treated as a bug. Do not post data you are not allowed to share. A
smaller SG with the same behavior is just as useful.

## Response

OpenSG is maintained by the Multiscale Structural Mechanics Group at Purdue University. Issues and discussions are
answered on a best-effort basis.
