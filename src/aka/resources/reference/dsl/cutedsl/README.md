# CuTeDSL reference

Selected resource bundle: `cutedsl`.
Agent workspace location: `reference/dsl/cutedsl/`.

Before choosing `cutlass.cute` imports or repairing a candidate, query the selected runtime's
environment (`python3 tools/sandbox.py --kind env -- --frameworks` and `--sources`) to verify
the exact installed CuTeDSL / CUTLASS version and target GPU architecture (`sm_80`, `sm_90`,
`sm_100`, `sm_103`, `sm_120`). Read [the programming guide](guide.md) before writing or
refactoring CuTeDSL candidates.
