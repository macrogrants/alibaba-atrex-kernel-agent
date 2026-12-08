# TileLang reference

Selected resource bundle: `tilelang`.
Agent workspace location: `reference/dsl/tilelang/`.

Before choosing TileLang imports or repairing a candidate, query the selected runtime's
environment (`python3 tools/sandbox.py --kind env -- --frameworks` and `--sources`) to verify
the exact installed TileLang version (for example, `tilelang-for-sail` on PPU vs upstream
TileLang on NVIDIA/AMD). Read [the programming guide](guide.md) before writing or refactoring
multi-kernel TileLang candidates.

Do not install a different upstream TileLang version locally and assume its APIs or lowering
passes match the remote worker. Verify compilation, correctness, and performance on the target
hardware through Runtime (`check`, `evaluate`, `profile`, `disassemble`).
