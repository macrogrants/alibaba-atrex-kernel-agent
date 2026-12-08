# CuTeDSL (`cutlass.cute`) Programming & Optimization Guide

## 1. Check Remote Environment & Architecture First

1. Run `python3 tools/sandbox.py --kind env -- --frameworks` and `--sources` to verify the exact installed `cutlass.cute` version and GPU architecture (`sm_90` Hopper, `sm_100`/`sm_103` Blackwell, `sm_120` Ada/Blackwell-class).
2. Match MMA atoms, TMA instructions, and shared-memory swizzle modes to the actual target SM architecture — Hopper (`wgmma`) and Blackwell (`tcgen05` / UMMA) have distinct lowering paths.

## 2. Core CuTeDSL Structure

- Entry decorators: `@cute.jit` for host launch/compilation wrapper, `@cute.kernel` for device kernels.
- Tensor/layout abstraction: `cute.runtime.from_dlpack(...)` (or `cute.Tensor` via DLPack) + explicit `cute.make_layout`, `cute.local_tile`, `cute.local_partition`.
- Compute & copy: `cute.make_tiled_copy`, `cute.make_tiled_mma`, `cute.copy`, `cute.gemm`, `cute.arch.sync_threads()`.
- Keep non-compute PyTorch tensor allocation and DLPack wrapping in the Python host wrapper; implement all target GPU computation directly in `@cute.kernel`.

## 3. Avoid Compilation Overhead on Multi-Shape Workloads

- Use dynamic tensor extents (`mark_layout_dynamic` / symbolic runtime shapes) for variable batch/token dimensions so a single compiled CuTeDSL binary covers many Shapes instead of recompiling per Shape.
- Cache compiled `@cute.jit` functions by `(dtype, static_hidden_dims, tile_config)` rather than re-compiling inside `Model.forward`.

## 4. Fast Data-Driven Iteration Loop

1. Use `--kind check` to catch compilation and lowering errors immediately.
2. Validate correctness on 1–2 representative Shapes (`--kind evaluate --mode correctness_only --shape-id <id>`) before full evaluation.
3. Use `--kind profile --level survey|sol|deep` and `--kind disassemble --fmt sass` to diagnose register spills, bank conflicts, occupancy, and memory vs Tensor Core utilization on the highest-weight Shapes (`metadata.json` `frequency_weight` / `production_performance`).
4. Keep final submissions strictly self-authored in CuTeDSL (no PyTorch/ATen compute ops or external prebuilt compute libraries in the runtime compute path).
