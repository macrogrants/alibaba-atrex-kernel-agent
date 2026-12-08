# TileLang Programming & Optimization Guide (Including PPU `tilelang-for-sail`)

## 1. Read the Version-Matched Local Source First

1. Check `references/` for a Supervisor-mounted version-matched DSL source repository (for example `references/tilelang-for-sail/` with `examples/ppu/`) **before** running GPU `--kind command` API probes. Read targeted slices locally to confirm exact API signatures, pass config keys, and PPU idioms.
2. Run `python3 tools/sandbox.py --kind env -- --frameworks` and `--sources` to verify the exact remote package version.
3. On Alibaba PPU (`ZW-M890P` / `ZW810E`), workers typically run **`tilelang-for-sail`** (e.g. `0.1.12+v0.2.0` or `0.1.8+v0.1.0.ppu2.1.0`). Do **not** install a newer upstream wheel locally and rely on upstream-only sugar; stick to primitives verified in the mounted source or with `--kind check`.

## 2. Core Kernel Structure & Unique Kernel Naming

```python
import tilelang
import tilelang.language as T


@tilelang.jit
def matmul_bf16_kernel(M, N, K, block_M=128, block_N=128, block_K=32, num_stages=2, threads=128):
    @T.prim_func
    def matmul_bf16_impl(
        A: T.Tensor((M, K), "bfloat16"),
        B: T.Tensor((N, K), "bfloat16"),
        C: T.Tensor((M, N), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), "bfloat16")
            B_shared = T.alloc_shared((block_N, block_K), "bfloat16")
            C_local = T.alloc_fragment((block_M, block_N), "float32")
            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[bx * block_N, ko * block_K], B_shared)
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.copy(C_local, C[by * block_M, bx * block_N])
    return matmul_bf16_impl
```

- **Give every `@T.prim_func` a unique descriptive function name** (e.g. `gdn_conv_prefill_impl`, `gdn_chunk_scan_impl`). **Never** name multiple kernels `def main(...)`: TileLang emits `<func_name>_kernel`, so naming them `main` collapses every kernel into `main_kernel` in ACU (`--kind profile`), NCU, and `torch.profiler`, destroying per-stage latency attribution and breaking `--kernel-regex` filtering.
- **Do NOT use `from __future__ import annotations`** in Python files that define `@T.prim_func` / `@tilelang.jit` functions: postponed string annotations break TileLang's runtime `T.Tensor(...)` / `T.StridedTensor(...)` signature inspection.

Core primitives safe across `tilelang-for-sail` and upstream releases:
- Kernel entry: `@tilelang.jit` + `@T.prim_func` + `with T.Kernel(grid_x, grid_y, ..., threads=...) as (...):`
- Buffers: `T.alloc_shared(shape, dtype)`, `T.alloc_fragment(shape, dtype)`, `T.alloc_local(shape, dtype)`
- Data movement & compute: `T.copy(...)`, `T.gemm(A, B, C, transpose_A=..., transpose_B=...)`, `T.clear(buf)`, `T.fill(buf, val)`
- Loops & reductions: `T.Pipelined(n, num_stages=...)`, `T.Parallel(...)`, `T.serial(...)`, `T.reduce_sum(...)`, `T.reduce_max(...)`
- Explicit synchronization when mixing elementwise/shared-memory staging: `T.sync_threads()` / `T.use_swizzle(...)` where supported.

## 3. Avoid JIT Compilation Explosion on Multi-Shape Workloads

- **Critical for 10+ Shapes:** Compiling a separate static kernel for every `(M, N, K, batch, seq_len)` tuple can trigger 100–200+ JIT compilations during a full Evaluate and hit the per-step timeout.
- **Prefer symbolic dynamic dimensions (`T.symbolic("M")`)** or a small set of bucketed/power-of-two specializations so total compiled kernels stay small (typically < 20) across the full Shape set.
- Cache compiled handles at module/class level keyed only by structural compile parameters (not per-call tensor objects).

## 4. Numerical & PPU `tilelang-for-sail` Pitfalls

- **Accumulation precision:** Always accumulate BF16/FP16 GEMM and reductions in `float32` (`T.alloc_fragment(..., "float32")`), then cast at output store to match the reference contract.
- **In-place / non-contiguous / aliased state views:** Check `metadata.json` (`benchmark_contract.mutates_inputs`). For non-contiguous or aliased KV/SSM cache slices, use `T.StridedTensor` (or explicit stride parameters) rather than assuming contiguous `T.Tensor`. Never overwrite read-only inputs or out-of-bounds slots; guard every indirect slot index (`0 <= slot < capacity`).
- **False-positive data-race checks on indirect gather/scatter:** When disjoint indirect slot updates trigger TileLang's static race checker, pass `pass_configs={tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True}` (confirm exact pass config key in mounted `references/tilelang-for-sail/`).
- **Tile/warp/layout legality on `sm_89`-class PPU:** Keep `block_M`, `block_N`, `block_K` multiples of 16/32 (with `block_M * block_N` divisible by warp count and MMA atom size), keep `T.Parallel` / `T.Layout` extents power-of-two and thread-divisible to avoid TVM `Could not normalize iterators` failures, and watch TSM/SMEM footprint when increasing `num_stages` on large tiles.
- **Avoid ambiguous boolean expressions inside TVM/TIR:** Prefer explicit `T.if_then_else(...)` or nested `if` guards rather than chained Python boolean operators on TIR expressions.
- **`tilelang-for-sail` eager parser syntax constraints:**
  - Scalar variables created by `T.alloc_var(dtype)` must be updated by variable assignment (`acc = val`), **not** indexed item store (`acc[0] = val` raises `TypeError: 'BufferLoad' object does not support item assignment`).
  - Do **not** iterate over Python tuples/lists inside `@T.prim_func` (e.g. `for off in (8, 4, 2, 1):` raises `TypeError: Invalid for loop, got ... (<class 'tuple'>)`); use `range(...)`, `T.serial(...)`, `T.unroll(...)`, or explicit unrolling.
- **Zero host-device sync in `forward()` (critical for decode / small-batch Shapes):**
  - **Never** call `.cpu()`, `.item()`, `.tolist()`, or `torch.cuda.synchronize()` on the hot `forward()` path. D2H synchronization adds a **500+ us** wall-clock floor that GPU kernel profilers (`acu`) do not attribute to any kernel (watch `forward_e2e_us` vs `gpu_kernel_sum_us` and `host_overhead_us` in `PROFILE_JSON`).
  - Pass `cu_seqlens`, `state_indices`, and `has_initial_state` directly as device tensors into TileLang kernels; eliminate Python per-request `for` loops and temporary `F.pad` / `torch.zeros_like` allocations.
- **PPU `tilelang-for-sail` AIU Tensor Lowering for GEMMs:**
  - For `T.gemm` kernels on Alibaba PPU (`sm_89`), check mounted `references/tilelang-for-sail/` for PPU AIU lowering & swizzle pass configs (e.g. `TL_DISABLE_AIU_LOWER: False`, `TL_DISABLE_LDMAT_SWZL: False`) and verify non-zero `pipes.aiu_pct` via `--profile-level sol` so GEMMs do not silently degrade to ~10× slower scalar FALU execution.
- **Fuse tiny kernels in launch-bound regimes:**
  - When small-batch / decode latency is ~100–200 us and `profile` shows ≥6 lightweight kernels or high `host_overhead_us`, fuse adjacent prep, elementwise, conv, norm, and gating stages to cut launch latency and intermediate global-memory round-trips.

## 5. Fast Data-Driven Iteration Loop

1. Verify syntax & compilation quickly with `--kind check` before running full evaluations.
2. Validate correctness on **1–2 representative Shapes** (`--kind evaluate --mode correctness_only --shape-id <id>`) first. Pass all evaluate flags **before** `--` (never `--kind evaluate -- --mode ...`).
3. **Use real hardware profiling (`--kind profile`) once you have a working TileLang baseline:** Coarse `dev` wall-clock timers tell you *which* stage is slow, but not *why* at the hardware level. After your first accepted/passing fused TileLang kernel, follow the 3-level profiling funnel on the highest-weight Shapes (check `metadata.json` `frequency_weight` / `production_performance`):
   - **Discover kernels (`survey`)**: `--kind profile --profile-level survey --profile-shape-id <heavy_shape_id>` (on Alibaba PPU this automatically invokes **`acu`** and lists kernels sorted by duration, plus `forward_e2e_us` vs `gpu_kernel_sum_us` to catch host-sync overhead).
   - **Roofline & hardware counters (`sol`)**: **Do not stop at `survey`!** Follow up on the Top-1/Top-2 kernels with `--kind profile --profile-level sol --profile-shape-id <heavy_shape_id> --kernel-regex <your_kernel_prefix>` (~20–30s) to inspect `traffic` (`achieved_dram_gbps`), `pipes` (`aiu_pct`/`tensor_pct`/`falu_pct`/`lsu_req_pct`), `resources` (`registers_per_thread`/`waves_per_cu`/occupancy), and Roofline balance.
   - **Warp stalls & deep bottlenecks (`deep`)**: `--kind profile --profile-level deep --profile-shape-id <heavy_shape_id> --kernel-name <exact_kernel_name>` (or `--kernel-regex <pattern>`) to inspect Top warp `stalls`, memory coalescing, and bank conflicts so hardware counters drive your next tile/pipeline/fusion iterations instead of guesswork.
4. Run full `--kind evaluate --mode full` only when a candidate is verified on representative cases and ready to measure across the whole workload. Note that when Agate auto-sharding is active, full evaluate coalesces all Shapes that fit within the job timeout into a single multi-GPU distributed job automatically.
