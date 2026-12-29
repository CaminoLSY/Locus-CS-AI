# Fused CUDA gated linear attention kernel

A single-kernel CUDA implementation of the gated linear attention (GLA) recurrence with the per-thread state column held in fp32 registers, fp32/bfloat16/float16 input and output storage, a multi-architecture fatbin, a pure PyTorch reference, and a dtype-aware benchmark comparing it with eager PyTorch, `torch.compile`, and a CUDA Graph replay baseline.

## Overview

For batch `B`, heads `H`, sequence length `T`, key channels `DK`, and value channels `DV`, the state `S_t` is `(DK, DV)` per batch-head pair:

```text
S_0 = 0
S_t[d_k, d_v] = g_t[d_k] * S_{t-1}[d_k, d_v] + k_t[d_k] * v_t[d_v]     (g_t in (0, 1)^DK)
o_t[d_v]      = sum_{d_k} q_t[d_k] * S_t[d_k, d_v]
```

`q, k, g` are `(B, H, T, DK)` and `v`, output are `(B, H, T, DV)` tensors in `float32`, `bfloat16`, or `float16` (all four inputs must share one dtype). `g = sigmoid(...)` is computed outside the kernel and stored in the same dtype as the other inputs. `DK, DV in {64, 128}`; `B` and `H` are unrestricted. In every storage dtype the kernel converts inputs to `float` on load, stages `q_t, k_t, g_t` in float shared memory, keeps the state column `s[DK]` in float registers, accumulates the readout in float, and converts only the per-step output back to the storage dtype.

![CUDA kernel pipeline](../../assets/cuda-kernel-pipeline.svg)
*Kernel pipeline: PyTorch GPU tensors (fp32/bf16/fp16) -> ctypes launchers `launch_gla` / `launch_gla_bf16` / `launch_gla_fp16` -> one CUDA block per `(batch, head)` with `DV` threads, a float register-resident state column `s[DK]` per thread, and float shared-memory broadcast of `q_t, k_t, g_t` -> output tensor in the input storage dtype on the caller's CUDA stream. The PyTorch reference covers CPU-only machines and CI.*

## Design

- **One block per `(b, h)` sequence, `DV` threads per block.** Thread `tid` owns value channel `d_v = tid` and keeps its entire state column `S[:, tid]` (`DK` floats) in registers for all `T` steps, initialized to zero. The state never touches global memory, and the readout `q_t . S[:, d_v]` is a local dot product with no cross-thread reduction.
- **Shared memory only broadcasts inputs.** At each step the block cooperatively loads `q_t`, `k_t`, `g_t` (`DK` floats each, converted from the storage dtype on load) into shared memory, then each thread reads its `v_t[tid]`, updates `s[i] = fmaf(k[i], v_local, g[i] * s[i])`, accumulates `acc = sum_i q[i] * s[i]`, converts `acc` to the storage dtype, and writes `out_t[tid]`. Two `__syncthreads()` per step protect the shared buffers.
- **Mixed-precision storage with an fp32 accumulator.** One template `gla_kernel<T, DK, DV>` with `T in {float, __nv_bfloat16, __half}` instantiates all 12 variants (3 dtypes x 4 `(DK, DV)` shapes). `float`/`__nv_bfloat16`/`__half` loads use `__bfloat162float`/`__half2float` (or identity for `float`); stores round to nearest even via `__float2bfloat16`/`__float2half`. Shared memory and the register state stay `float`, so the arithmetic path is identical for all three dtypes and only load/store conversion differs. There is no `--use_fast_math`.
- **Standalone shared library via `ctypes`.** `src/fused_linear_attention_kernel/cuda/gla.cu` exports `extern "C"` launchers `launch_gla`, `launch_gla_bf16`, and `launch_gla_fp16` (same argument list: `q, k, g, v, out, B, H, T, DK, DV, stream`; the fp32 signature is unchanged). `kernel.py` validates all four tensors share one dtype and dispatches on `q.dtype`; PyTorch makes non-contiguous inputs contiguous and the current CUDA stream handle is passed to the launcher.
- **Multi-architecture fatbin.** The default build embeds cubins for `sm_80`, `sm_89`, and `sm_90` plus forward-compatible `compute_90` PTX (`-gencode arch=compute_XX,code=sm_XX` per arch, and `arch=compute_90,code=compute_90`). `LOCUS_GLA_CUDA_ARCHES` (comma-separated, e.g. `"80,89,90"`) overrides the list and takes precedence over the legacy single-architecture `LOCUS_GLA_CUDA_ARCH` (default `89`), which is still honored when `LOCUS_GLA_CUDA_ARCHES` is unset. Cache keys include the source bytes, full flags (including every `-gencode`), architecture list, host OS, and the full `nvcc --version` text; builds are cached under `<system temp>/locus_gla_build/<sha256>/`, never inside the repository. `cuobjdump` inspection of the built library is recorded in [results/nvcc_fatbin_report.json](results/nvcc_fatbin_report.json).
- **Import stays CPU-safe.** `import fused_linear_attention_kernel` never compiles or needs `nvcc`; the build happens on the first `gla_cuda(...)` call.

## Precision and tolerances

`gla_reference` validates inputs, promotes them to `float32`, runs the recurrence/readout in `float32`, and casts the per-step output back to the input dtype (round-to-nearest-even). `gla_loop` is the unvalidated baseline and executes in the storage dtype (a true low-precision eager loop). Tests and the benchmark cast the same seeded float32 inputs to the requested dtype before running either kernel or reference, so gate quantization is part of the input representation and both sides see identical values.

Observed max absolute errors on an NVIDIA GeForce RTX 4070 SUPER (torch 2.13.0+cu126, nvcc 13.3.73, default IEEE arithmetic; sweep over `DK, DV in {64, 128}`, `T in {1, 37, 257}`, `B = 2, H = 3`, two seeds per shape):

| storage dtype | kernel vs `gla_reference` (fp32 accumulator, dtype output) | kernel vs storage-dtype `gla_loop` | test tolerance (`atol = rtol`) |
|---|---|---|---|
| `float32` | `6.56e-7` | `6.56e-7` | `1e-4` |
| `bfloat16` | `1.95e-3` (about one bf16 ULP at the observed magnitudes) | `7.81e-3` | `1e-2` |
| `float16` | `9.77e-4` (about one fp16 ULP at the observed magnitudes) | `9.77e-4` | `1e-3` |

The bf16/fp16 differences from `gla_reference` are at output-rounding scale: the kernel and the reference both accumulate in fp32, differing only in fp32 reduction order before the final cast. Mixed-precision tests in `tests/test_kernel_gpu.py` assert both the per-dtype tolerance against `gla_reference` and agreement with the storage-dtype eager loop within the same tolerance. The benchmark config carries the same tolerances under `correctness.tolerances`.

## Verification reports

Committed structured reports (no raw build logs, no local paths; each carries a `code_pin` of repo-relative POSIX SHA-256 hashes):

- [results/ptxas_register_report.json](results/ptxas_register_report.json) — `nvcc 13.3.73` cubin compile for `sm_89` with `-O3 -std=c++17 --ptxas-options=-v` (no `--use_fast_math`), 12 kernel entries. All 12 report **0 spill stores, 0 spill loads, 0 stack frame bytes** (`all_zero_spill: true`). Registers per thread and static shared memory:

  | variant | registers/thread | static smem (bytes) | spill stores / loads (bytes) |
  |---|---:|---:|---:|
  | `fp32_DK64_DV64`, `fp32_DK64_DV128` | 96 | 768 | 0 / 0 |
  | `fp32_DK128_DV64`, `fp32_DK128_DV128` | 168 | 1536 | 0 / 0 |
  | `bf16_DK64_DV64`, `bf16_DK64_DV128` | 96 | 768 | 0 / 0 |
  | `bf16_DK128_DV64`, `bf16_DK128_DV128` | 165 | 1536 | 0 / 0 |
  | `fp16_DK64_DV64`, `fp16_DK64_DV128` | 96 | 768 | 0 / 0 |
  | `fp16_DK128_DV64`, `fp16_DK128_DV128` | 165 | 1536 | 0 / 0 |

- [results/sanitizer_report.json](results/sanitizer_report.json) — `compute-sanitizer 2026.2.1.0` on the GPU with a worker covering fp32 64x64 (`T=17`), fp32 128x128 (`T=9`), bf16, fp16, and a non-contiguous bf16 slice: `memcheck` exit 0 / 0 errors; `racecheck` exit 0 / 0 hazards (0 errors, 0 warnings); `initcheck` exit 0 / 0 errors. All three tools passed.
- [results/nvcc_fatbin_report.json](results/nvcc_fatbin_report.json) — `cuobjdump --list-elf` / `--list-ptx` of the default build: requested `["sm_80", "sm_89", "sm_90"]`, embedded ELF targets `["sm_80", "sm_89", "sm_90"]` (6 ELF files, two per architecture), PTX target `compute_90` embedded (`ptx_embedded: true`), `cuobjdump_verified: true`. `device_tested` / `executed_and_benchmarked_on` is `sm_89 (NVIDIA GeForce RTX 4070 SUPER)` — the verification run executed there and that GPU is the benchmark host; the `sm_80` and `sm_90` cubins are structurally verified with `cuobjdump` only and were not run on A100/H100 hardware.
- [results/ncu_memory_traffic.json](results/ncu_memory_traffic.json) — `status: "unavailable"`, `reason_code: "nvidia_counter_permission"`: Nsight Compute reported `ERR_NVGPUCTRPERM` (GPU performance counters are not accessible to this user on this host). No measured DRAM byte counts are claimed; `analytic_state_hbm_bytes` in the benchmark remains an analytic formula, not a hardware counter. `ncu_check.py` implements the measurement (profiler-window capture of `dram__bytes_read.sum`, `dram__bytes_write.sum`, `launch__registers_per_thread` for fused vs eager) and emits the unavailable record when counter access is denied; re-run it on a host with counter permissions to populate measured traffic.

Regenerate reports after changing the kernel or tooling (commands in [Reproduce](#reproduce)). The sanitizer worker is also available as an opt-in pytest test via `LOCUS_RUN_SANITIZER_TESTS=1`.

## Why it is faster

Three points are quantified by the benchmark rather than assumed.

- **Launch and dispatch count.** A straightforward PyTorch step over slices issues roughly 6–9 tensor ops (slicing, gate multiply, outer product, add, matmul, append/stack), so a `T = 2048` call dispatches on the order of `10^4` kernels from Python. The fused kernel performs one launch per call regardless of `T`; all `T` steps execute inside the same block.
- **Eliminated state traffic.** If `S_t` is materialized in global memory each step, every step reads and writes `B * H * DK * DV * element_size` bytes of state: `2 * B * H * T * DK * DV * element_size` bytes per call (`element_size` = 4 for float32, 2 for bfloat16/float16). For `H = 8`, `DK = DV = 64`, that is 64 MiB at `(B, T) = (1, 128)` and 8 GiB at `(16, 2048)` of state read+write traffic in float32 (half in bf16/fp16). The register-resident kernel moves 0 state bytes; its per-step global traffic is only reading `q_t, k_t, g_t, v_t` and writing `o_t`: `B * H * T * (3 * DK + 2 * DV) * element_size` bytes. The benchmark records this analytic traffic in `analytic_state_hbm_bytes` (0 for `cuda_fused`, the same nonzero formula for `eager_torch`, `torch_compile`, and `cuda_graph`) and, separately, the measured PyTorch allocator delta `new_pytorch_allocated_bytes` around one call (`max_memory_allocated` after `reset_peak_memory_stats`, not a physical VRAM measurement).
- **Launch-controlled CUDA Graph baseline.** `cuda_graph` captures the eager loop once per shape with static input/output buffers and replays it with `graph.replay()`, removing per-step Python and kernel-launch overhead without Triton; because both `cuda_fused` and `cuda_graph` avoid per-step launch overhead, comparing them isolates the benefit of register-resident state (no per-step global read/write of `S_t`), which the graph baseline still pays every step. Speedups against it are reported as `speedup_vs_cuda_graph`.
- **What is not claimed.** The kernel recomputes the readout FLOPs of the recurrence (`2 * DK * DV` FMAs per head-step) but does not use tensor cores or chunked matrix products; its advantage is memory placement and kernel count, not peak arithmetic throughput.

## Benchmark protocol

`python -m fused_linear_attention_kernel.benchmark --config <yaml>` compares four engines on identical seeded inputs, separately for each configured dtype:

| Engine | Implementation |
|---|---|
| `eager_torch` | `gla_loop`: PyTorch timestep loop over `T` in the storage dtype (same math as the reference, no validation) |
| `torch_compile` | The same loop with `torch.compile` applied to the per-step update and readout (default Inductor backend). The loop over `T` stays in Python because tracing the whole loop unrolls the graph once per `T`. The per-step slices carry `T`-dependent strides, so TorchDynamo compiles one specialization per `(dtype, B, H, T)` cell; the Dynamo recompile limit is raised to 64 so every cell is genuinely compiled rather than falling back to eager. Requires Triton for CUDA codegen (tested with `triton-windows 3.9.0` in an isolated venv; the global environment has no Triton). If Triton is missing or compilation raises, the engine is recorded as `unavailable` with a sanitized reason and the run continues. |
| `cuda_graph` | Launch-controlled baseline: static input buffers (`q_s, k_s, g_s, v_s`) and static output buffer (`out_s`), the eager loop writing into `out_s` slices in place, 3 warmup runs on a side stream, then `torch.cuda.CUDAGraph` capture once per shape and dtype. Timed calls are `graph.replay()`. Capture failure marks the engine `unavailable` with the reason. |
| `cuda_fused` | `gla_cuda`: the register-resident CUDA kernel (fp32/bf16/fp16) |

Dtypes: `config.dtypes` (default `[float32, bfloat16]`; `float16` is supported by the kernel, tests, and tolerance table). For each dtype the full grid runs on the same seeded float32 inputs cast to that dtype. The reference for correctness is `gla_reference` in that dtype (fp32 accumulator, output cast to storage dtype); tolerances are per dtype in `correctness.tolerances` (`float32` `1e-4`, `bfloat16` `1e-2`, `float16` `1e-3`). Speedups are computed within the same dtype, timing mode, and shape.

Two timing modes are reported separately, never combined:

- `device_resident`: inputs are created once on the GPU; each trial wraps one call in `torch.cuda.Event(enable_timing=True)` start/end events and synchronizes the end event. For `cuda_graph` the call is `graph.replay()` on the current stream, writing into the static output buffer.
- `end_to_end_h2d_d2h`: each trial takes CPU tensors, copies them H2D, runs the engine, copies the output D2H, and synchronizes; latency is `time.perf_counter()` wall time for the full round trip. For `cuda_graph`, CPU inputs are copied with blocking `copy_(..., non_blocking=False)` into the static GPU buffers, the graph is replayed, and `out_s` is copied into a preallocated CPU output buffer before `torch.cuda.synchronize()`.

Each engine and shape records `warmup` untimed calls and its configured number of timed calls. `configs/full.yaml` uses 5 warmup calls and explicit per-engine trial counts: `eager_torch: 15`, `torch_compile: 15`, `cuda_graph: 30`, `cuda_fused: 50` (the slower Python-level engines get fewer timed trials while the fused kernel gets more; the resolved counts are recorded per CSV row, in `benchmark_summary.json`, and in `manifest.json`). `configs/smoke.yaml` uses `B in {1, 4}`, `T in {64, 256}`, 3 warmup and 5 trials for every engine. `benchmark_trials.csv` holds every raw trial and `benchmark_summary.csv` / `benchmark_summary.json` hold the per-cell `dtype`, `method`, shape, `trials`, `warmup`, median, quartiles, IQR, mean, tokens/s, and speedups: `speedup_vs_eager`, `speedup_vs_torch_compile`, and `speedup_vs_cuda_graph` (reference median / method median within the same dtype/mode/shape, `> 1` = faster). `manifest.json` records the GPU, driver, CUDA runtime, `nvcc`, torch, Triton version (or `null`), compiled architecture list, device architecture, Python, OS, CPU, git commit/dirty flag, command, config, per-engine status/detail (sanitized to strip local paths), and a `code_pin` of SHA-256 hashes for the benchmark code, CUDA source, and config file (repo-relative POSIX paths only). CSV, JSON, and figure files are written atomically via a sibling temp file and `os.replace`.

Figures: `latency_vs_T.png` has one row per `(dtype, timing mode)` and one column per `B`/shape group (median line, IQR error bars); `speedup_summary.png` is a grid of panels per `(dtype, timing mode)` showing `cuda_fused` speedups over eagers/CUDA Graph/`torch.compile`, with legend series limited to the references actually present in the run.

## Results

Hardware: NVIDIA GeForce RTX 4070 SUPER (`sm_89`), torch `2.13.0+cu126`, `nvcc` 13.3.73, Triton `3.9.0` (`venv` with `triton-windows`). Timed trials per cell follow `configs/full.yaml` `trials_per_engine` (30 for CUDA Graph, 50 for fused CUDA, 15 for eager/compile — exact per-cell counts in `results/benchmark_summary.csv`). All `cuda_fused` and `cuda_graph` cells pass `allclose` (`cuda_fused` worst abs error `3.91e-03` across cells). Speedup ratios are computed within identical dtype, timing mode and shape. `torch.compile` uses per-step Inductor compilation while the loop over `T` remains in Python (granularity `per_step`), so it still launches `T` kernels per call; comparing `cuda_fused` against it measures end-call latency of the fused kernel versus the per-step Inductor loop, not a chunked parallel-prefill kernel. Per-dtype worst absolute error across all benchmark cells: `bfloat16` `3.91e-03`, `float32` `5.96e-07` (all within dtype tolerances).

#### `bfloat16` — `device_resident`

| B | T | Eager ms | torch.compile ms | CUDA Graph ms | Fused CUDA ms [IQR] | vs. Graph | vs. compile |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 22.824 | 25.577 | 1.232 | 0.171 [0.003] | 7.20× | 149.60× |
| 1 | 512 | 94.094 | 113.445 | 6.160 | 0.316 [0.003] | 19.47× | 358.53× |
| 1 | 2048 | 357.235 | 423.461 | 13.215 | 1.097 [0.028] | 12.04× | 385.94× |
| 4 | 128 | 21.777 | 25.237 | 1.482 | 0.171 [0.002] | 8.67× | 147.58× |
| 4 | 512 | 119.344 | 102.002 | 3.896 | 0.316 [0.002] | 12.31× | 322.37× |
| 4 | 2048 | 352.897 | 411.315 | 15.726 | 1.091 [0.010] | 14.42× | 377.18× |
| 16 | 128 | 21.925 | 29.122 | 2.436 | 0.154 [0.004] | 15.86× | 189.59× |
| 16 | 512 | 87.676 | 101.040 | 6.712 | 0.349 [0.007] | 19.22× | 289.36× |
| 16 | 2048 | 381.492 | 409.894 | 22.659 | 1.869 [0.007] | 12.12× | 219.34× |

#### `bfloat16` — `end_to_end_h2d_d2h`

| B | T | Eager ms | torch.compile ms | CUDA Graph ms | Fused CUDA ms [IQR] | vs. Graph | vs. compile |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 22.172 | 25.798 | 1.471 | 0.415 [0.022] | 3.54× | 62.09× |
| 1 | 512 | 87.640 | 100.129 | 3.866 | 0.839 [0.020] | 4.61× | 119.33× |
| 1 | 2048 | 416.994 | 474.581 | 15.200 | 2.415 [0.383] | 6.29× | 196.48× |
| 4 | 128 | 22.196 | 26.297 | 1.959 | 0.679 [0.011] | 2.88× | 38.72× |
| 4 | 512 | 101.718 | 107.527 | 5.344 | 1.567 [0.043] | 3.41× | 68.60× |
| 4 | 2048 | 371.138 | 439.160 | 20.003 | 5.284 [0.435] | 3.79× | 83.11× |
| 16 | 128 | 23.611 | 28.932 | 3.053 | 1.515 [0.121] | 2.01× | 19.10× |
| 16 | 512 | 99.659 | 106.816 | 11.446 | 5.429 [0.481] | 2.11× | 19.67× |
| 16 | 2048 | 474.040 | 464.433 | 38.298 | 21.282 [5.639] | 1.80× | 21.82× |

#### `float32` — `device_resident`

| B | T | Eager ms | torch.compile ms | CUDA Graph ms | Fused CUDA ms [IQR] | vs. Graph | vs. compile |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 21.626 | 25.245 | 0.751 | 0.135 [0.045] | 5.58× | 187.48× |
| 1 | 512 | 86.459 | 104.677 | 3.071 | 0.322 [0.022] | 9.52× | 324.60× |
| 1 | 2048 | 350.380 | 430.171 | 12.888 | 1.100 [0.016] | 11.71× | 390.96× |
| 4 | 128 | 21.530 | 25.244 | 1.126 | 0.155 [0.003] | 7.28× | 163.26× |
| 4 | 512 | 98.084 | 100.431 | 4.210 | 0.318 [0.003] | 13.22× | 315.36× |
| 4 | 2048 | 393.837 | 424.348 | 14.821 | 1.757 [0.027] | 8.43× | 241.49× |
| 16 | 128 | 24.061 | 25.336 | 2.041 | 0.149 [0.003] | 13.65× | 169.50× |
| 16 | 512 | 106.153 | 111.053 | 7.294 | 0.524 [0.005] | 13.91× | 211.82× |
| 16 | 2048 | 373.603 | 409.217 | 26.606 | 1.928 [0.038] | 13.80× | 212.24× |

#### `float32` — `end_to_end_h2d_d2h`

| B | T | Eager ms | torch.compile ms | CUDA Graph ms | Fused CUDA ms [IQR] | vs. Graph | vs. compile |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 22.012 | 38.488 | 1.034 | 0.486 [0.028] | 2.13× | 79.25× |
| 1 | 512 | 118.392 | 101.570 | 3.984 | 1.293 [0.210] | 3.08× | 78.56× |
| 1 | 2048 | 376.632 | 427.081 | 15.367 | 3.365 [0.735] | 4.57× | 126.92× |
| 4 | 128 | 22.757 | 26.220 | 1.915 | 0.993 [0.019] | 1.93× | 26.40× |
| 4 | 512 | 101.994 | 114.582 | 6.637 | 2.579 [0.351] | 2.57× | 44.43× |
| 4 | 2048 | 391.612 | 436.841 | 22.467 | 11.200 [2.280] | 2.01× | 39.00× |
| 16 | 128 | 26.332 | 33.075 | 4.165 | 2.304 [0.306] | 1.81× | 14.36× |
| 16 | 512 | 95.681 | 110.346 | 14.643 | 8.693 [0.886] | 1.68× | 12.69× |
| 16 | 2048 | 385.637 | 480.907 | 63.548 | 34.326 [6.531] | 1.85× | 14.01× |

![latency_vs_T.png](results/latency_vs_T.png)

![speedup_summary.png](results/speedup_summary.png)

Raw files: `results/benchmark_summary.csv`, `results/benchmark_summary.json`, `results/benchmark_trials.csv` (all raw trials), and `results/manifest.json` (with `code_pin` and Triton status).

The fp32-only benchmark files committed before the mixed-precision and multi-architecture changes were removed because the `code_pin` of `benchmark.py`, `kernel.py`, and `gla.cu` no longer matched. The full matched run for the current code regenerates `results/benchmark_summary.csv`, `results/benchmark_summary.json`, `results/benchmark_trials.csv`, `results/manifest.json`, `results/latency_vs_T.png`, and `results/speedup_summary.png` with the protocol above (RTX 4070 SUPER, `sm_89`, `float32` and `bfloat16`; the full command is in [Reproduce](#reproduce)). The committed verification reports listed under "Verification reports" are separate from the benchmark outputs and remain valid against the current `gla.cu` and `kernel.py` pins.

## Correctness

- `tests/test_reference.py` checks the PyTorch reference on CPU against closed-form identities (`g = 0` residual, `g = 1` running sum, one-hot query row selection, first step, `T = 0`), a literal scalar-index loop, linearity in `q`, non-contiguous inputs, and exception cases. It also verifies that the bf16/fp16 reference equals the fp32-accumulated result cast to the storage dtype, mixed-dtype inputs raise `ValueError`, and seeded inputs match across dtypes.
- `tests/test_kernel_gpu.py` (59 tests, all skipped when `torch.cuda.is_available()` is false) covers fp32 parity over `DK, DV in {64, 128}` and `T in {1, 7, 128, 513}`, non-power-of-two `(B, H)`, non-contiguous slices, `T = 0` / `B = 0`, a non-default CUDA stream, linearity in `q`, the `g = 0` and `g = 1` identities, invalid inputs, and the `cuda_graph` baseline helper. Mixed-precision tests cover bf16 and fp16 parity over `DK, DV in {64, 128}` and `T in {1, 37, 257}`, non-contiguous slices, non-default streams, empty sequences/batches, dtype-mismatch `ValueError`s, and agreement with the storage-dtype eager loop. It also verifies the multi-architecture fatbin report and execution on the current device, plus an opt-in `compute-sanitizer` memcheck test (`LOCUS_RUN_SANITIZER_TESTS=1`). Tolerances: fp32 `atol = rtol = 1e-4`; bf16 `atol = rtol = 1e-2`; fp16 `atol = rtol = 1e-3`; measured errors are in "Precision and tolerances".
- `tests/test_wrapper_cpu.py` and `tests/test_benchmark_unit.py` are CPU-safe (40 tests across those two files and `test_reference.py`) and cover input validation before any CUDA build, mixed-precision/mixed-dtype validation, architecture-list parsing and flags, cache-key coverage of architectures/nvcc version, atomic writes (including cleanup on failure), statistics/speedup definitions, analytic traffic per dtype element size, method registration/order/labels, config merging/validation (dtypes, per-engine trial overrides), code-pin path hygiene, path sanitization, ptxas/`cuobjdump`/ncu CSV parsers, the CLI entry point, and cleanliness/consistency of the committed verification reports.
- Total: 99 tests collected; on a CPU-only machine 40 run and 59 GPU tests skip.

## Reproduce

```bash
cd memory_mechanisms/fused_linear_attention_kernel
python -m pip install -e .

# All tests (99 collected; GPU tests skip cleanly when CUDA is unavailable)
python -m pytest -q

# Opt-in sanitizer run under pytest (also available via sanitizer_check.py below)
LOCUS_RUN_SANITIZER_TESTS=1 python -m pytest -q tests/test_kernel_gpu.py -k sanitizer

# Structured verification reports (regenerate after kernel/tooling changes)
python -m fused_linear_attention_kernel.regcheck --output results/ptxas_register_report.json
python -m fused_linear_attention_kernel.fatbin_check --output results/nvcc_fatbin_report.json
python -m fused_linear_attention_kernel.sanitizer_check --output results/sanitizer_report.json
python -m fused_linear_attention_kernel.ncu_check --output results/ncu_memory_traffic.json

# Smoke benchmark (small grid, both dtypes; use a Python with Triton to include torch.compile)
python -m fused_linear_attention_kernel.benchmark --config configs/smoke.yaml --output results_smoke

# Full benchmark: 2 dtypes x 9 shapes x 4 engines x 2 timing modes
python -m fused_linear_attention_kernel.benchmark --config configs/full.yaml --output results
```

Requirements: a CUDA-capable GPU with driver support for CUDA 12+ and CUDA Graph capture, `nvcc` >= 12 (on Windows, an MSVC toolchain with `vcvars64.bat`; CUDA headers for bf16/fp16 come with the toolkit), `cuobjdump` and `compute-sanitizer` from the same toolkit for the verification reports, and the dependencies in `pyproject.toml` (`torch>=2.0`, `numpy>=1.24`, `matplotlib>=3.7`, `pyyaml>=6.0`). `torch.compile` additionally requires `triton` (tested with `triton-windows 3.9.0`). The CPU path needs none of the CUDA tooling; verification-report CLIs exit non-zero with a clear message if their tool is missing.

Outputs: `benchmark_summary.csv`, `benchmark_trials.csv`, `benchmark_summary.json`, `manifest.json`, `latency_vs_T.png`, `speedup_summary.png`, plus the four verification JSON reports above. The full run is dominated by the eager and `torch_compile` baselines at `T = 2048`; when Triton is available, `torch_compile` adds one compilation per `(dtype, B, H, T)` cell (about 18 compilations for the full grid), and `cuda_graph` adds one capture per shape and dtype. The full run takes several minutes on an RTX 4070 SUPER.

## Limitations

- **Sequential over `T` in one block.** Each block walks `t = 0..T-1` with two `__syncthreads()` per step, so per-block latency grows linearly with `T` and parallelism is only `B * H` blocks. For large `B * H` the kernel is occupancy- and sync-limited rather than bandwidth-limited; for training prefill, chunked parallel GLA formulations that turn the recurrence into matmuls are the appropriate tool. This kernel targets streaming/inference-style use and moderate `B * H`.
- **Fixed channel sizes; three storage dtypes; no tensor cores.** Only `DK, DV in {64, 128}` with fp32/bf16/fp16 storage are supported, and the arithmetic path is scalar FMA (no tensor cores). The fp32 accumulator state costs `DK` registers per thread: `ptxas` reports 96 registers/thread for `DK = 64` and 165–168 for `DK = 128` (all 12 variants spill 0 bytes on `sm_89`), so `DK = 128, DV = 128` (128 threads/block x 165–168 registers) is limited to about 3 blocks per SM on a 64K-register SM. Mixed-precision variants add load/store conversion instructions (and use slightly fewer registers than fp32 at `DK = 128`); they are not expected to be faster than fp32 on this compute-bound scalar path, only to accept lower-precision storage.
- **Multi-architecture fatbin verified structurally, executed on `sm_89` only.** Default cubins cover `sm_80`, `sm_89`, and `sm_90` plus `compute_90` PTX, verified with `cuobjdump` (see [results/nvcc_fatbin_report.json](results/nvcc_fatbin_report.json)); runtime tests and benchmarks ran on the RTX 4070 SUPER (`sm_89`). The `sm_80` and `sm_90` cubins were not executed on A100/H100 hardware, and `ptxas` register/spill statistics were collected for `sm_89` only. Older architectures need `LOCUS_GLA_CUDA_ARCHES` (or legacy `LOCUS_GLA_CUDA_ARCH`) set before the first launch. Only the forward recurrence is implemented, with no backward pass.
- **No measured hardware-counter data.** Nsight Compute could not access GPU performance counters on this host (`ERR_NVGPUCTRPERM`), so measured DRAM traffic is not available; [results/ncu_memory_traffic.json](results/ncu_memory_traffic.json) records the permission block rather than invented numbers, and the benchmark's state-traffic figure is analytic, not a hardware counter.
- **Sanitizer coverage.** `compute-sanitizer` memcheck, racecheck, and initcheck passed with zero errors/hazards on five deliberately small deterministic cases (fp32 64x64 and 128x128, bf16, fp16, non-contiguous bf16). This is strong evidence of memory/race safety but is not an exhaustive sweep of every `(B, H, T, DK, DV, dtype)` combination.
- **Baseline availability and semantics.** `torch.compile` requires Triton for CUDA code generation; without it the engine is reported as `unavailable` and no compile rows/bars are produced. With Triton, the baseline is a per-step compiled loop (one specialization per `(dtype, B, H, T)` cell, compiled before timing); it keeps the `T` Python loop and per-step dispatch, so it is launch-bound like eager PyTorch rather than a chunked/parallel GLA implementation. `cuda_graph` requires CUDA Graph capture support and static buffers; if capture fails, it is reported as `unavailable` with the error and the remaining engines still run. The graph baseline removes per-step launch overhead but still executes the eager loop's many small kernels and per-step global state read/write, which is why `cuda_fused` vs. `cuda_graph` isolates the register-residency benefit. Eager timings at small shapes are dominated by Python/ATen dispatch, and the fused path also carries a fixed launch and Python-wrapper floor, so speedups are protocol-specific call-latency comparisons rather than pure GPU-FLOP ratios.
- **Synthetic inputs.** Inputs are seeded random tensors (`q, k` scaled by `DK ** -0.5`, `g = sigmoid(randn)`, `v ~ N(0, 1)`); no trained model is involved. The full benchmark's `bfloat16` rows use the same seeded float32 draws cast to bf16.

## 中文摘要

本工作实现门控线性注意力（GLA）递推的单核 CUDA 前向：每个 `(batch, head)` 对应一个 block，`DV` 个线程各持有整列状态 `s[DK]` 并常驻 float32 寄存器，状态不落全局内存，读出为线程内点积、无需跨线程规约；共享内存仅用于每步协作加载并广播转为 float 的 `q_t, k_t, g_t`。核函数模板 `gla_kernel<T, DK, DV>` 支持 `float32`、`bfloat16`、`float16` 三种存储类型（共享内存与状态始终为 fp32，仅加载/存储做类型转换，输出按最近偶数舍入回存储类型），通过独立 `.cu` 编译的动态库导出 `launch_gla`、`launch_gla_bf16`、`launch_gla_fp16`，经 `ctypes` 在调用方当前 CUDA 流上启动；默认构建包含 `sm_80`、`sm_89`、`sm_90` 三个 cubin 与 `compute_90` PTX 的多架构 fatbin（可用 `LOCUS_GLA_CUDA_ARCHES` 覆盖，兼容旧的单架构 `LOCUS_GLA_CUDA_ARCH`），构建产物按源码、编译参数（含全部架构与 nvcc 版本）哈希缓存在系统临时目录；无 GPU 或无 `nvcc` 时包可正常导入。精度方面，`gla_reference` 始终以 float32 累加状态与读出并把输出转回输入存储类型；在 RTX 4070 SUPER 上对 `DK, DV ∈ {64, 128}`、`T ∈ {1, 37, 257}` 实测相对参考的最大绝对误差为 fp32 `6.56e-7`、bf16 `1.95e-3`、fp16 `9.77e-4`，测试容差分别取 `1e-4`、`1e-2`、`1e-3`，并验证 bf16/fp16 输入与非连续切片、非默认流、空序列/空 batch 以及混合类型报错。工程验证已提交结构化报告：`ptxas -v`（`sm_89`，12 个模板实例）显示全部 0 字节 spill（`DK=64` 为 96 寄存器、768 B 静态共享内存；`DK=128` fp32 为 168 寄存器、bf16/fp16 为 165 寄存器、1536 B 共享内存）；`compute-sanitizer` 的 memcheck、racecheck、initcheck 均为 0 错误/0 竞争冒险；`cuobjdump` 确认 fatbin 内嵌 `sm_80/sm_89/sm_90` cubin 与 `compute_90` PTX，实际执行与基准测试在 `sm_89`（RTX 4070 SUPER）上完成，其余架构仅做结构验证；Nsight Compute 因本机 `ERR_NVGPUCTRPERM` 无硬件计数器权限，已在报告中如实记录为不可用，未编造 DRAM 实测数据。基准对 `float32` 与 `bfloat16` 两种存储类型分别运行完整网格（`eager_torch`、`torch.compile`、`cuda_graph`、`cuda_fused` 四个引擎；`torch.compile` 在装有 Triton 的环境中按每步粒度实际编译并计时，否则如实标记为不可用），两种计时模式 `device_resident` 与 `end_to_end_h2d_d2h` 分别报告，速度比在同一存储类型、计时模式与形状内计算；完整基准结果由匹配当前代码的基准运行写入 `results/`，此前仅 fp32 的旧计时常量已随代码更新移除，详见 Results 与 [RESULTS.md](../../RESULTS.md)。
