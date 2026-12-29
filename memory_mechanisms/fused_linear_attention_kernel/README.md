# Fused CUDA gated linear attention kernel

A single-kernel CUDA implementation of the gated linear attention (GLA) recurrence with the per-thread state column held in registers, a pure PyTorch reference, and a benchmark comparing it with eager PyTorch, `torch.compile`, and a CUDA Graph replay baseline.

## Overview

For batch `B`, heads `H`, sequence length `T`, key channels `DK`, and value channels `DV`, the state `S_t` is `(DK, DV)` per batch-head pair:

```text
S_0 = 0
S_t[d_k, d_v] = g_t[d_k] * S_{t-1}[d_k, d_v] + k_t[d_k] * v_t[d_v]     (g_t in (0, 1)^DK)
o_t[d_v]      = sum_{d_k} q_t[d_k] * S_t[d_k, d_v]
```

`q, k, g` are `(B, H, T, DK)` float32 tensors, `v` and the output are `(B, H, T, DV)`, and `g = sigmoid(...)` is computed outside the kernel. `DK, DV in {64, 128}`; `B` and `H` are unrestricted.

![CUDA kernel pipeline](../../assets/cuda-kernel-pipeline.svg)
*Kernel pipeline: PyTorch GPU tensors -> ctypes launcher `launch_gla` -> one CUDA block per `(batch, head)` with `DV` threads, a register-resident state column `s[DK]` per thread, and shared-memory broadcast of `q_t, k_t, g_t` -> output tensor on the caller's CUDA stream. The PyTorch reference covers CPU-only machines and CI.*

## Design

- **One block per `(b, h)` sequence, `DV` threads per block.** Thread `tid` owns value channel `d_v = tid` and keeps its entire state column `S[:, tid]` (`DK` floats) in registers for all `T` steps, initialized to zero. The state never touches global memory, and the readout `q_t . S[:, d_v]` is a local dot product with no cross-thread reduction.
- **Shared memory only broadcasts inputs.** At each step the block cooperatively loads `q_t`, `k_t`, `g_t` (`DK` floats each) into shared memory, then each thread reads its `v_t[tid]`, updates `s[i] = fmaf(k[i], v_local, g[i] * s[i])`, accumulates `acc = sum_i q[i] * s[i]`, and writes `out_t[tid]`. Two `__syncthreads()` per step protect the shared buffers.
- **Standalone shared library via `ctypes`.** `src/fused_linear_attention_kernel/cuda/gla.cu` exports `extern "C" int launch_gla(q, k, g, v, out, B, H, T, DK, DV, stream)`, compiled with `nvcc -O3 -std=c++17 -shared -gencode arch=compute_89,code=sm_89` plus `compute_89` PTX (no `--use_fast_math`, no PyTorch C++ extension). The binary is cached under `<system temp>/locus_gla_build/<sha256(source + flags + nvcc version)>/`, never inside the repository. PyTorch's current stream handle is passed to the launcher, so ordering with surrounding PyTorch work is preserved. Set `LOCUS_GLA_CUDA_ARCH` (default `89`) to compile for another architecture.
- **Import stays CPU-safe.** `import fused_linear_attention_kernel` never compiles or needs `nvcc`; the build happens on the first `gla_cuda(...)` call.

## Why it is faster

Three points are quantified by the benchmark rather than assumed.

- **Launch and dispatch count.** A straightforward PyTorch step over slices issues roughly 6–9 tensor ops (slicing, gate multiply, outer product, add, matmul, append/stack), so a `T = 2048` call dispatches on the order of `10^4` kernels from Python. The fused kernel performs one launch per call regardless of `T`; all `T` steps execute inside the same block.
- **Eliminated state traffic.** If `S_t` is materialized in global memory each step, every step reads and writes `B * H * DK * DV * 4` bytes of state: `2 * B * H * T * DK * DV * 4` bytes per call. For `H = 8`, `DK = DV = 64`, that is 64 MiB at `(B, T) = (1, 128)`, 512 MiB at `(1, 2048)`, and 8 GiB at `(16, 2048)` of state read+write traffic. The register-resident kernel moves 0 state bytes; its per-step global traffic is only reading `q_t, k_t, g_t, v_t` and writing `o_t`: `B * H * T * (3 * DK + 2 * DV) * 4` bytes, i.e. 1280 bytes per head-step at `DK = DV = 64` (20 MiB for `(B, H, T) = (1, 8, 2048)`). The benchmark records this analytic traffic in `analytic_state_hbm_bytes` (0 for `cuda_fused`, the same nonzero formula for `eager_torch`, `torch_compile`, and `cuda_graph`) and, separately, the measured PyTorch allocator delta `new_pytorch_allocated_bytes` around one call (`max_memory_allocated` after `reset_peak_memory_stats`, not a physical VRAM measurement).
- **Launch-controlled CUDA Graph baseline.** `cuda_graph` captures the eager loop once per shape with static input/output buffers and replays it with `graph.replay()`, removing per-step Python and kernel-launch overhead without Triton; because both `cuda_fused` and `cuda_graph` avoid per-step launch overhead, comparing them isolates the benefit of register-resident state (no per-step global read/write of `S_t`), which the graph baseline still pays every step. Speedups against it are reported as `speedup_vs_cuda_graph`.
- **What is not claimed.** The kernel recomputes the readout FLOPs of the recurrence (`2 * DK * DV` FMAs per head-step) but does not use tensor cores or chunked matrix products; its advantage is memory placement and kernel count, not peak arithmetic throughput.

## Benchmark protocol

`python -m fused_linear_attention_kernel.benchmark --config <yaml>` compares four engines on identical seeded inputs:

| Engine | Implementation |
|---|---|
| `eager_torch` | `gla_loop`: PyTorch timestep loop over `T` (same math as the reference, no validation) |
| `torch_compile` | The same loop with `torch.compile` applied to the per-step update and readout (default Inductor backend). The loop over `T` stays in Python because tracing the whole loop unrolls the graph once per `T`. If Inductor or Triton is unavailable, or compilation raises, the engine is recorded as `unavailable` with the reason and the run continues. |
| `cuda_graph` | Launch-controlled baseline: static input buffers (`q_s, k_s, g_s, v_s`) and static output buffer (`out_s`), the eager loop writing into `out_s` slices in place, 3 warmup runs on a side stream, then `torch.cuda.CUDAGraph` capture once per shape. Timed calls are `graph.replay()`. Capture failure marks the engine `unavailable` with the reason. |
| `cuda_fused` | `gla_cuda`: the register-resident CUDA kernel |

Two timing modes are reported separately, never combined:

- `device_resident`: inputs are created once on the GPU; each trial wraps one call in `torch.cuda.Event(enable_timing=True)` start/end events and synchronizes the end event. For `cuda_graph` the call is `graph.replay()` on the current stream, writing into the static output buffer.
- `end_to_end_h2d_d2h`: each trial takes CPU tensors, copies them H2D, runs the engine, copies the output D2H, and synchronizes; latency is `time.perf_counter()` wall time for the full round trip. For `cuda_graph`, CPU inputs are copied with blocking `copy_(..., non_blocking=False)` into the static GPU buffers, the graph is replayed, and `out_s` is copied into a preallocated CPU output buffer before `torch.cuda.synchronize()`.

Each engine and shape records `warmup` untimed calls and `trials` timed calls; `benchmark_trials.csv` holds every raw trial and `benchmark_summary.csv` / `benchmark_summary.json` hold median, quartiles, IQR, mean, tokens/s, and speedups per timing mode: `speedup_vs_eager`, `speedup_vs_torch_compile`, and `speedup_vs_cuda_graph` (reference median / method median, `> 1` = faster). `manifest.json` records the GPU, driver, CUDA runtime, `nvcc`, torch, Python, OS, CPU, git commit, command, config, per-engine status, and a `code_pin` of SHA-256 hashes for the benchmark code, CUDA source, and config file (repo-relative POSIX paths only). CSV, JSON, and figure files are written atomically via a sibling temp file and `os.replace`.

Configs: `configs/full.yaml` (`H = 8`, `B in {1, 4, 16}`, `T in {128, 512, 2048}`, `DK = DV = 64`, 5 warmup, 30 trials) and `configs/smoke.yaml` (`B in {1, 4}`, `T in {64, 256}`, 3 warmup, 5 trials).

## Results

Hardware: NVIDIA GeForce RTX 4070 SUPER (12 GB), PyTorch 2.13.0+cu126, `nvcc` 13.3.73, 5 warmup + 30 timed trials per cell (raw trials in `results/benchmark_trials.csv`, manifest and `code_pin` in `results/manifest.json`). All `cuda_fused` and `cuda_graph` cells matched the PyTorch reference (`allclose=True` at `atol = rtol = 1e-4`); `cuda_fused` max abs error across all 18 cells was `2.98e-7–5.96e-7`. `torch.compile` recorded `unavailable` on this host because Inductor requires Triton for CUDA codegen (not installed here; see manifest for the recorded reason).

![Latency vs. sequence length](results/latency_vs_T.png)
*Latency vs. sequence length `T` for `B ∈ {1, 4, 16}` under both timing modes (median, IQR bands or error bars; `torch.compile` unavailable).*

![Speedup summary](results/speedup_summary.png)
*Speedup of `cuda_fused` relative to eager PyTorch and the launch-controlled CUDA Graph baseline across shapes and timing modes.*

### Device-resident (`device_resident`: CUDA events, pre-allocated GPU inputs)

| B | T | Eager PyTorch (ms) | CUDA Graph (ms) | Fused CUDA (ms, median [IQR]) | Fused vs. Graph | Fused vs. Eager |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 35.19 | 0.725 | 0.127 [0.003] | 5.69× | 276.2× |
| 1 | 512 | 123.55 | 2.887 | 0.317 [0.004] | 9.09× | 389.2× |
| 1 | 2048 | 507.65 | 12.103 | 1.117 [0.026] | 10.84× | 454.6× |
| 4 | 128 | 31.72 | 1.834 | 0.222 [0.020] | 8.27× | 143.1× |
| 4 | 512 | 111.89 | 3.468 | 0.339 [0.006] | 10.24× | 330.4× |
| 4 | 2048 | 471.50 | 14.839 | 1.748 [0.018] | 8.49× | 269.7× |
| 16 | 128 | 28.98 | 2.321 | 0.157 [0.012] | 14.77× | 184.3× |
| 16 | 512 | 123.05 | 6.831 | 0.528 [0.007] | 12.93× | 233.0× |
| 16 | 2048 | 463.45 | 25.998 | 1.982 [0.041] | 13.11× | 233.8× |

### End-to-end round trip (`end_to_end_h2d_d2h`: CPU → GPU → CPU wall clock)

| B | T | Eager PyTorch (ms) | CUDA Graph (ms) | Fused CUDA (ms, median [IQR]) | Fused vs. Graph | Fused vs. Eager |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 34.53 | 1.058 | 0.508 [0.031] | 2.08× | 68.0× |
| 1 | 512 | 126.05 | 3.723 | 1.308 [0.073] | 2.85× | 96.3× |
| 1 | 2048 | 459.84 | 14.378 | 4.128 [0.982] | 3.48× | 111.4× |
| 4 | 128 | 29.74 | 3.348 | 2.355 [0.127] | 1.42× | 12.6× |
| 4 | 512 | 124.74 | 5.936 | 2.583 [0.123] | 2.30× | 48.3× |
| 4 | 2048 | 477.14 | 22.712 | 9.372 [0.935] | 2.42× | 50.9× |
| 16 | 128 | 33.38 | 4.260 | 3.103 [0.315] | 1.37× | 10.8× |
| 16 | 512 | 125.04 | 14.464 | 8.299 [1.183] | 1.74× | 15.1× |
| 16 | 2048 | 510.44 | 56.834 | 35.213 [3.503] | 1.61× | 14.5× |

## Correctness

- `tests/test_reference.py` checks the PyTorch reference on CPU against closed-form identities (`g = 0` residual, `g = 1` running sum, one-hot query row selection, first step, `T = 0`), a literal scalar-index loop, linearity in `q`, non-contiguous inputs, and exception cases.
- `tests/test_kernel_gpu.py` (27 tests) runs when `torch.cuda.is_available()` and is skipped on CPU-only machines. It compares `gla_cuda` with `gla_reference` over `DK, DV in {64, 128}` and `T in {1, 7, 128, 513}` (`B = 2, H = 3`), non-power-of-two `(B, H)`, non-contiguous slices, `T = 0` / `B = 0`, a non-default CUDA stream, linearity in `q`, the `g = 0` and `g = 1` identities, and invalid inputs; it also captures the `cuda_graph` baseline helper at `B = 1, H = 2, T = 32, DK = DV = 64` and checks that replay and the end-to-end helper match the reference after updating the static buffers. Tolerance: `max_abs_err < 1e-4` and `torch.allclose(atol=1e-4, rtol=1e-4)`. Worst observed `gla_cuda` error on an RTX 4070 SUPER (torch 2.13.0+cu126, nvcc 13.3, default IEEE arithmetic) was `4.77e-7`; CUDA Graph replay matched the eager reference exactly (max error `0.0`).
- `tests/test_wrapper_cpu.py` and `tests/test_benchmark_unit.py` (22 tests total with `test_reference.py`) run without a GPU and cover input validation before any CUDA build, atomic writes (including cleanup on failure), statistics/speedup definitions, analytic traffic, `cuda_graph` method registration/order/labels, config merging, code-pin path hygiene, and the CLI entry point.

## Reproduce

```bash
cd memory_mechanisms/fused_linear_attention_kernel
python -m pip install -e .

# All tests: 22 CPU-safe tests always run; 27 GPU tests run with CUDA and skip otherwise
python -m pytest -q

# Smoke benchmark (small grid, about ten seconds after the first nvcc build)
python -m fused_linear_attention_kernel.benchmark --config configs/smoke.yaml --output results_smoke

# Full benchmark (9 shapes x 4 engines x 2 timing modes, 5 warmup + 30 trials each)
python -m fused_linear_attention_kernel.benchmark --config configs/full.yaml --output results
```

Requirements: a CUDA-capable GPU with driver support for CUDA 12+ and CUDA Graph capture, `nvcc` >= 12 (on Windows, an MSVC toolchain with `vcvars64.bat`), and the dependencies in `pyproject.toml` (`torch>=2.0`, `numpy>=1.24`, `matplotlib>=3.7`, `pyyaml>=6.0`). The CPU path needs none of the CUDA tooling. Outputs: `benchmark_summary.csv`, `benchmark_trials.csv`, `benchmark_summary.json`, `manifest.json`, `latency_vs_T.png`, and `speedup_summary.png`. The full run is dominated by the eager baselines at `T = 2048`; when Triton is available, `torch.compile` adds a one-time compilation per batch size, and `cuda_graph` adds one capture per shape.

## Limitations

- **Sequential over `T` in one block.** Each block walks `t = 0..T-1` with two `__syncthreads()` per step, so per-block latency grows linearly with `T` and parallelism is only `B * H` blocks. For large `B * H` the kernel is occupancy- and sync-limited rather than bandwidth-limited; for training prefill, chunked parallel GLA formulations that turn the recurrence into matmuls are the appropriate tool. This kernel targets streaming/inference-style use and moderate `B * H`.
- **Fixed channel sizes and dtype.** Only `DK, DV in {64, 128}` with float32 inputs are supported. `DK = 128, DV = 128` uses roughly 128 live state registers per thread, which limits occupancy.
- **Single timestamp of the toolchain.** The build defaults to an `sm_89` cubin plus `compute_89` PTX; older architectures need `LOCUS_GLA_CUDA_ARCH` set before the first launch. Only the forward recurrence is implemented, with no backward pass.
- **Baseline availability and semantics.** `torch.compile` requires Triton for CUDA code generation; without it the engine is reported as `unavailable` and no compile speedups or bars are produced. `cuda_graph` requires CUDA Graph capture support and static buffers; if capture fails, it is reported as `unavailable` with the error and the remaining engines still run. The graph baseline removes per-step launch overhead but still executes the eager loop's many small kernels and per-step global state read/write, which is why `cuda_fused` vs. `cuda_graph` isolates the register-residency benefit. Eager timings at small shapes are dominated by Python/ATen dispatch, and the fused path also carries a fixed launch and Python-wrapper floor, so speedups are protocol-specific call-latency comparisons, smallest for short sequences and small batches, rather than pure GPU-FLOP ratios.
- **Synthetic inputs.** Inputs are seeded random tensors (`q, k` scaled by `DK ** -0.5`, `g = sigmoid(randn)`, `v ~ N(0, 1)`); no trained model is involved.

## 中文摘要

本工作实现门控线性注意力（GLA）递推的单核 CUDA 前向：每个 `(batch, head)` 对应一个 block，`DV` 个线程各持有整列状态 `s[DK]` 并常驻寄存器，状态不落全局内存，读出为线程内点积、无需跨线程规约；共享内存仅用于每步协作加载并广播 `q_t, k_t, g_t`。独立 `.cu` 由 `nvcc -O3` 编译为动态库（默认 `sm_89` + PTX，不加 `--use_fast_math`），经 `ctypes` 在调用方当前 CUDA 流上启动，构建产物缓存在系统临时目录；无 GPU 或无 `nvcc` 时包可正常导入，PyTorch 参考实现用于 CPU 正确性测试与 CI。测试覆盖 `DK, DV ∈ {64, 128}`、`T ∈ {1, 7, 128, 513}`、非连续切片、非默认流、`q` 线性性与 `g=0`/`g=1` 恒等式，以及 `cuda_graph` 基线辅助函数的回放正确性，容差 `atol = rtol = 1e-4`（RTX 4070 SUPER 上实测核函数最大绝对误差 `4.77e-7`，CUDA Graph 回放误差为 0）。基准对比四个引擎：`eager_torch`、`torch_compile`、`cuda_graph` 与 `cuda_fused`；其中 `cuda_graph` 以静态缓冲区捕获 eager 循环并整图回放，去除逐步 Python 与启动开销但保留每步状态全局读写，因此 `cuda_fused` 相对 `cuda_graph` 的加速（`speedup_vs_cuda_graph`）单独衡量状态常驻寄存器的收益。两种计时分开报告：`device_resident`（输入常驻 GPU，CUDA 事件计时）与 `end_to_end_h2d_d2h`（CPU→GPU→CPU 往返加同步，`perf_counter` 计时），并区分解析的中间状态访存量 `2·B·H·T·DK·DV·4` 字节与实测的 `new_pytorch_allocated_bytes`。`torch.compile` 需 Triton，缺失时如实标记为不可用；RTX 4070 SUPER 实测（9 个形状全部对齐，最大误差 5.96e-7）：设备常驻下融合 CUDA 比 CUDA Graph 快 5.69–14.77×、比 eager 快 143.1–454.6×；含 H2D/D2H 往返下比 CUDA Graph 快 1.37–3.48×、比 eager 快 10.8–111.4×；torch.compile 因本机无 Triton 记为不可用。
