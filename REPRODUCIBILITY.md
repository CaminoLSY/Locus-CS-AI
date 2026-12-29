# Reproducibility

How to recreate every number and figure in Locus. Full result tables are in [RESULTS.md](RESULTS.md); each study's `results/` folder holds the committed raw CSV/JSON files, figures, and a `manifest.json` recording the command, seed, package versions, and git commit at run time (the fused CUDA kernel study additionally commits structured verification reports: `ptxas_register_report.json`, `sanitizer_report.json`, `nvcc_fatbin_report.json`, and `ncu_memory_traffic.json`).

## Environment

- Python >= 3.10. CI runs Python 3.12 on `ubuntu-latest` with `ruff==0.16.4` and `pytest==9.1.1`; the committed full probe and diagnostic runs used Python 3.14.6 on Windows 11 (torch 2.13.0+cu126; transformers 5.15.1 for the pretrained-model study) and execute on CPU. The fused CUDA kernel study is tested on CPU and benchmarked on an NVIDIA GeForce RTX 4070 SUPER (`sm_89`, driver 617.42, CUDA runtime 12.6, torch 2.13.0+cu126, nvcc 13.3.73, compute-sanitizer 2026.2.1.0, Nsight Compute 2026.2.1.0). `torch.compile`'s Inductor baseline additionally needs Triton for CUDA codegen; it was exercised with `triton-windows 3.9.0` in an isolated Python venv (the default environment has no Triton, in which case the engine is recorded as `unavailable` and the remaining three engines still run).
- Each study is a self-contained package in its own directory; install all three from the repository root:

```bash
for p in $(find . -name pyproject.toml -not -path './.git/*' | sort); do
  python -m pip install -e "$(dirname "$p")"
done
```

- CI runs `ruff check .` and `pytest -q <study-dir>` separately for each study (6 tests in `controlled_memory_probes`, 4 in `logit_lens_and_attention_diagnostics`; in `fused_linear_attention_kernel`, 99 tests are collected: 40 CPU-safe tests always run and 59 GPU tests skip when CUDA is unavailable, including one opt-in `compute-sanitizer` test gated on `LOCUS_RUN_SANITIZER_TESTS=1`). `.github/workflows/cross-platform.yml` repeats lint and the CPU test suites on `ubuntu-latest`, `windows-latest`, and `macos-latest` weekly and on manual dispatch. Figures are rendered with the non-interactive `Agg` backend.

## 1. Controlled memory probes

Directory: `memory_mechanisms/controlled_memory_probes/`

```bash
cd memory_mechanisms/controlled_memory_probes
python -m pip install -e .

# Fast CPU smoke test (synthetic config, a few seconds)
python -m controlled_memory_probes.cli --config configs/smoke.yaml --output results_smoke

# Full run: main grid + d/K scaling + overwrite-rate sweep (about 12 minutes on CPU)
python -m controlled_memory_probes.cli --config configs/full.yaml --output results
```

- **Seeds and grids** (`configs/full.yaml`): main comparison `seeds: [0, 1, 2]`, `K=8`, `d=32`, `p_conflict=0.5`, 200 steps; scaling `seeds: [0, 1, 2]`, 100 steps, `d ∈ {16, 32, 64}`, `K ∈ {4, 8, 16}`; overwrite sweep `seeds: [0, 1, 2]`, 200 steps, `p_conflict ∈ {0, 0.125, 0.25, 0.375, 0.5}`.
- **Outputs**: `results/main_results.csv`, `main_summary.csv`, `conflict_results.csv`, `conflict_summary.csv`, `scaling_results.csv`, `scaling_summary.csv`, `summary.json`, `manifest.json`, and the figures `main_metrics.png`, `conflict_sweep.png`, `scaling_d.png`, `scaling_k.png`.
- **Notes**: synthetic task; all model initializations and batches are derived from the configured seeds. The committed full run is recorded in `results/manifest.json` (`date_utc`, Python/torch versions, config snapshot).

## 2. Logit-lens and attention diagnostics

Directory: `inference_interventions/logit_lens_and_attention_diagnostics/`

```bash
cd inference_interventions/logit_lens_and_attention_diagnostics
python -m pip install -e .

# Fast CPU smoke test (tiny random-weight GPT-2, a few seconds; no download)
python -m logit_lens_and_attention_diagnostics.cli --config configs/smoke.yaml --output results_smoke

# Full run: Qwen/Qwen2.5-0.5B-Instruct FP32 on CPU (about 4-5 minutes)
python -m logit_lens_and_attention_diagnostics.cli --config configs/full.yaml --output results
```

- **Model**: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), loaded through Transformers with `local_files_only: false` in `configs/full.yaml` (downloaded on first use or read from the local Hugging Face cache; model weights are not redistributed in this repository). For an offline cache, set `local_files_only: true` and `HF_HUB_OFFLINE=1`.
- **Prompts and grids**: `n_prompts: 32`, `n_updates: 4`, `n_neutral: 6`, `seed: 0`, `alphas: [0.0, 0.05, 0.1, 0.15, 0.25, 0.5, 0.75, 1.0]`; the steering hook uses layer `int(round(0.75 * (n_layers - 1))) = 17` (reported as layer 18).
- **Outputs**: `results/final_accuracy.csv`, `logit_lens_by_layer.csv` (includes `accuracy_lo` / `accuracy_hi` Wilson intervals), `attention_by_layer.csv` (includes `*_se` columns), `intervention_curve.csv` (includes `accuracy_lo`, `accuracy_hi`, `kl_se`), `manifest.json`, and the figures `logit_lens.png`, `attention_diagnostic.png`, `intervention.png`.
- **Notes**: greedy candidate-restricted scoring over 8 single-token color words; no sampling. The committed full run used CPU FP32 and is recorded in `results/manifest.json` (`n_layers: 24`, `intervention_layer: 17`, `n_prompts: 32`, torch/transformers versions).

## 3. Fused CUDA gated linear attention kernel

Directory: `memory_mechanisms/fused_linear_attention_kernel/`

```bash
cd memory_mechanisms/fused_linear_attention_kernel
python -m pip install -e .

# All tests: 99 collected (40 CPU-safe run everywhere, 59 GPU tests skip cleanly when CUDA is unavailable)
python -m pytest -q

# Optional: opt-in sanitizer test under pytest (same worker as sanitizer_check.py)
LOCUS_RUN_SANITIZER_TESTS=1 python -m pytest -q tests/test_kernel_gpu.py -k sanitizer

# Portable verification reports (committed under results/; regenerate after CUDA/tooling changes)
python -m fused_linear_attention_kernel.regcheck --output results/ptxas_register_report.json
python -m fused_linear_attention_kernel.fatbin_check --output results/nvcc_fatbin_report.json
python -m fused_linear_attention_kernel.sanitizer_check --output results/sanitizer_report.json
python -m fused_linear_attention_kernel.ncu_check --output results/ncu_memory_traffic.json

# Fast GPU smoke benchmark (small grid, both dtypes; use a Python with Triton to include torch.compile)
python -m fused_linear_attention_kernel.benchmark --config configs/smoke.yaml --output results_smoke

# Full benchmark: 2 dtypes x 9 shapes x 4 engines x 2 timing modes
python -m fused_linear_attention_kernel.benchmark --config configs/full.yaml --output results
```

- **Grids and dtypes** (`configs/full.yaml`): `H = 8`, `B ∈ {1, 4, 16}`, `T ∈ {128, 512, 2048}`, `DK = DV = 64`, `dtypes: [float32, bfloat16]`, engines `[eager_torch, torch_compile, cuda_graph, cuda_fused]`, 5 warmup calls and explicit per-engine timed trials (`eager_torch` 15, `torch_compile` 15, `cuda_graph` 30, `cuda_fused` 50; set via `timing.trials_per_engine`). `configs/smoke.yaml` uses `B ∈ {1, 4}`, `T ∈ {64, 256}`, `dtypes: [float32, bfloat16]`, 3 warmup and 5 trials. Correctness tolerances are per dtype (`correctness.tolerances`: `float32` `1e-4`, `bfloat16` `1e-2`, `float16` `1e-3`).
- **Mixed precision**: inputs/outputs may be `float32`, `bfloat16`, or `float16` (all four inputs must share one dtype). The CUDA kernel converts to fp32 on load and keeps shared memory and the register state in fp32, rounding outputs to the storage dtype; `gla_reference` also accumulates in fp32 and casts outputs, while `eager_torch`/`torch_compile`/`cuda_graph` run the loop in the storage dtype.
- **Timing modes and speedups**: `device_resident` (inputs pre-allocated on GPU, CUDA events around each call, end event synchronized) and `end_to_end_h2d_d2h` (CPU tensors copied H2D, computed, output copied D2H, synchronized `perf_counter` wall clock) are written as separate rows in `benchmark_summary.csv` / `benchmark_summary.json` and as separate raw trials in `benchmark_trials.csv`. Every row carries `dtype`, `trials`, and `warmup`; `speedup_vs_eager`, `speedup_vs_torch_compile`, and `speedup_vs_cuda_graph` are reference median / method median within the same dtype, timing mode, and shape.
- **Outputs**: benchmark run writes `benchmark_summary.csv`, `benchmark_trials.csv`, `benchmark_summary.json`, `manifest.json` (environment including `triton_version`, `gla_cuda_arches`, device `gla_cuda_arch`, config, command, per-engine status with sanitized details, `code_pin` SHA-256 of benchmark/CUDA/reference/config sources with repo-relative POSIX paths), and figures `latency_vs_T.png` (rows = dtype × timing mode) and `speedup_summary.png` (panels = dtype × timing mode). Committed verification reports are `results/ptxas_register_report.json`, `results/sanitizer_report.json`, `results/nvcc_fatbin_report.json`, and `results/ncu_memory_traffic.json`.
- **Notes**: the CUDA source is compiled on first use by `nvcc -O3 -std=c++17` into a content-addressed directory under the system temp dir (no binaries in the repository). The default build is a multi-architecture fatbin with `sm_80`, `sm_89`, `sm_90` cubins plus `compute_90` PTX; override the architecture list with `LOCUS_GLA_CUDA_ARCHES` (comma-separated, e.g. `"80,89,90"`) or the legacy single-arch `LOCUS_GLA_CUDA_ARCH`. Cache keys include source bytes, full flags/architecture list, OS, and `nvcc --version`. `torch.compile`'s Inductor backend needs Triton for CUDA code generation; without Triton the engine is recorded as unavailable and the remaining engines still run. With Triton (tested `triton-windows 3.9.0`), the per-step loop compiles one specialization per `(dtype, B, H, T)` cell, the Dynamo recompile limit is raised to 64 so every cell is genuinely compiled, and compilation is absorbed before timing. `cuda_graph` captures the eager loop with static input/output buffers (3 warmup runs on a side stream, then `torch.cuda.CUDAGraph` capture) and replays it; it needs no Triton, fails gracefully to `unavailable` if capture is unsupported, and — because it removes per-step launch overhead but keeps per-step global state reads/writes — serves as the launch-controlled baseline for `speedup_vs_cuda_graph`. `analytic_state_hbm_bytes` is an analytic byte count (`2 * B * H * T * DK * DV * element_size` for the per-step global-state baselines, 0 for `cuda_fused`; `element_size` 4 for fp32, 2 for bf16/fp16) and `new_pytorch_allocated_bytes` is a PyTorch allocator statistic, not a physical VRAM measurement. `ncu_check.py` records measured DRAM traffic when Nsight Compute counters are accessible and otherwise writes an honest `status: "unavailable"` report (on the verification host: `ERR_NVGPUCTRPERM`).

## 4. Continual memory retention and sequential learning

```bash
python -m pip install -e memory_mechanisms/continual_memory_retention
cd memory_mechanisms/continual_memory_retention

# Fast CPU smoke test (tiny dimensions/steps; a few seconds)
python -m continual_memory_retention.cli --config configs/smoke.yaml --output results_smoke

# Full accuracy run: CUDA if available (automatic CPU fallback), writes results/ + manifest.json
python -m continual_memory_retention.cli --config configs/full.yaml --output results

python -m pytest -q
```

- **Seeds and evaluation**: seeds `[0, 1, 2]`; parameters, outputs and `code_pin` are recorded in `results/manifest.json` and the [study README](memory_mechanisms/continual_memory_retention/README.md).

## Verification

```bash
# repository-wide lint and per-study tests
ruff check .
(cd memory_mechanisms/controlled_memory_probes && pytest -q)
(cd inference_interventions/logit_lens_and_attention_diagnostics && pytest -q)
(cd memory_mechanisms/fused_linear_attention_kernel && pytest -q)
```

CI runs the same steps on every push (Python 3.12, CPU, where the kernel's GPU tests skip); `.github/workflows/cross-platform.yml` runs the CPU test suites on Ubuntu, Windows, and macOS weekly and on manual dispatch. Re-running a full command rewrites the tracked outputs in `results/`; compare `manifest.json` to see the exact run that produced the committed files.
