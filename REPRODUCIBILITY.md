# Reproducibility

How to recreate every number and figure in Locus. Full result tables are in [RESULTS.md](RESULTS.md); each study's `results/` folder holds the committed raw CSV/JSON files, figures, and a `manifest.json` recording the command, seed, package versions, and git commit at run time.

## Environment

- Python >= 3.10. CI runs Python 3.12 on `ubuntu-latest` with `ruff==0.16.4` and `pytest==9.1.1`; the committed full probe and diagnostic runs used Python 3.14.6 on Windows 11 (torch 2.13.0+cu126; transformers 5.15.1 for the pretrained-model study) and execute on CPU. The fused CUDA kernel study is tested on CPU and benchmarked on an NVIDIA GeForce RTX 4070 SUPER (`sm_89`, driver 617.42, CUDA runtime 12.6, torch 2.13.0+cu126, nvcc 13.3).
- Each study is a self-contained package in its own directory; install all three from the repository root:

```bash
for p in $(find . -name pyproject.toml -not -path './.git/*' | sort); do
  python -m pip install -e "$(dirname "$p")"
done
```

- CI runs `ruff check .` and `pytest -q <study-dir>` separately for each study (6 tests in `controlled_memory_probes`, 4 in `logit_lens_and_attention_diagnostics`; in `fused_linear_attention_kernel`, 22 CPU-safe tests always run and 27 GPU tests skip when CUDA is unavailable). `.github/workflows/cross-platform.yml` repeats lint and the CPU test suites on `ubuntu-latest`, `windows-latest`, and `macos-latest` weekly and on manual dispatch. Figures are rendered with the non-interactive `Agg` backend.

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

# All tests; the 27 GPU tests skip cleanly when CUDA is unavailable
python -m pytest -q

# Fast GPU smoke benchmark (small grid, about ten seconds after the first nvcc build)
python -m fused_linear_attention_kernel.benchmark --config configs/smoke.yaml --output results_smoke

# Full benchmark: 9 shapes x 4 engines x 2 timing modes (dominated by eager at T = 2048)
python -m fused_linear_attention_kernel.benchmark --config configs/full.yaml --output results
```

- **Grids** (`configs/full.yaml`): `H = 8`, `B ∈ {1, 4, 16}`, `T ∈ {128, 512, 2048}`, `DK = DV = 64`, engines `[eager_torch, torch_compile, cuda_graph, cuda_fused]`, 5 warmup calls and 30 timed trials per engine and timing mode; `configs/smoke.yaml` uses `B ∈ {1, 4}`, `T ∈ {64, 256}`, 3 warmup and 5 trials.
- **Timing modes**: `device_resident` (inputs pre-allocated on GPU, CUDA events around each call, end event synchronized) and `end_to_end_h2d_d2h` (CPU tensors copied H2D, computed, output copied D2H, synchronized `perf_counter` wall clock) are written as separate rows in `benchmark_summary.csv` / `benchmark_summary.json` and as separate raw trials in `benchmark_trials.csv`. Summary rows include `speedup_vs_eager`, `speedup_vs_torch_compile`, and `speedup_vs_cuda_graph`.
- **Outputs**: `benchmark_summary.csv`, `benchmark_trials.csv`, `benchmark_summary.json`, `manifest.json` (environment, config, command, per-engine status, `code_pin` SHA-256 of benchmark/CUDA/config sources), and figures `latency_vs_T.png`, `speedup_summary.png`.
- **Notes**: the CUDA source is compiled on first use by `nvcc -O3` into a content-hashed directory under the system temp dir (no binaries in the repository; default arch `sm_89` plus PTX, override with `LOCUS_GLA_CUDA_ARCH`). `torch.compile`'s Inductor backend needs Triton for CUDA code generation; when Triton is not installed the engine is recorded as unavailable and the remaining engines still run. `cuda_graph` captures the eager loop with static input/output buffers (3 warmup runs on a side stream, then `torch.cuda.CUDAGraph` capture) and replays it; it needs no Triton, fails gracefully to `unavailable` if capture is unsupported, and — because it removes per-step launch overhead but keeps per-step global state reads/writes — serves as the launch-controlled baseline for `speedup_vs_cuda_graph`. `analytic_state_hbm_bytes` is an analytic byte count and `new_pytorch_allocated_bytes` is a PyTorch allocator statistic, not a physical VRAM measurement.

## Verification

```bash
# repository-wide lint and per-study tests
ruff check .
(cd memory_mechanisms/controlled_memory_probes && pytest -q)
(cd inference_interventions/logit_lens_and_attention_diagnostics && pytest -q)
(cd memory_mechanisms/fused_linear_attention_kernel && pytest -q)
```

CI runs the same steps on every push (Python 3.12, CPU, where the kernel's GPU tests skip); `.github/workflows/cross-platform.yml` runs the CPU test suites on Ubuntu, Windows, and macOS weekly and on manual dispatch. Re-running a full command rewrites the tracked outputs in `results/`; compare `manifest.json` to see the exact run that produced the committed files.
