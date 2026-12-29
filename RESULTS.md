# Results

Full numerical tables for the studies in Locus. Every value is read from the committed `results/` files; commands and environments are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md), and the headline figures are in the study READMEs.

## 1. Controlled memory probes

Protocol: synthetic key-value overwrite task (`K = 8` keys, `V = 8` values, `d = 32`, 2 layers, 200 Adam steps on 2,048 samples with batch 64 and learning rate 0.005; evaluation on 512 samples; chance 0.125). The main table and the overwrite-rate sweep use seeds 0, 1, 2; scaling sweeps use seeds 0, 1, 2 with 100 steps. Config: `memory_mechanisms/controlled_memory_probes/configs/full.yaml`.

### Main comparison (`p_conflict = 0.50`, 3 seeds)

| Model | Params | Exact match (mean ± SD) [per-seed] | Stale-read error (mean ± SD) |
|---|---:|---|---|
| GRU | 13,704 | 0.279 ± 0.006 [0.286 / 0.279 / 0.273] | 0.216 ± 0.014 |
| Linear attention | 12,680 | 0.816 ± 0.005 [0.814 / 0.813 / 0.822] | 0.442 ± 0.013 |
| Linear attention + gate | 12,713 | 0.973 ± 0.002 [0.973 / 0.972 / 0.976] | 0.047 ± 0.004 |
| Causal Transformer | 34,568 | 0.997 ± 0.002 [0.999 / 0.996 / 0.997] | 0.006 ± 0.003 |

### Overwrite-rate sweep (3 seeds, 200 steps)

Exact match (mean ± SD):

| Model | `p = 0.000` | `p = 0.125` | `p = 0.250` | `p = 0.375` | `p = 0.500` |
|---|---|---|---|---|---|
| Causal Transformer | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.999 ± 0.000 | 0.997 ± 0.002 |
| Linear attention + gate | 1.000 ± 0.000 | 0.990 ± 0.004 | 0.966 ± 0.040 | 0.968 ± 0.022 | 0.973 ± 0.002 |
| Linear attention | 0.999 ± 0.001 | 0.954 ± 0.010 | 0.904 ± 0.014 | 0.838 ± 0.031 | 0.816 ± 0.005 |
| GRU | 0.319 ± 0.003 | 0.304 ± 0.005 | 0.292 ± 0.005 | 0.287 ± 0.007 | 0.279 ± 0.006 |

Stale-read error (mean ± SD):

| Model | `p = 0.000` | `p = 0.125` | `p = 0.250` | `p = 0.375` | `p = 0.500` |
|---|---|---|---|---|---|
| Causal Transformer | 0.000 ± 0.000 | 0.001 ± 0.002 | 0.001 ± 0.001 | 0.004 ± 0.001 | 0.006 ± 0.003 |
| Linear attention + gate | 0.000 ± 0.000 | 0.064 ± 0.014 | 0.101 ± 0.106 | 0.084 ± 0.054 | 0.047 ± 0.004 |
| Linear attention | 0.000 ± 0.000 | 0.360 ± 0.090 | 0.407 ± 0.065 | 0.433 ± 0.012 | 0.442 ± 0.013 |
| GRU | 0.000 ± 0.000 | 0.221 ± 0.020 | 0.221 ± 0.012 | 0.213 ± 0.008 | 0.216 ± 0.014 |

### Scaling sweeps (3 seeds, 100 steps)

Exact match vs. state dimension `d` (mean ± SD):

| Model | `d = 16` | `d = 32` | `d = 64` |
|---|---|---|---|
| Causal Transformer | 0.240 ± 0.017 | 0.279 ± 0.011 | 0.995 ± 0.006 |
| Linear attention + gate | 0.521 ± 0.250 | 0.816 ± 0.247 | 0.913 ± 0.079 |
| Linear attention | 0.492 ± 0.179 | 0.608 ± 0.214 | 0.644 ± 0.293 |
| GRU | 0.250 ± 0.013 | 0.283 ± 0.007 | 0.283 ± 0.007 |

Exact match vs. number of keys `K` (mean ± SD):

| Model | `K = 4` | `K = 8` | `K = 16` |
|---|---|---|---|
| Causal Transformer | 0.835 ± 0.285 | 0.279 ± 0.011 | 0.226 ± 0.006 |
| Linear attention + gate | 0.983 ± 0.006 | 0.816 ± 0.247 | 0.303 ± 0.081 |
| Linear attention | 0.844 ± 0.013 | 0.608 ± 0.214 | 0.423 ± 0.194 |
| GRU | 0.362 ± 0.008 | 0.283 ± 0.007 | 0.212 ± 0.008 |

Raw files: `results/main_results.csv`, `results/main_summary.csv`, `results/conflict_results.csv`, `results/conflict_summary.csv`, `results/scaling_results.csv`, `results/scaling_summary.csv`, `results/summary.json`, `results/manifest.json`.

## 2. Logit-lens and attention diagnostics

Protocol: `Qwen/Qwen2.5-0.5B-Instruct` (frozen, FP32 CPU), 32 four-update conflict prompts and 32 single-fact prompts, candidate-restricted scoring over 8 color tokens, seed 0. Attention mass is measured at the final query position (average over heads). Steering uses a forward hook on layer 18 (index 17 of 24) adding `alpha * scale * unit(W_U[target] - mean W_U[stale])`; side effects are mean KL divergence over 6 neutral prompts. Config: `logit_lens_and_attention_diagnostics/configs/full.yaml`.

### Final-model accuracy

| Condition | n | Accuracy [95% Wilson CI] | Mean target probability |
|---|---:|---|---:|
| Single fact (1 update) | 32 | 1.000 [0.893, 1.000] | 0.993 |
| Conflict (4 updates) | 32 | 0.531 [0.364, 0.691] | 0.471 |

### Layer-wise logit lens

| Layer | Single fact accuracy [95% CI] | Conflict accuracy [95% CI] |
|---:|---|---|
| 0 | 0.219 [0.110, 0.388] | 0.125 [0.050, 0.281] |
| 1 | 0.219 [0.110, 0.388] | 0.125 [0.050, 0.281] |
| 2 | 0.156 [0.069, 0.318] | 0.188 [0.089, 0.353] |
| 3 | 0.156 [0.069, 0.318] | 0.188 [0.089, 0.353] |
| 4 | 0.156 [0.069, 0.318] | 0.188 [0.089, 0.353] |
| 5 | 0.031 [0.006, 0.157] | 0.125 [0.050, 0.281] |
| 6 | 0.156 [0.069, 0.318] | 0.188 [0.089, 0.353] |
| 7 | 0.125 [0.050, 0.281] | 0.188 [0.089, 0.353] |
| 8 | 0.156 [0.069, 0.318] | 0.125 [0.050, 0.281] |
| 9 | 0.062 [0.017, 0.201] | 0.094 [0.032, 0.242] |
| 10 | 0.156 [0.069, 0.318] | 0.188 [0.089, 0.353] |
| 11 | 0.156 [0.069, 0.318] | 0.188 [0.089, 0.353] |
| 12 | 0.125 [0.050, 0.281] | 0.125 [0.050, 0.281] |
| 13 | 0.125 [0.050, 0.281] | 0.125 [0.050, 0.281] |
| 14 | 0.156 [0.069, 0.318] | 0.125 [0.050, 0.281] |
| 15 | 0.344 [0.204, 0.517] | 0.156 [0.069, 0.318] |
| 16 | 0.219 [0.110, 0.388] | 0.125 [0.050, 0.281] |
| 17 | 0.750 [0.579, 0.867] | 0.188 [0.089, 0.353] |
| 18 | 0.719 [0.546, 0.844] | 0.375 [0.229, 0.547] |
| 19 | 0.719 [0.546, 0.844] | 0.375 [0.229, 0.547] |
| 20 | 0.375 [0.229, 0.547] | 0.188 [0.089, 0.353] |
| 21 | 1.000 [0.893, 1.000] | 0.500 [0.336, 0.664] |
| 22 | 1.000 [0.893, 1.000] | 0.531 [0.364, 0.691] |
| 23 | 1.000 [0.893, 1.000] | 0.281 [0.156, 0.454] |
| 24 | 1.000 [0.893, 1.000] | 0.531 [0.364, 0.691] |

### Attention mass on candidate value tokens (mean over prompts)

| Layer | Single: latest | Conflict: latest | Conflict: stale |
|---:|---:|---:|---:|
| 0 | 0.003 | 0.003 | 0.007 |
| 1 | 0.004 | 0.002 | 0.006 |
| 2 | 0.002 | 0.001 | 0.002 |
| 3 | 0.002 | 0.000 | 0.001 |
| 4 | 0.004 | 0.001 | 0.006 |
| 5 | 0.001 | 0.000 | 0.001 |
| 6 | 0.003 | 0.001 | 0.003 |
| 7 | 0.001 | 0.000 | 0.000 |
| 8 | 0.002 | 0.000 | 0.001 |
| 9 | 0.001 | 0.000 | 0.001 |
| 10 | 0.004 | 0.002 | 0.005 |
| 11 | 0.002 | 0.001 | 0.003 |
| 12 | 0.020 | 0.006 | 0.021 |
| 13 | 0.024 | 0.005 | 0.018 |
| 14 | 0.123 | 0.039 | 0.116 |
| 15 | 0.180 | 0.039 | 0.126 |
| 16 | 0.062 | 0.042 | 0.112 |
| 17 | 0.112 | 0.031 | 0.103 |
| 18 | 0.166 | 0.059 | 0.118 |
| 19 | 0.068 | 0.030 | 0.078 |
| 20 | 0.160 | 0.057 | 0.142 |
| 21 | 0.072 | 0.033 | 0.076 |
| 22 | 0.061 | 0.027 | 0.077 |
| 23 | 0.087 | 0.037 | 0.106 |

### Attention-output steering at layer 18

| alpha | Conflict accuracy [95% CI] | Delta accuracy | Mean neutral KL ± SE |
|---:|---|---:|---|
| 0.00 | 0.531 [0.364, 0.691] | +0.000 | 0.000 ± 0.000 |
| 0.05 | 0.656 [0.483, 0.796] | +0.125 | 0.006 ± 0.002 |
| 0.10 | 0.906 [0.758, 0.968] | +0.375 | 0.024 ± 0.008 |
| 0.15 | 0.969 [0.843, 0.994] | +0.438 | 0.054 ± 0.019 |
| 0.25 | 1.000 [0.893, 1.000] | +0.469 | 0.153 ± 0.051 |
| 0.50 | 1.000 [0.893, 1.000] | +0.469 | 0.585 ± 0.171 |
| 0.75 | 1.000 [0.893, 1.000] | +0.469 | 1.310 ± 0.391 |
| 1.00 | 1.000 [0.893, 1.000] | +0.469 | 2.347 ± 0.770 |

Raw files: `results/final_accuracy.csv`, `results/logit_lens_by_layer.csv`, `results/attention_by_layer.csv`, `results/intervention_curve.csv`, `results/manifest.json`. The CSVs also carry per-layer `accuracy_lo` / `accuracy_hi` and attention `*_se` columns.

## 3. Fused CUDA gated linear attention kernel

Protocol: register-resident CUDA kernel vs. eager PyTorch, `torch.compile`, and a CUDA Graph replay baseline (`cuda_graph`: static-buffer eager loop captured once per shape and replayed; launch-controlled comparison that isolates register-resident state) on `H = 8`, `B ∈ {1, 4, 16}`, `T ∈ {128, 512, 2048}`, `DK = DV = 64` (NVIDIA GeForce RTX 4070 SUPER, 5 warmup + 30 timed trials per engine, shape, and timing mode). Two timing modes are reported separately and never combined: `device_resident` (CUDA events, pre-allocated GPU inputs) and `end_to_end_h2d_d2h` (CPU → GPU → CPU round trip, synchronized wall clock). Config: `memory_mechanisms/fused_linear_attention_kernel/configs/full.yaml`.

Hardware: NVIDIA GeForce RTX 4070 SUPER, torch `2.13.0+cu126`, `nvcc` `13.3.73`; 5 warmup + 30 trials per cell. All `cuda_fused` and `cuda_graph` rows pass `allclose` at `atol = rtol = 1e-4` (`cuda_fused` max abs error `2.98e-7–5.96e-7`). `torch.compile` rows are `unavailable` (Triton not installed on this host); timings for it are therefore omitted from the tables below.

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

Raw files: `memory_mechanisms/fused_linear_attention_kernel/results/benchmark_summary.csv`, `benchmark_summary.json`, `benchmark_trials.csv` (1,620 raw trial rows), `manifest.json` (with `code_pin`); figures `memory_mechanisms/fused_linear_attention_kernel/results/latency_vs_T.png` and `speedup_summary.png`. Protocol and commands: [kernel study README](memory_mechanisms/fused_linear_attention_kernel/README.md).

## Notes

- These are synthetic baselines and a single small pretrained checkpoint under a fixed prompt template; numbers describe these protocols only.
- Full runs overwrite the tracked CSVs and figures in `results/`; the committed `manifest.json` records the command, seed, package versions, and commit at run time.
