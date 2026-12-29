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

Protocol: register-resident CUDA GLA kernel vs. eager PyTorch, `torch.compile` (Inductor, Triton 3.9.0) and launch-controlled CUDA Graph replay on `float32` and `bfloat16` under `device_resident` and `end_to_end_h2d_d2h` timing modes. Hardware: RTX 4070 SUPER.

Hardware: NVIDIA GeForce RTX 4070 SUPER (`sm_89`), torch `2.13.0+cu126`, `nvcc` 13.3.73, Triton `3.9.0` (`venv` with `triton-windows`). Timed trials per cell follow `configs/full.yaml` `trials_per_engine` (30 for CUDA Graph, 50 for fused CUDA, 15 for eager/compile — exact per-cell counts in `results/benchmark_summary.csv`). All `cuda_fused` and `cuda_graph` cells pass `allclose` (`cuda_fused` worst abs error `3.91e-03` across cells). Speedup ratios are computed within identical dtype, timing mode and shape.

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

![latency_vs_T.png](memory_mechanisms/fused_linear_attention_kernel/results/latency_vs_T.png)

![speedup_summary.png](memory_mechanisms/fused_linear_attention_kernel/results/speedup_summary.png)

Raw files: `results/benchmark_summary.csv`, `results/benchmark_summary.json`, `results/benchmark_trials.csv` (all raw trials), and `results/manifest.json` (with `code_pin` and Triton status).

## 4. Continual memory retention and sequential learning

Protocol: four state-recurrence rules under one shared two-layer wrapper (`d = 64`, no MLP, identical parameter counts: `26,260` Panel A / `25,740` Panel B), 3 seeds `[0, 1, 2]`. Panel A: `C = 6` context blocks (16 value classes, chance `0.0625`), held-out evaluation over overlaps `0.0–1.0`. Panel B: 6 sequential tasks with disjoint key codes (no task ID, no replay), evaluated after each task on held-out sequences.

### Panel A — selected latest-value accuracy and stale reads

| Model | Overlap | Latest-value accuracy | Stale-read rate (multi-write) |
|---|---:|---:|---:|
| Linear additive | 0.00 | 0.9960 ± 0.0053 | — |
| Linear additive | 1.00 | 0.7599 ± 0.0853 | 0.2434 ± 0.0572 |
| GLA decay | 0.00 | 0.8353 ± 0.1502 | — |
| GLA decay | 1.00 | 0.9736 ± 0.0236 | 0.0338 ± 0.0284 |
| Delta rule | 1.00 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| Gated delta | 1.00 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |

Untouched-key accuracy at binding age 5 (`overlap = 0.0`): linear additive `0.9916 ± 0.0079`, GLA decay `0.6151 ± 0.3165`, delta rule `1.0000 ± 0.0000`, gated delta `1.0000 ± 0.0000` (full age × overlap table in `memory_mechanisms/continual_memory_retention/results/panel_a_retention_by_age.csv`).

### Panel B — weight-level sequential learning after 6 disjoint-key tasks

| Model | Params | Learning accuracy L | Final average accuracy ACC | Forgetting F |
|---|---:|---:|---:|---:|
| Linear additive | 25,740 | 1.0000 ± 0.0000 | 0.5116 ± 0.1239 | 0.5860 ± 0.1487 |
| GLA decay | 25,740 | 1.0000 ± 0.0000 | 0.4627 ± 0.0347 | 0.6447 ± 0.0416 |
| Delta rule | 25,740 | 1.0000 ± 0.0000 | 0.4896 ± 0.1165 | 0.6125 ± 0.1398 |
| Gated delta | 25,740 | 1.0000 ± 0.0000 | 0.6780 ± 0.0955 | 0.3864 ± 0.1146 |

Raw files: `memory_mechanisms/continual_memory_retention/results/` (CSVs, PNGs, `manifest.json` with `code_pin`). Protocol: [study README](memory_mechanisms/continual_memory_retention/README.md).


## Notes

- These are synthetic baselines and a single small pretrained checkpoint under a fixed prompt template; numbers describe these protocols only.
- Full runs overwrite the tracked CSVs and figures in `results/`; the committed `manifest.json` records the command, seed, package versions, and commit at run time.
