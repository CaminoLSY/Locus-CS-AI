<p align="center">
  <img src="assets/locus-wordmark.svg" width="640" alt="Locus · CS/AI">
</p>

<p align="center"><strong>Memory probes and inference interventions for sequence models and LLMs.</strong></p>

<p align="center">
  <a href="https://github.com/CaminoLSY/Locus-CS-AI/actions/workflows/ci.yml"><img src="https://github.com/CaminoLSY/Locus-CS-AI/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2A7B6F?style=flat-square" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-1B365D?style=flat-square" alt="Python 3.10+">
  <a href="https://github.com/CaminoLSY/Locus-CS-AI/releases"><img src="https://img.shields.io/github/v/release/CaminoLSY/Locus-CS-AI?style=flat-square" alt="Release"></a>
</p>

<p align="center">
  <a href="#studies">Studies</a> · <a href="#results">Results</a> · <a href="RESULTS.md">All results</a> · <a href="REPRODUCIBILITY.md">Reproduce</a>
</p>

![Locus · CS/AI study map](assets/locus-overview.svg)

## Studies

| Study | Setting | Result |
|---|---|---|
| [controlled_memory_probes](memory_mechanisms/controlled_memory_probes/) | Key-value overwrite (`K=8`, `d=32`, 3 seeds) | Gated linear attention: stale reads `0.442 → 0.047`, recall `0.817 → 0.974` |
| [logit_lens_and_attention_diagnostics](inference_interventions/logit_lens_and_attention_diagnostics/) | Qwen2.5-0.5B-Instruct (`n=32`, 8 strengths) | Layer-18 steering: `0.531 → 0.906` at `alpha=0.10` (`KL=0.024`), `1.000` at `alpha=0.25` (`KL=0.153`) |
| [fused_linear_attention_kernel](memory_mechanisms/fused_linear_attention_kernel/) | Fused CUDA GLA kernel (`H=8`, `B∈{1,4,16}`, `T∈{128,512,2048}`, `DK=DV=64`) | Fused CUDA vs. CUDA Graph `5.69–14.77×` device-resident (`1.37–3.48×` with H2D/D2H); max abs err `5.96e-7` |

## Results

### Controlled memory probes

![Main memory-probe metrics](memory_mechanisms/controlled_memory_probes/results/main_metrics.png)
*Exact match and stale-read error (`K = 8`, `d = 32`; mean ± SD over 3 seeds).*

![Overwrite-rate sweep](memory_mechanisms/controlled_memory_probes/results/conflict_sweep.png)
*Overwrite-rate sweep `p_conflict = 0–0.5` (3 seeds; mean ± SD).*

### Logit-lens and attention diagnostics

![Attention-output steering](inference_interventions/logit_lens_and_attention_diagnostics/results/intervention.png)
*Layer-18 steering curve (95% Wilson CI for accuracy, ±1.96 SE for KL).*

![Logit lens](inference_interventions/logit_lens_and_attention_diagnostics/results/logit_lens.png)
*Logit-lens accuracy by layer (`n = 32` per condition; 95% Wilson CI).*

![Attention diagnostic](inference_interventions/logit_lens_and_attention_diagnostics/results/attention_diagnostic.png)
*Attention on stale vs. latest value by layer (`n = 32`; ±1.96 SE).*

### Fused CUDA gated linear attention kernel

Single-kernel GLA forward with the state column held in registers (`DK, DV ∈ {64, 128}`), compared with an eager PyTorch timestep loop, `torch.compile`, and a CUDA Graph replay baseline under two separately reported timing modes: `device_resident` (CUDA events, pre-allocated GPU inputs) and `end_to_end_h2d_d2h` (CPU → GPU → CPU round trip, wall clock). CUDA Graph replay removes per-step Python and launch overhead without Triton, so `cuda_fused` vs. `cuda_graph` isolates the remaining benefit of register-resident state (no per-step global read/write of `S_t`). Kernel outputs match the PyTorch reference within `atol = rtol = 1e-4` (worst observed `4.77e-7`). Protocol, correctness tests, and reproduction commands: [memory_mechanisms/fused_linear_attention_kernel/README.md](memory_mechanisms/fused_linear_attention_kernel/README.md).

![CUDA GLA kernel pipeline](assets/cuda-kernel-pipeline.svg)
*Kernel pipeline: `B·H` blocks, `DV` threads per block, state column `s[DK]` in registers, shared-memory broadcast of `q_t, k_t, g_t`, output on the caller's CUDA stream.*

RTX 4070 SUPER results (`H=8`, `DK=DV=64`, 30 trials per cell): **5.69–14.77× faster than CUDA Graph replay** (and **143.1–454.6× faster than eager PyTorch**) device-resident; **1.37–3.48× faster than CUDA Graph** (**10.8–111.4×** over eager) end-to-end including H2D/D2H copies. `torch.compile` is `unavailable` on this Windows host (no Triton); full tables and raw trials in the [study README](memory_mechanisms/fused_linear_attention_kernel/README.md).

![Latency vs. T](memory_mechanisms/fused_linear_attention_kernel/results/latency_vs_T.png)
*Kernel latency vs. sequence length `T` across batch sizes (`H = 8`, `DK = DV = 64`); both timing modes reported separately.*

![Speedup summary](memory_mechanisms/fused_linear_attention_kernel/results/speedup_summary.png)
*Speedup over eager PyTorch and over the launch-controlled CUDA Graph replay baseline.*

All tables (per-seed, scaling, layer-wise): [RESULTS.md](RESULTS.md).

## Data

- [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (runtime download or local HF cache; weights not included).
- Synthetic key-value probes (seeded).
- Synthetic GLA recurrence tensors (seeded; no external dataset).

## Quick start

CPU smoke run; full commands and seeds in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

```bash
python -m pip install -e memory_mechanisms/controlled_memory_probes
cd memory_mechanisms/controlled_memory_probes
python -m controlled_memory_probes.cli --config configs/smoke.yaml --output results_smoke
```

GPU benchmark smoke run for the CUDA kernel study (needs a CUDA GPU and `nvcc >= 12`; see [its README](memory_mechanisms/fused_linear_attention_kernel/README.md)):

```bash
python -m pip install -e memory_mechanisms/fused_linear_attention_kernel
cd memory_mechanisms/fused_linear_attention_kernel
python -m fused_linear_attention_kernel.benchmark --config configs/smoke.yaml --output results_smoke
```

MIT License ([LICENSE](LICENSE)).

## 中文

键值覆写探针（`K=8, d=32`）：门控线性注意力旧值误读 0.442 → 0.047、召回 0.817 → 0.974；Qwen2.5-0.5B-Instruct（n=32）第 18 层 steering：alpha=0.10 时冲突准确率 0.531 → 0.906（KL 0.024），alpha=0.25 达 1.000（KL 0.153）。融合 CUDA 门控线性注意力核（`DK, DV ∈ {64, 128}`，状态列常驻寄存器，独立动态库经 ctypes 在当前 CUDA 流上启动）：与 PyTorch 参考在 `atol = rtol = 1e-4` 下对齐（实测最大误差 `4.77e-7`），并以 `device_resident` / `end_to_end_h2d_d2h` 两种计时分别对比 `eager_torch`、`torch_compile`、`cuda_graph` 与 `cuda_fused` 四个引擎；CUDA Graph 回放去除逐步启动开销，因此 `cuda_fused` 相对 `cuda_graph` 的加速（`speedup_vs_cuda_graph`）单独衡量状态常驻寄存器的收益，RTX 4070 SUPER 实测设备常驻比 CUDA Graph 快 5.69–14.77×、比 eager 快 143.1–454.6×，含 H2D/D2H 往返比 CUDA Graph 快 1.37–3.48×（本机无 Triton，torch.compile 记为不可用）。全表见 [RESULTS.md](RESULTS.md)。
