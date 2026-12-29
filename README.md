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
| [fused_linear_attention_kernel](memory_mechanisms/fused_linear_attention_kernel/) | Fused CUDA GLA kernel (`H=8`, `B∈{1,4,16}`, `T∈{128,512,2048}`, `DK=DV=64`) | Fused CUDA vs. CUDA Graph: `float32` `5.58–13.91×` device-resident (`1.68–4.57×` H2D/D2H); vs. `torch.compile` `163.26–390.96×` |
| [continual_memory_retention](memory_mechanisms/continual_memory_retention/) | In-context retention + sequential tasks (`C=6`, `d=64`, 2 layers, 3 seeds) | Delta rule & gated delta: `1.000` latest-value accuracy, `0.000` stale reads; sequential tasks: `L=1.000`, `ACC 0.463–0.678`, `F 0.386–0.645` |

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

Single-kernel GLA forward with the state column held in fp32 registers (`DK, DV ∈ {64, 128}`) and `float32`/`bfloat16`/`float16` storage (inputs converted to fp32 on load, outputs rounded to the storage dtype on store; the state accumulator is always fp32). The default build is a multi-architecture fatbin with `sm_80`, `sm_89`, and `sm_90` cubins plus `compute_90` PTX (`cuobjdump`-verified); the kernel was executed and verified on the NVIDIA GeForce RTX 4070 SUPER (`sm_89`), which is also the benchmark host, while the `sm_80`/`sm_90` cubins are structurally verified only. It is compared with an eager PyTorch timestep loop, `torch.compile` (per-step compiled loop; available when Triton is installed), and a CUDA Graph replay baseline under two separately reported timing modes: `device_resident` (CUDA events, pre-allocated GPU inputs) and `end_to_end_h2d_d2h` (CPU → GPU → CPU round trip, wall clock). CUDA Graph replay removes per-step Python and launch overhead without Triton, so `cuda_fused` vs. `cuda_graph` isolates the remaining benefit of register-resident state (no per-step global read/write of `S_t`). Kernel outputs match the fp32-accumulated PyTorch reference within per-dtype tolerances (`float32` `1e-4`, `bfloat16` `1e-2`, `float16` `1e-3`; worst observed errors `6.56e-7` / `1.95e-3` / `9.77e-4`). `compute-sanitizer` memcheck, racecheck, and initcheck all report zero errors on the GPU, and `ptxas -v` reports zero spill bytes for all 12 `sm_89` kernel variants (96 registers/thread at `DK = 64`, 165–168 at `DK = 128`). Nsight Compute hardware counters are blocked on this host (`ERR_NVGPUCTRPERM`), recorded honestly as unavailable. Verification reports: [ptxas registers/spills](memory_mechanisms/fused_linear_attention_kernel/results/ptxas_register_report.json), [sanitizer](memory_mechanisms/fused_linear_attention_kernel/results/sanitizer_report.json), [fatbin](memory_mechanisms/fused_linear_attention_kernel/results/nvcc_fatbin_report.json), [ncu status](memory_mechanisms/fused_linear_attention_kernel/results/ncu_memory_traffic.json). Protocol, correctness tests, and reproduction commands: [memory_mechanisms/fused_linear_attention_kernel/README.md](memory_mechanisms/fused_linear_attention_kernel/README.md).

![CUDA GLA kernel pipeline](assets/cuda-kernel-pipeline.svg)
*Kernel pipeline: `B·H` blocks, `DV` threads per block, state column `s[DK]` in fp32 registers, shared-memory broadcast of `q_t, k_t, g_t`, output on the caller's CUDA stream.*

RTX 4070 SUPER (`float32` grid, full `trials_per_engine`): speedup over launch-controlled CUDA Graph **`5.58–13.91×` device-resident** and **`1.68–4.57×` end-to-end (H2D/D2H)**; speedup over Inductor `torch.compile` **`163.26–390.96×` device-resident** (Triton `3.9.0`). bf16 speedup over CUDA Graph is `7.20–19.47×` device-resident (conversion overhead noted in study README). Full tables for `float32` and `bfloat16` under both timing modes: [study README](memory_mechanisms/fused_linear_attention_kernel/README.md).

![latency_vs_T.png](memory_mechanisms/fused_linear_attention_kernel/results/latency_vs_T.png)

![speedup_summary.png](memory_mechanisms/fused_linear_attention_kernel/results/speedup_summary.png)



### Continual memory retention and sequential learning

![Retention by binding age](memory_mechanisms/continual_memory_retention/results/panel_a_retention_by_age.png)
*Accuracy on never-overwritten keys vs. binding age at overlap 0.0 (mean ± SD over 3 seeds; chance 0.0625).*

![Sequential-learning metrics](memory_mechanisms/continual_memory_retention/results/panel_b_continual_learning.png)
*Weight-level sequential learning on six disjoint-key tasks: learning accuracy `L`, final average accuracy `ACC`, and forgetting `F` (mean ± SD over 3 seeds).*

Delta-rule variants reach `1.000` latest-value accuracy with `0.000` stale reads, while scalar decay alone trades retention at age 5 (`0.615`) for recency at overlap 1.0 (`0.974`); across sequential weight-level tasks every model learns each task (`L = 1.000`) yet forgets earlier ones (`ACC 0.463–0.678`, `F 0.386–0.645`), so `F` is only meaningful alongside `L` and `ACC`. Full protocol, equations, and tables: [memory_mechanisms/continual_memory_retention/README.md](memory_mechanisms/continual_memory_retention/README.md).

## Data

- [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (runtime download or local HF cache; weights not included).
- Synthetic key-value probes (seeded).
- Synthetic GLA recurrence tensors (seeded; no external dataset).
- Synthetic continual-memory sequences (seeded; no external dataset).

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

键值覆写探针（`K=8, d=32`）：门控线性注意力旧值误读 0.442 → 0.047、召回 0.817 → 0.974；Qwen2.5-0.5B-Instruct（n=32）第 18 层 steering：alpha=0.10 时冲突准确率 0.531 → 0.906（KL 0.024），alpha=0.25 达 1.000（KL 0.153）。融合 CUDA 门控线性注意力核（`DK, DV ∈ {64, 128}`，`float32`/`bfloat16`/`float16` 存储、状态列常驻 fp32 寄存器并始终以 fp32 累加，独立动态库经 ctypes 在当前 CUDA 流上启动；默认多架构 fatbin 内嵌 `sm_80`/`sm_89`/`sm_90` cubin 与 `compute_90` PTX，实际在 RTX 4070 SUPER（`sm_89`）上运行与计时）：与 float32 累加的 PyTorch 参考在分类型容差（fp32 `1e-4`、bf16 `1e-2`、fp16 `1e-3`）下对齐，实测最大绝对误差分别为 `6.56e-7`、`1.95e-3`、`9.77e-4`；`compute-sanitizer` 的 memcheck/racecheck/initcheck 均为 0 错误，`ptxas` 报告 `sm_89` 上 12 个核函数变体均 0 字节 spill（`DK=64` 96 寄存器、`DK=128` 165–168 寄存器）；Nsight Compute 因本机无硬件计数器权限（`ERR_NVGPUCTRPERM`）如实记录为不可用。基准对 `float32` 与 `bfloat16` 分别以 `device_resident` / `end_to_end_h2d_d2h` 两种计时对比 `eager_torch`、`torch_compile`、`cuda_graph` 与 `cuda_fused` 四个引擎（`torch_compile` 在装有 Triton 的环境中按每步编译并计时），速度比均在相同存储类型、计时模式与形状内计算，完整结果见 [RESULTS.md](RESULTS.md) 与各研究 README。持续记忆保持与顺序学习（`d=64`，3 seeds）：`delta_rule` 与 `gated_delta` 最新值准确率 1.000、旧值误读 0.000；顺序权重微调中各机制学习准确率 `L=1.000`，但最终平均准确率 `ACC` 为 0.463–0.678、遗忘 `F` 为 0.386–0.645（`gated_delta` 均值最优）。
