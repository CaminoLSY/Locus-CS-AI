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

All tables (per-seed, scaling, layer-wise): [RESULTS.md](RESULTS.md).

## Data

- [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (runtime download or local HF cache; weights not included).
- Synthetic key-value probes (seeded).

## Quick start

CPU smoke run; full commands and seeds in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

```bash
python -m pip install -e memory_mechanisms/controlled_memory_probes
cd memory_mechanisms/controlled_memory_probes
python -m controlled_memory_probes.cli --config configs/smoke.yaml --output results_smoke
```

MIT License ([LICENSE](LICENSE)).

## 中文

键值覆写探针（`K=8, d=32`）：门控线性注意力旧值误读 0.442 → 0.047、召回 0.817 → 0.974；Qwen2.5-0.5B-Instruct（n=32）第 18 层 steering：alpha=0.10 时冲突准确率 0.531 → 0.906（KL 0.024），alpha=0.25 达 1.000（KL 0.153）。全表见 [RESULTS.md](RESULTS.md)。
