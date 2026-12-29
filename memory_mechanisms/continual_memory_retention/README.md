# Continual memory retention and sequential learning

![Continual memory overview](../../assets/locus-continual-memory.svg)
*Overview: Panel A compares state-level retention and selective overwrite across four update rules; Panel B compares weight-level sequential fine-tuning without replay.*

## Question

How do four canonical state-recurrence rules differ on two complementary continual-learning problems?

1. **Panel A — in-context state retention and selective overwrite.** A fixed-size matrix state receives writes of key-value bindings, some keys are overwritten later, and queries ask for the value of the *most recent* write. We measure latest-value accuracy, accuracy on never-overwritten keys, stale-read rate on multi-write keys, and retention as a function of binding age.
2. **Panel B — weight-level sequential learning.** Six tasks with disjoint input key sets are learned one after another by gradient descent on shared weights, with no task identifier and no replay. We measure learning accuracy `L`, final average accuracy `ACC`, and forgetting `F`.

All four mechanisms use the same two-layer wrapper, the same fixed orthonormal token embeddings, and the same number of trainable parameters, so measured differences come from the state-update rule rather than capacity or architecture.

## Mechanisms and shared wrapper

### State convention and update rules

The matrix state is $S_t \in \mathbb{R}^{d \times d}$ with **rows indexing the value dimension and columns indexing the key dimension**. A query reads $o_t = S_t q_t$ (matrix-vector product). An outer product $v_t k_t^T$ therefore stores the association $k_t \mapsto v_t$: on $S_{t-1}=0$ with a unit key, $(v_t k_t^T) k_t = v_t (k_t^T k_t) = v_t$.

Let $u_t = \mathrm{LayerNorm}(h_t)$ and let keys be L2-normalized, $k_t = W_k u_t / \lVert W_k u_t \rVert_2$. Values are $v_t = W_v u_t$, queries are $q_t = W_q u_t$, and scalar gates are $g_t = \sigma(w_g^T u_t + b_g)$ and $\beta_t = \sigma(w_b^T u_t + b_b)$. The four rules (`src/continual_memory_retention/models.py`) are:

| Mechanism | State update ($S_t$ from $S_{t-1}$) | Gates used |
|---|---|---|
| `linear_additive` | $S_t = S_{t-1} + \beta_t\, v_t k_t^T$ | $\beta$ |
| `gla_decay` | $S_t = g_t S_{t-1} + v_t k_t^T$ | $g$ |
| `delta_rule` | $S_t = S_{t-1} + \beta_t\,(v_t - S_{t-1} k_t) k_t^T$ | $\beta$ |
| `gated_delta` | $S_t = g_t S_{t-1}(I - \beta_t k_t k_t^T) + \beta_t v_t k_t^T = S_t^{\text{dec}} + \beta_t\,(v_t - S_t^{\text{dec}} k_t) k_t^T$, with $S_t^{\text{dec}} = g_t S_{t-1}$ | $g$, $\beta$ |

`gated_delta` is the Gated DeltaNet recurrence (Yang et al., 2025) written in the value-by-key state convention with readout $S q$; setting $g_t = 1$ reduces it to `delta_rule`, and setting $\beta_t = 0$ reduces it to pure scalar decay $g_t S_{t-1}$. The functional primitive `state_step(kind, S, k, v, beta, gate)` implements one step of any rule with explicit tensor overrides, is differentiable with respect to all inputs, and is tested against exact matrix algebra in `float64`.

**Proposition 1 (orthogonal non-interference).** *Let $\lVert k \rVert_2 = 1$ and $k_{\text{new}} \perp k_{\text{old}}$. For `delta_rule` ($\beta=1$) and `linear_additive` ($\beta=1$), $S_{\text{new}} k_{\text{old}} = S_{\text{old}} k_{\text{old}}$. For `gla_decay` and `gated_delta` ($\beta=1$), $S_{\text{new}} k_{\text{old}} = g\, S_{\text{old}} k_{\text{old}}$.*

*Proof.* Write the update as $S_{\text{new}} = S_{\text{old}} + \beta\, w\, k_{\text{new}}^T$ (for the delta rules, $w = v_{\text{new}} - S_{\text{old}} k_{\text{new}}$, or $w = v_{\text{new}} - g S_{\text{old}} k_{\text{new}}$ with an overall factor $g$). Then $S_{\text{new}} k_{\text{old}} = S_{\text{old}} k_{\text{old}} + \beta\, w\,(k_{\text{new}}^T k_{\text{old}}) = S_{\text{old}} k_{\text{old}}$ because $k_{\text{new}}^T k_{\text{old}} = 0$; scalar decay contributes only the factor $g$. $\square$

In addition, `delta_rule` with $\beta=1$ retrieves a fresh write exactly: on $S=0$, $S_{\text{new}} k = (v k^T) k = v$. Both identities are checked to `< 1e-12` in `float64` in `tests/test_models.py`.

### Shared two-layer wrapper

Each block has `LayerNorm`, linear projections $W_q, W_k, W_v \in \mathbb{R}^{d \times d}$ without bias, both scalar gate heads $w_g, w_b$ (so every mechanism carries the same parameters, although each rule uses only the gates intrinsic to its update), a matrix-state recurrence with readout added to the residual stream ($h \leftarrow h + o$), and **no feed-forward MLP**. States start at zero for every sequence. A final `LayerNorm` feeds a linear classifier $d \to V_{\text{val}}$ (with bias). With $d = 64$ and two layers, the parameter count is $26{,}260$ for Panel A ($V_{\text{val}} = 16$) and $25{,}740$ for Panel B ($V_{\text{val}} = 8$), **identical for all four mechanisms**; the exact counts are recorded in `results/manifest.json`.

Because every rule is affine in the state, $S_t = S_{t-1} A_t + B_t$, the wrapper evaluates the same recurrence with a chunked associative prefix scan for speed on long sequences (`_scalar_affine_scan`, `_matrix_affine_scan`, and `cumsum` for `linear_additive`). Unit tests verify that scan outputs and gradients match the sequential `state_step` loop in `float64`.

### Fixed orthonormal embeddings and tasks

All token embeddings are sums of fixed orthonormal vectors in $\mathbb{R}^d$ (rows of a deterministic QR orthogonal matrix, seed `12345`, signs fixed); no embedding table is learned. The final two basis slots are write-role and query-role codes. Write tokens add `key + value + write_role`; query tokens add `key + query_role`.

- **Panel A** ($d = 64$, $T = 108$): 8 global shared key codes, $6 \times 6 = 36$ context-private key codes, 16 value-class codes, and 2 role codes (62 of 64 slots). There are $C = 6$ blocks; each block performs $M = 6$ writes followed by $n_q = 12$ queries. For overlap $o \in [0, 1]$, $m_{\text{shared}} = \lfloor oM + \tfrac{1}{2} \rfloor$ keys are drawn without replacement from the shared pool and the remaining $M - m_{\text{shared}}$ from the block's private pool. Each write receives a uniformly random value class. Query keys are drawn uniformly from all keys written so far. The target is the value class of the most recent write of that key. A query key is **untouched** (never overwritten) if it has been written exactly once so far, **multi-write** if written at least twice; `age` is the number of blocks since the latest write. A **stale read** is a prediction equal to the previous write's value class on a multi-write query whose previous class differs from the target (same-class overwrites are excluded from the stale-read denominator).
- **Panel B**: 6 tasks, 6 disjoint key codes per task (36 total), 8 value-class codes, and 2 role codes (46 of 64 slots). Each task owns a fixed random mapping $\pi_t: \{0,\dots,5\} \to \{0,\dots,7\}$ shared across models for a given seed. A sequence has $M_b = 4$ writes of distinct task keys with their mapped classes, followed by $n_{q_b} = 8$ queries sampled from those written keys ($T_b = 12$). **No task identifier is provided**; tasks are distinguished only by their disjoint key codes.

## Two complementary continual-learning paradigms

### Panel A protocol

Training sequences sample the overlap uniformly from $\{0.0, 0.5, 1.0\}$ independently for each batch, so a single model must cover private-only, mixed, and shared-only regimes. Each model is trained from scratch with Adam (`lr = 3e-3`, batch 64, gradient norm clipped to 1.0) for 150 steps on query-position cross-entropy (`ignore_index = -100` at write positions). Evaluation uses a held-out generator seeded with `1000 + seed` and 12 batches of 64 sequences per overlap; every overlap therefore pools **55,296 query tokens per seed per model** (165,888 across 3 seeds). Training batches use `4000 + seed`. Overlaps 0.25 and 0.75 are held-out mixtures not sampled during training. Metrics are computed from pooled counts over all query tokens; we report mean ± sample SD over seeds `[0, 1, 2]`.

### Panel B protocol

Starting from a fresh initialization, the model is trained sequentially on tasks $0, 1, \dots, 5$ with 80 Adam steps per task (batch 64, `lr = 3e-3`, gradient norm clipped to 1.0), no replay, and a **fresh Adam optimizer at the start of each task** (weights carry over, optimizer moments do not). After finishing task $j$, the model is evaluated on 200 fixed held-out sequences for every task $i \le j$; the resulting accuracy $R[i, j]$ is stored for the lower triangle $j \ge i$ in `results/panel_b_accuracy_matrix.csv`. With $C_w = 6$ tasks, the metrics are:

- Learning accuracy: $L = \frac{1}{C_w} \sum_{i=0}^{C_w-1} R[i, i]$ — mean accuracy immediately after learning each task.
- Final average accuracy: $\mathrm{ACC} = \frac{1}{C_w} \sum_{i=0}^{C_w-1} R[i, C_w - 1]$ — accuracy on all tasks after the final task (Lopez-Paz & Ranzato, 2017).
- Forgetting: $F = \frac{1}{C_w - 1} \sum_{i=0}^{C_w-2} \left( \max_{j \in \{i, \dots, C_w-1\}} R[i, j] - R[i, C_w - 1] \right)$ (Lopez-Paz & Ranzato, 2017), which uses each task's best accuracy observed from the moment it was learned onward rather than only its diagonal entry.

Task mappings use seed `3000 + seed`, training batches `5000 + seed`, and held-out evaluation sequences `2000 + seed`.

## Results

Run environment (from `results/manifest.json`): NVIDIA GeForce RTX 4070 SUPER (`cuda`), torch `2.13.0+cu126` (CUDA 12.6), Python 3.14.6, seeds `[0, 1, 2]`; all tables below are read directly from `results/*.csv` and report mean ± sample SD over 3 seeds. In Panel A, "—" marks an undefined stale-read rate because overlap 0 contains no multi-write keys.

### Panel A: retention by binding age and selective overwrite

![Retention by binding age](results/panel_a_retention_by_age.png)
*Figure 1: Accuracy on never-overwritten keys vs. binding age at overlap 0.0 for the four mechanisms (held-out evaluation; lines = mean, bands = ±1 SD across 3 seeds; dashed line = chance 1/16 = 0.0625).*

![Overlap tradeoff](results/panel_a_overlap_tradeoff.png)
*Figure 2: Latest-value accuracy (left) and stale-read rate on multi-write keys (right) vs. overlap (mean ± SD over 3 seeds; overlap 0.25 and 0.75 are held-out mixtures; overlap 0.0 has no multi-write keys).*

**Table 1** (`results/panel_a_overlap_summary.csv`): latest-value accuracy, accuracy on non-overwritten keys, and stale-read rate on multi-write keys across the overlap sweep (mean ± SD over 3 seeds).

| Model | Overlap | Latest-value accuracy | Acc. on non-overwritten keys | Stale-read rate (multi-write) |
|---|---:|---:|---:|---:|
| Linear additive | 0.00 | 0.9960 ± 0.0053 | 0.9960 ± 0.0053 | — |
| Linear additive | 0.25 | 0.9728 ± 0.0152 | 0.9939 ± 0.0068 | 0.2685 ± 0.0920 |
| Linear additive | 0.50 | 0.9504 ± 0.0216 | 0.9942 ± 0.0056 | 0.2561 ± 0.0831 |
| Linear additive | 0.75 | 0.8643 ± 0.0553 | 0.9918 ± 0.0047 | 0.2423 ± 0.0721 |
| Linear additive | 1.00 | 0.7599 ± 0.0853 | 0.9959 ± 0.0034 | 0.2434 ± 0.0572 |
| GLA decay | 0.00 | 0.8353 ± 0.1502 | 0.8353 ± 0.1502 | — |
| GLA decay | 0.25 | 0.8443 ± 0.1191 | 0.8485 ± 0.1218 | 0.1751 ± 0.0662 |
| GLA decay | 0.50 | 0.8468 ± 0.1103 | 0.8463 ± 0.1183 | 0.1302 ± 0.0561 |
| GLA decay | 0.75 | 0.8875 ± 0.0662 | 0.8503 ± 0.1009 | 0.0567 ± 0.0258 |
| GLA decay | 1.00 | 0.9736 ± 0.0236 | 0.9953 ± 0.0058 | 0.0338 ± 0.0284 |
| Delta rule | 0.00 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | — |
| Delta rule | 0.25 | 0.9999 ± 0.0000 | 0.9999 ± 0.0000 | 0.0000 ± 0.0000 |
| Delta rule | 0.50 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| Delta rule | 0.75 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| Delta rule | 1.00 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| Gated delta | 0.00 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | — |
| Gated delta | 0.25 | 0.9997 ± 0.0003 | 0.9997 ± 0.0003 | 0.0000 ± 0.0000 |
| Gated delta | 0.50 | 0.9999 ± 0.0001 | 0.9999 ± 0.0001 | 0.0000 ± 0.0000 |
| Gated delta | 0.75 | 1.0000 ± 0.0000 | 0.9999 ± 0.0001 | 0.0000 ± 0.0000 |
| Gated delta | 1.00 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |

**Table 2** (`results/panel_a_retention_by_age.csv`): accuracy on never-overwritten keys by binding age for overlap 0.0 and 0.5 (mean ± SD over 3 seeds; `n` is the number of pooled query tokens at that age across the three seeds, identical for every model because the evaluation generator is shared).

| Model | Age | n (ov 0.0) | Acc. ov 0.0 | n (ov 0.5) | Acc. ov 0.5 |
|---|---:|---:|---:|---:|---:|
| Linear additive | 0 | 67711 | 0.9951 ± 0.0062 | 60916 | 0.9957 ± 0.0039 |
| Linear additive | 1 | 40153 | 0.9974 ± 0.0039 | 33498 | 0.9951 ± 0.0060 |
| Linear additive | 2 | 25947 | 0.9974 ± 0.0035 | 20811 | 0.9932 ± 0.0076 |
| Linear additive | 3 | 17224 | 0.9964 ± 0.0046 | 13350 | 0.9908 ± 0.0083 |
| Linear additive | 4 | 10238 | 0.9937 ± 0.0094 | 7820 | 0.9905 ± 0.0077 |
| Linear additive | 5 | 4615 | 0.9916 ± 0.0079 | 3504 | 0.9855 ± 0.0089 |
| GLA decay | 0 | 67711 | 0.8732 ± 0.1201 | 60916 | 0.9396 ± 0.0575 |
| GLA decay | 1 | 40153 | 0.8552 ± 0.1393 | 33498 | 0.8885 ± 0.0984 |
| GLA decay | 2 | 25947 | 0.8314 ± 0.1557 | 20811 | 0.8047 ± 0.1611 |
| GLA decay | 3 | 17224 | 0.7795 ± 0.1918 | 13350 | 0.6783 ± 0.2519 |
| GLA decay | 4 | 10238 | 0.7092 ± 0.2490 | 7820 | 0.5351 ± 0.3010 |
| GLA decay | 5 | 4615 | 0.6151 ± 0.3165 | 3504 | 0.4046 ± 0.2592 |
| Delta rule | 0 | 67711 | 1.0000 ± 0.0000 | 60916 | 1.0000 ± 0.0000 |
| Delta rule | 1 | 40153 | 1.0000 ± 0.0000 | 33498 | 1.0000 ± 0.0000 |
| Delta rule | 2 | 25947 | 1.0000 ± 0.0000 | 20811 | 1.0000 ± 0.0000 |
| Delta rule | 3 | 17224 | 1.0000 ± 0.0000 | 13350 | 1.0000 ± 0.0000 |
| Delta rule | 4 | 10238 | 1.0000 ± 0.0000 | 7820 | 0.9999 ± 0.0002 |
| Delta rule | 5 | 4615 | 1.0000 ± 0.0000 | 3504 | 0.9994 ± 0.0005 |
| Gated delta | 0 | 67711 | 1.0000 ± 0.0000 | 60916 | 1.0000 ± 0.0000 |
| Gated delta | 1 | 40153 | 1.0000 ± 0.0000 | 33498 | 0.9999 ± 0.0001 |
| Gated delta | 2 | 25947 | 1.0000 ± 0.0001 | 20811 | 0.9999 ± 0.0002 |
| Gated delta | 3 | 17224 | 0.9999 ± 0.0001 | 13350 | 0.9998 ± 0.0004 |
| Gated delta | 4 | 10238 | 0.9999 ± 0.0002 | 7820 | 0.9997 ± 0.0002 |
| Gated delta | 5 | 4615 | 1.0000 ± 0.0000 | 3504 | 0.9986 ± 0.0005 |

**Panel A findings**

- **Delta rules are at ceiling across every regime.** `delta_rule` and `gated_delta` reach 0.9997–1.0000 latest-value accuracy at all overlaps with 0.0000 stale-read rate, and retain 0.9994–1.0000 of untouched keys through age 5 at both overlap 0.0 and 0.5. In this controlled orthogonal-code regime, the extra decay gate of `gated_delta` does not improve on plain `delta_rule`; at overlap 0.25 `delta_rule` is nominally higher (0.9999 ± 0.0000 vs. 0.9997 ± 0.0003), a negligible saturation difference.
- **Linear additive keeps old bindings but interferes on overwritten keys.** Its never-overwritten accuracy stays 0.9916 ± 0.0079 at age 5 (overlap 0.0) and 0.9959 ± 0.0034 even at overlap 1.0, yet latest-value accuracy falls monotonically from 0.9960 ± 0.0053 (overlap 0.0) to 0.7599 ± 0.0853 (overlap 1.0), with 24.3% ± 5.7% of multi-write queries returning the previous value class. Because the additive state keeps old outer products, the damage is specific to keys that are overwritten; never-overwritten keys are unaffected.
- **Scalar decay trades retention for recency.** `gla_decay` loses single-write bindings with age (0.8732 ± 0.1201 at age 0 to 0.6151 ± 0.3165 at age 5 for overlap 0.0; 0.9396 to 0.4046 for overlap 0.5), but at overlap 1.0 it reaches 0.9736 ± 0.0236 latest-value accuracy with the lowest stale-read rate among non-delta rules (0.0338 ± 0.0284). Decaying older contributions lets newer writes dominate on repeatedly overwritten keys.
- **Seed variance is concentrated in `gla_decay`.** Its age-5 SD is 0.3165 (overlap 0.0) and 0.2592 (overlap 0.5): seeds 0 and 1 learn to forget with age, whereas seed 2 retains roughly 0.99 at overlap 0.0 (per-seed table in `results/panel_a_overlap_per_seed.csv`). Delta rules have SD at most 0.0005 on any reported accuracy. Held-out mixtures 0.25 and 0.75 fall between the trained regimes without anomalous behavior.

### Panel B: weight-level sequential learning

![Panel B continual learning](results/panel_b_continual_learning.png)
*Figure 3: Learning accuracy `L` and final average accuracy `ACC` (left) and forgetting `F` (right) after sequentially training six disjoint-key tasks without replay (mean ± SD over 3 seeds).*

**Table 3** (`results/panel_b_summary.csv`): weight-level sequential-learning metrics after six tasks (mean ± SD over 3 seeds; per-seed values in `results/panel_b_per_seed.csv` and the full lower-triangular accuracy matrices in `results/panel_b_accuracy_matrix.csv`).

| Model | Params | Learning accuracy L | Final average accuracy ACC | Forgetting F |
|---|---:|---:|---:|---:|
| Linear additive | 25,740 | 1.0000 ± 0.0000 | 0.5116 ± 0.1239 | 0.5860 ± 0.1487 |
| GLA decay | 25,740 | 1.0000 ± 0.0000 | 0.4627 ± 0.0347 | 0.6447 ± 0.0416 |
| Delta rule | 25,740 | 1.0000 ± 0.0000 | 0.4896 ± 0.1165 | 0.6125 ± 0.1398 |
| Gated delta | 25,740 | 1.0000 ± 0.0000 | 0.6780 ± 0.0955 | 0.3864 ± 0.1146 |

**Table 4** (`results/panel_b_per_seed.csv`): per-seed `L`, `ACC`, and `F`.

| Model | Seed | L | ACC | F |
|---|---:|---:|---:|---:|
| Linear additive | 0 | 1.0000 | 0.3741 | 0.7511 |
| Linear additive | 1 | 1.0000 | 0.6146 | 0.4625 |
| Linear additive | 2 | 1.0000 | 0.5463 | 0.5445 |
| GLA decay | 0 | 1.0000 | 0.4890 | 0.6133 |
| GLA decay | 1 | 1.0000 | 0.4234 | 0.6919 |
| GLA decay | 2 | 1.0000 | 0.4758 | 0.6290 |
| Delta rule | 0 | 1.0000 | 0.3657 | 0.7611 |
| Delta rule | 1 | 1.0000 | 0.5969 | 0.4838 |
| Delta rule | 2 | 1.0000 | 0.5061 | 0.5926 |
| Gated delta | 0 | 1.0000 | 0.6474 | 0.4231 |
| Gated delta | 1 | 1.0000 | 0.6016 | 0.4781 |
| Gated delta | 2 | 1.0000 | 0.7850 | 0.2580 |

**Panel B findings**

- **Every mechanism learns each task perfectly, then forgets earlier ones.** `L = 1.0000 ± 0.0000` for all four rules: after 80 steps on a task, held-out query accuracy on that task is 100%. After the final task, however, `ACC` is only 0.4627–0.6780 and `F` is 0.3864–0.6447. The accuracy matrices show the pattern directly: for example, `delta_rule` seed 0 falls from 1.000 on task 0 at $j=0$ to 0.044 at $j=4$ and 0.000 at $j=5$, while the most recently trained task is always 1.000.
- **Gated delta has the best means in Panel B, but rank uncertainty is large.** `gated_delta` achieves the highest mean `ACC` (0.6780 ± 0.0955) and lowest mean `F` (0.3864 ± 0.1146), with per-seed `ACC` 0.6016–0.7850 and `F` 0.2580–0.4781. The other three mechanisms have overlapping SDs (linear additive `ACC` 0.5116 ± 0.1239, `F` 0.5860 ± 0.1487; delta rule 0.4896 ± 0.1165, 0.6125 ± 0.1398; GLA decay 0.4627 ± 0.0347, 0.6447 ± 0.0416); with three seeds the ordering among them is directional, not separated.
- **In-context non-interference does not prevent weight-level forgetting.** The delta rule is essentially perfect on Panel A yet forgets as much as or more than the others in Panel B (`ACC` 0.4896, `F` 0.6125). In Panel B, error is driven by sequential gradient updates rotating the shared projections and head away from earlier tasks' disjoint key codes, not by interference inside the state; the state recurrence and the weights are distinct memory substrates.
- **Forgetting `F` must be read with `L` and `ACC`.** A model with a zero accuracy matrix has `L = ACC = 0` and also `F = 0` (verified in `tests/test_metrics.py`), indistinguishable from perfect retention if only `F` is reported. Here `F` is meaningful precisely because `L = 1.0000` for every mechanism and `ACC` differs.

## Reproduce

From the repository root (CPU CI installs the package and runs `pytest -q`):

```bash
python -m pip install -e memory_mechanisms/continual_memory_retention
cd memory_mechanisms/continual_memory_retention
python -m continual_memory_retention.cli --config configs/smoke.yaml --output results_smoke   # CPU smoke run, a few seconds
python -m continual_memory_retention.cli --config configs/full.yaml --output results         # CUDA if available, automatic CPU fallback
python -m pytest -q
```

`configs/full.yaml` requests `device: cuda` and silently falls back to CPU when CUDA is unavailable; the requested and actual devices, GPU name, torch/CUDA versions, Python, platform, seeds, parameter counts, indicative wall-clock seconds (labelled as not a benchmark), full config snapshot, and a SHA-256 `code_pin` of source, config, project, and test files are written to `results/manifest.json` and verified after writing. Outputs: [panel_a_overlap_summary.csv](results/panel_a_overlap_summary.csv), [panel_a_overlap_per_seed.csv](results/panel_a_overlap_per_seed.csv), [panel_a_retention_by_age.csv](results/panel_a_retention_by_age.csv), [panel_b_summary.csv](results/panel_b_summary.csv), [panel_b_per_seed.csv](results/panel_b_per_seed.csv), [panel_b_accuracy_matrix.csv](results/panel_b_accuracy_matrix.csv), the three PNG figures, and [manifest.json](results/manifest.json). The study reports accuracy, retention, and forgetting metrics only; wall-clock timings in the manifest are indicative run metadata, not a performance claim.

## Limitations

- **Synthetic orthonormal codes.** Keys, values, and roles are fixed mutually orthogonal vectors with a deterministic QR basis; 44 key codes in $d = 64$ fit comfortably, but the wrapper's learned projections are not constrained to preserve orthogonality. The near-perfect delta-rule results therefore show what these mechanisms learn under a favourable orthogonal geometry, not behavior on correlated natural-language keys or capacity-saturated states.
- **Small, controlled scale.** Two layers without MLP, $d = 64$, 150 Panel A steps (batch 64) and 80 Panel B steps per task (batch 64), three seeds, fixed state size $d \times d$, sequences of length 108 and 12. Panel A overlaps 0.25/0.75 test interpolation only; Panel B uses six tasks and a short horizon. `gla_decay` shows high seed variance at age 5 and all Panel B SDs are broad, so small mean differences should not be over-interpreted.
- **Panel B is a deliberately simplified weight-level test.** Disjoint input key codes without task identifiers isolate weight interference, but the model may fit fixed key→value mappings through either its state readout or its weights; the benchmark measures the resulting sequential fine-tuning failure, not a natural-language continual-learning system. No replay, regularization, or parameter isolation baselines are included.
- **Mechanism vs. training recipe.** All mechanisms share learning rate, optimizer reset policy, gradient clipping, and initialization of gate biases (decay gate bias 3.0, write gate bias 0.0); different schedules might shift the decay–recency tradeoff of `gla_decay` or reduce forgetting in Panel B.
- **Implementation note.** The chunked associative scan is algebraically identical to the sequential recurrence, and unit tests compare scan vs. sequential outputs and gradients in `float64`; tiny floating-point rounding differences remain. `state_step` remains the canonical one-step definition.

## Citation

If you use this study, cite the published methods it implements and the continual-learning metrics:

- A. Katharopoulos, A. Vyas, N. Pappas, F. Fleuret. "Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention." *ICML*, 2020. (linear-attention additive outer-product memory)
- I. Schlag, K. Irie, J. Schmidhuber. "Linear Transformers Are Secretly Fast Weight Programmers." *ICML*, 2021. (delta-rule fast-weight updates)
- S. Yang, B. Wang, Y. Shen, R. Panda, Y. Kim. "Gated Linear Attention Transformers with Hardware-Efficient Training." *ICML*, 2024. (data-dependent scalar decay, GLA)
- S. Yang, J. Kautz, A. Hatamizadeh. "Gated Delta Networks: Improving Mamba2 with Delta Rule." *ICLR*, 2025. (gated delta rule)
- D. Lopez-Paz, M. Ranzato. "Gradient Episodic Memory for Continual Learning." *NeurIPS*, 2017. (final average accuracy and forgetting definitions)

Implementation: this directory (`continual_memory_retention`), clean-room PyTorch from the published equations above; MIT License. No external datasets or pretrained weights are used. If you cite the software itself, cite this repository and the specific results commit recorded in `results/manifest.json`.

## 中文摘要

本研究在同一 2 层无 MLP 包装器（$d=64$，固定正交键/值/角色嵌入，4 种机制参数量完全相同：Panel A 每个模型 26,260 参数，Panel B 25,740 参数）下比较四种状态递推更新规则，并区分两种互补的持续学习范式。**Panel A（上下文内状态保持与选择性覆写，3 seeds，重叠率 0–1）**：`delta_rule` 与 `gated_delta` 在所有重叠率与绑定年龄上均接近满分（最新值准确率 0.9997–1.0000，旧值误读 0.0000，age 5 未覆写键保留率 ≥0.9994；在此正交键设定下 `gated_delta` 并未优于 `delta_rule`）。`linear_additive` 对未覆写键保持极佳（overlap 0.0、age 0→5：0.9951→0.9916；overlap 1.0 未覆写键仍有 0.9959）但被覆写键干扰明显，overlap 1.0 时最新值准确率降至 0.7599 ± 0.0853，旧值误读率 0.2434 ± 0.0572。`gla_decay` 呈相反的“保留换新近”权衡：对未覆写键随年龄遗忘（overlap 0.0、age 0→5：0.8732±0.1201 → 0.6151±0.3165；种子间方差大，seed 2 仍保持约 0.99 而 seed 0/1 明显遗忘），但在 overlap 1.0 时最新值准确率达 0.9736 ± 0.0236、旧值误读率降至 0.0338 ± 0.0284。**Panel B（6 个不相交键集合任务顺序微调，无任务 ID、无回放，每任务 80 步，3 seeds）**：所有机制在每个任务刚学完时均达完美学习准确率 L = 1.0000 ± 0.0000，但全部任务结束后最终平均准确率 ACC 仅 0.4627–0.6780、遗忘 F 为 0.3864–0.6447；`gated_delta` 平均最优（ACC 0.6780 ± 0.0955，F 0.3864 ± 0.1146）但种子间波动大（ACC 0.6016–0.7850），其余三种机制置信区间重叠。`delta_rule` 在 Panel A 的精确无干扰并不能阻止 Panel B 的权重级灾难性遗忘（ACC 0.4896 ± 0.1165，F 0.6125 ± 0.1398），说明状态级与权重级持续学习是不同问题；同时 F 必须与 L、ACC 联合报告，因为未学习的零准确率模型同样给出 F = 0。完整数值、图片与哈希校验见 `results/` 与本 README 的结果表。
