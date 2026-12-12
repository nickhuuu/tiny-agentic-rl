# Experiment Report & Engineering Postmortem

**English** · [中文](EXPERIMENT_REPORT.md) · [Back to README](../README.en.md)

This report documents the 2×2 experimental design, full paired statistical tests, failure-mode and slice analyses, training dynamics, and single-GPU Windows operational findings for **Tiny Agentic RL** on Final-200 Clean.

---

## 1. Experimental Design & Evaluation Protocol

### 1.1 Controlled 2×2 Grid

| Model | LoRA SFT | LoRA SFT + Online GRPO |
|---|---:|---:|
| Qwen3-0.6B | 68/200 (34.0%) | 78/200 (39.0%) |
| Qwen3-1.7B | 80/200 (40.0%) | **97/200 (48.5%)** |

All four configurations use identical data splits, hyperparameters, and deterministic evaluation settings; only **model scale** and **whether online GRPO follows SFT** vary.

### 1.2 Protocol & Statistical Definitions

- **Data splits**: SFT 800/200, GRPO 1,000/50, Final-200 Clean 200 tasks; `audit_splits()` enforces zero `task_id` overlap across all five splits.
- **Deterministic evaluation**: `do_sample=False` (greedy decoding), `seed=42`, 8,192 total context, 1,024 observation token budget, 128 tokens per turn, max 36 turns.
- **Strict success**: requires `reward_type == "gold_purchase"`, `reward_valid == True`, and `purchase_success == True`. `partial_alternative_purchase` does not count as strict success but contributes to mean reward.
- **Statistical tests**: exact paired McNemar test per task; 20,000-sample bootstrap 95% CI for mean-reward deltas; Wilson 95% CI per configuration.
- **Base model scope**: Only the four SFT/GRPO configurations were evaluated on all 200 tasks; unadapted base models do not emit the `<tool_call>` wrapper (near-zero strict accuracy is structural).

### 1.3 50-Task Pilot vs. Full 200-Task Evaluation

An earlier 50-task pilot yielded `1.7B SFT 19/50` vs. `1.7B GRPO 18/50` with only 7 discordant pairs—severely underpowered for paired testing. Expanding to all 200 tasks shifted the paired result to **97 vs. 80** (`p = 0.0033`), illustrating the false-negative risk of interpreting small, underpowered subsets as evidence of zero effect.

---

## 2. Main Results & Full 6-Pair Statistical Table

### 2.1 Four Configurations

| Configuration | Strict Success | 95% Wilson CI | Mean Reward |
|---|---:|---:|---:|
| Qwen3-0.6B SFT | 68/200 (34.0%) | [27.8%, 40.8%] | +0.0021 |
| Qwen3-0.6B SFT + GRPO | 78/200 (39.0%) | [32.5%, 45.9%] | +0.1269 |
| Qwen3-1.7B SFT | 80/200 (40.0%) | [33.5%, 46.9%] | +0.1040 |
| **Qwen3-1.7B SFT + GRPO** | **97/200 (48.5%)** | **[41.7%, 55.4%]** | **+0.2468** |

### 2.2 Paired Comparisons (All 6 Pairs)

Source data: [docs/results/final200-summary.json](results/final200-summary.json).

| Comparison (before → after) | Later Only | Earlier Only | Exact McNemar p | Mean Reward Δ (95% Bootstrap CI) |
|---|---:|---:|---:|---:|
| 0.6B SFT → 0.6B GRPO | 18 | 8 | 0.0755 | +0.125 [+0.039, +0.213] |
| 1.7B SFT → 1.7B GRPO | 24 | 7 | **0.0033** | +0.143 [+0.057, +0.229] |
| 0.6B SFT → 1.7B SFT | 31 | 19 | 0.1189 | +0.102 [−0.006, +0.212] |
| 0.6B GRPO → 1.7B GRPO | 34 | 15 | **0.0094** | +0.120 [+0.010, +0.231] |
| 0.6B GRPO → 1.7B SFT | 24 | 22 | 0.8830 | −0.023 [−0.128, +0.084] |
| 0.6B SFT → 1.7B GRPO | 40 | 11 | **5.7e−5** | +0.245 [+0.140, +0.352] |

Key statistical takeaways:

- **Significant RL gain on 1.7B**: 24 vs. 7 discordant pairs (`p = 0.0033`) and `+0.143` mean reward (95% CI `[+0.057, +0.229]`).
- **Inconclusive strict test but positive continuous signal on 0.6B**: 18 vs. 8 (`p = 0.0755`), while mean-reward delta `+0.125` (95% CI `[+0.039, +0.213]`) excludes 0.
- **Scale difference reaches significance after GRPO**: `0.6B SFT → 1.7B SFT` is 31 vs. 19 (`p = 0.1189`), whereas `0.6B GRPO → 1.7B GRPO` is 34 vs. 15 (`p = 0.0094`).
- **No significant difference between 0.6B GRPO and 1.7B SFT does not establish equivalence**: 78 vs. 80 (24 vs. 22, `p = 0.8830`), with mean-reward delta `−0.023` and 95% CI `[−0.128, +0.084]`. No formal equivalence test (e.g., TOST) was run, so statistical equivalence is not established.

---

## 3. Analysis 1: Statistical Power on Qwen3-0.6B

In `0.6B SFT → 0.6B GRPO`, strict success increases by +10 tasks (+5.0 pp) with 26 discordant pairs (18 vs. 8). A post-hoc power estimate at the observed effect size is approximately **0.43**. Accordingly, `p = 0.0755` indicates insufficient power rather than proof of zero effect.

Based on post-hoc power calculations, evaluating on roughly **500–700 independent held-out tasks** (~3 h per configuration at 16–17 s/task) would substantially raise statistical power to test whether a strict-accuracy gain exists—without presupposing that a larger evaluation will reach significance, since post-hoc power estimates carry substantial variance.

---

## 4. Analysis 2: Model-Size × RL Interaction

### 4.1 Difference-in-Differences (DiD) Estimates

| Metric | Qwen3-0.6B | Qwen3-1.7B | Difference (1.7B − 0.6B) |
|---|---:|---:|---:|
| Strict gain | +10 tasks (+5.0 pp) | +17 tasks (+8.5 pp) | +7 tasks (+3.5 pp), bootstrap 95% CI `[0, +10]` tasks |
| Mean-reward gain | +0.125 | +0.143 | +0.018, 95% CI `[−0.119, +0.155]` |
| `partial_alternative_purchase` conversion | 6/55 (10.9%) | 12/54 (22.2%) | ~2.0× point ratio |
| `wrong_purchase` conversion | 11/72 (15.3%) | 11/62 (17.7%) | ~1.16× point ratio |

At `n = 200`, both interaction CIs include or touch 0, so larger RL gains at 1.7B remain a directional observation rather than a statistically confirmed interaction.

### 4.2 Conversion Conditioned on SFT Failure Mode

| SFT Failure Category | Converted to Gold (0.6B) | Converted to Gold (1.7B) |
|---|---:|---:|
| `wrong_purchase` | 11/72 (15.3%) | 11/62 (17.7%) |
| `partial_alternative_purchase` (wrong variant) | 6/55 (10.9%) | **12/54 (22.2%)** |
| `reward_unverifiable` | 1/4 | 1/3 |
| `repeat_loop` | 0/1 | 0/1 |

Observed near-miss conversion is roughly twice as high on 1.7B as on 0.6B, whereas `wrong_purchase` conversion is similar across both models. Note also that this study compares adding GRPO against increasing model size, not against scaling SFT data or steps under matched compute; an iso-compute SFT control is required to evaluate data-vs-RL budget allocation.

---

## 5. Analysis 3: Outcome Composition & Trajectory Behaviour

### 5.1 Terminal Outcomes

| Metric | 0.6B SFT | 0.6B GRPO | 1.7B SFT | 1.7B GRPO |
|---|---:|---:|---:|---:|
| `gold_purchase` | 68 | 78 | 80 | **97** |
| `wrong_purchase` | 72 | 56 | 62 | **52** |
| `partial_alternative_purchase` | 55 | 60 | 54 | **47** |
| Other (unverifiable / loop / limit) | 5 | 6 | 4 | 4 |
| Mean turns (success) | 7.96 | 7.12 | 7.71 | **7.04** |
| Finished in ≤6 turns | 7 | 68 | 20 | **83** |
| Hit `max_turns = 36` | 0 | 0 | 0 | 0 |

On 1.7B, GRPO reduces both `wrong_purchase` (62 → 52) and `partial_alternative_purchase` (54 → 47) without introducing protocol failures. On 0.6B, `wrong_purchase` drops (72 → 56) while `partial_alternative_purchase` rises (55 → 60).

### 5.2 Observational Association Between Turn Count and Accuracy

On 1.7B GRPO, episodes skip redundant `Features` / `Description` subpage visits more often:
- **≤6-turn episodes (n = 83)**: 42 `gold_purchase` (50.6%), 21 `wrong_purchase`, 19 `partial_alternative_purchase`;
- **8-turn episodes (n = 85)**: 36 `gold_purchase` (42.4%), 25 `wrong_purchase`, 21 `partial_alternative_purchase`.

Because intrinsic task difficulty may confound both trajectory length and success, this comparison is purely observational rather than causal; 21 wrong purchases still occur within ≤6 turns.

### 5.3 Asymmetry of Failure Sets

- Among 120 tasks failed by 1.7B SFT, 1.7B GRPO solves 24 (`wrong_purchase` 11/62, `partial_alternative_purchase` 12/54).
- Among 103 tasks failed by 1.7B GRPO, 1.7B SFT solves 7 (`wrong_purchase` 5/52, `partial_alternative_purchase` 2/47).

---

## 6. Analysis 4: GRPO Training Dynamics

| 1.7B GRPO Training Metric (250 Steps) | Observed Value |
|---|---:|
| OLS slope | +0.042 reward / 100 steps, 95% CI `[−0.088, +0.084]` |
| First 50 vs. last 50 steps mean | −0.100 vs. −0.043, Mann-Whitney `p = 0.620` |
| Spearman(step, reward) | +0.059, `p = 0.355` |
| Zero-variance groups | 8.8% |
| Per-step reward SD | ≈0.46 |
| Mean completion length (first 20 → last 20) | 177 → 169 tokens |
| Policy entropy (first 20 → last 20) | 0.082 → 0.099 (no collapse) |
| Per-step wall time median / mean | 148 s / 227 s |
| Cumulative GPU compute | 15.76 h |
| Wall-clock duration | ≈21.6 h (incl. one 5 h template stall) |

Statistically flat training rewards coexist with a +17 strict evaluation gain due to: (1) high sampling variance (1 task × 8 rollouts/step, SD ≈ 0.46), (2) `temperature=0.9` exploration vs. greedy evaluation, (3) asymmetric sparse penalties (`wrong_purchase = −0.85`), and (4) 8.8% zero-variance steps contributing zero gradient. Checkpoint selection should therefore rely on held-out greedy evaluation.

---

## 7. Analysis 5: Union-Solvable Set & Unsolved Task Slices

Across all four configurations, **83 tasks (41.5%) remain unsolved by every model**, leaving a union-solvable set of **117 tasks**:

| Configuration | Solved | Share of Solvable Set (n = 117) | Exclusive Solves |
|---|---:|---:|---:|
| 0.6B SFT | 68 | 58.1% | 1 |
| 0.6B GRPO | 78 | 66.7% | 4 |
| 1.7B SFT | 80 | 68.4% | 4 |
| **1.7B GRPO** | **97** | **82.9%** | **9** |

### 7.1 Explicit Task Attribute Slices (Observational)

| Slice | n | 1.7B GRPO Strict |
|---|---:|---:|
| 1 option key | 156 | 48.7% |
| 2 option keys | 41 | 46.3% |
| 3+ option keys | 3 | 66.7% |
| Short instruction (< 45 chars) | 19 | 52.6% |
| Medium instruction (45–75 chars) | 107 | 56.1% |
| Long instruction (≥ 75 chars) | 74 | 36.5% |
| Has price cap | 187 | 47.6% |
| No price cap | 13 | 61.5% |

Comparison of tasks unsolved by all four models (n = 83) vs. solved by all four (n = 45):

| Attribute | Unsolved by All 4 (n = 83) | Solved by All 4 (n = 45) |
|---|---:|---:|
| Mean option keys | 1.22 | 1.20 |
| Has price cap | 95.2% | 86.7% |
| Has brand requirement | 3.6% | 8.9% |
| Mean instruction length | 73.3 chars | 61.0 chars |

Option-key counts are nearly identical while unsolved tasks tend to have longer instructions (an observational slice difference rather than a controlled ablation), pointing toward retrieval recall, malformed product options, or reward boundary effects.

### 7.2 Top-Level Category Slices (n ≥ 6)

| Category | n | 0.6B SFT | 0.6B GRPO | 1.7B SFT | 1.7B GRPO |
|---|---:|---:|---:|---:|---:|
| Makeup / fragrance / beauty tools | 9 | 44.4% | 33.3% | 33.3% | 33.3% |
| Coffee / cereal / drinks | 8 | 50.0% | 50.0% | 37.5% | 62.5% |
| Instruments / guitar / piano | 6 | 16.7% | 16.7% | 33.3% | 33.3% |
| Home furniture | 6 | 16.7% | 33.3% | 50.0% | 50.0% |
| Women's shoes | 6 | 100.0% | 100.0% | 83.3% | 100.0% |
| Pet / pet food / supplies | 6 | 33.3% | 50.0% | 50.0% | 50.0% |

With only 6–9 tasks per category, these slices are exploratory only. Unsolved tasks are widely spread across categories (makeup 5, baby 3, skincare 3, home furniture 3, bedding 3, accessories 3, appliances 3, instruments 3, coffee 3, etc.), with no single category dominating failures.

### 7.3 Unverifiable-Reward Tasks

Tasks **13679**, **12128**, **10467**, and **9819** terminate as `reward_unverifiable` (score 0.0) across all four runs, lowering the strict-accuracy ceiling by ~2% and meriting first-priority data auditing.

---

## 8. Hyperparameters, Compute Cost & Software Stack

### 8.1 Hyperparameters

| Parameter | SFT | GRPO | Evaluation |
|---|---:|---:|---:|
| Total context (incl. observations) | 8,192 | 8,192 | 8,192 |
| Max tokens per turn (`--turn-tokens`) | 128 | 128 | 128 |
| Max tool turns (`--max-turns`) | Teacher trajectory, chunked | 36 | 36 |
| Search observation budget | 1,024 | 1,024 | 1,024 |
| Micro-batch size (`--batch-size`) | 1 | 1 | Single inference |
| Gradient accumulation steps | 8 | 8 | — |
| Samples per optimizer step | 8 windows | 1 task × 8 rollouts | — |
| Learning rate | 1e-4 | 1e-5 | — |
| Epochs / steps | 2 epochs (204 steps) | 250 steps | — |
| LoRA rank / alpha | 8 / 16 (`q/k/v/o_proj`) | Inherits SFT adapter | Loads adapter |
| Sampling temperature | — | 0.9 | greedy (`do_sample=False`) |
| KL beta / clip epsilon | — | 0.0 / 0.2 | — |

### 8.2 Compute Cost

| Stage | Scale | Recorded Metrics |
|---|---|---|
| SFT 1.7B | 204 updates (2 epochs, 814 windows/epoch) | loss 0.1543, token acc 0.9702 |
| GRPO 1.7B | 250 updates, 2,000 online trajectories | 15.76 h GPU compute; 21.6 h wall clock (incl. 5 h stall) |
| Final-200 eval | 4 configs × 200 tasks | ≈16–17 s/task, ≈1 h/config |

Median per-step GRPO time is 148 s (mean 227 s), with 34 steps exceeding 400 s due to long rollouts and occasional HTML page rendering overhead.

### 8.3 Software Environment Comparison

- **Measured run environment**: Windows 11, Python 3.13.5, `torch 2.7.1+cu128`, `transformers 4.57.3`, `trl 1.14.1`, `peft 0.16.0`, `datasets 4.8.4`.
- **Interface-verified lock pins**: [requirements-training.txt](../requirements-training.txt) specifies `trl==1.14.0`, `transformers==5.17.0`, `datasets==5.0.1`, `peft==0.21.0`, `swanlab==0.10.5`. Run `python -X utf8 run.py --model ... check` after setup to validate `rollout_func`, `env_mask`, and `chunked_nll`.

---

## 9. Engineering Postmortem & Operational Notes

1. **Jinja2 template stall (catalog data edge case)**: A 5-hour hang during GRPO was profiled with `py-spy` to `Lexer.tokeniter (jinja2)` ← `render_template_string` ← `map_action_to_html (engine.py:91)`, intermittently triggered by malformed `options` data on ASIN `919989593603`. Resuming from `checkpoint-180` recovered cleanly (7 steps lost).
2. **CPython 3.13.5 interpreter crash**: During the 50-task pilot, `Fatal Python error: _PyEval_EvalFrameDefault: Executing a cache.` occurred once (uncatchable via `try/except`); rerunning succeeded and the 200-task runs did not reproduce it. Python 3.11 and chunked result persistence are recommended.
3. **Checkpoint retention**: `save_total_limit=2` is fixed in `src/shopping_grpo/cli.py`, retaining only the latest two checkpoints plus `final`. Increasing retention costs ~12–25 MB per LoRA checkpoint and enables mid-run analysis.
4. **Reserved VRAM during continuous evaluation**: Across 200 consecutive tasks, reserved VRAM grew from ~12 GB to 31.6 GB due to KV-cache allocation while per-task latency remained stable (16–17 s/task). Restarting the evaluation process every 50 tasks preserves headroom on 32 GB GPUs.
5. **Windows console encoding & offline tracking**: Run with `python -X utf8` on Windows to prevent console `UnicodeDecodeError`, and pass `--swanlab-mode disabled` when running offline.
