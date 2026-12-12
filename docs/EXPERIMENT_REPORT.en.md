# Experiment Report & Engineering Postmortem

**English** | [中文](EXPERIMENT_REPORT.md) | [Back to README](../README.en.md)

This document details the full 2×2 experimental design, statistical tests, error and trajectory breakdowns, training dynamics, and single-GPU Windows engineering postmortem for **Tiny Agentic RL** on the Final-200 Clean benchmark.

---

## 1. Experimental Design

### 1.1 Controlled 2×2 Grid

| | SFT | SFT + GRPO |
|---|---|---|
| **Qwen3-0.6B** | 68/200 | 78/200 |
| **Qwen3-1.7B** | 80/200 | **97/200** |

All four configurations share the exact same data splits, hyperparameters, and deterministic evaluation protocol. The only manipulated variables are **model scale** and **whether online GRPO follows SFT**.

### 1.2 Protocol & Statistical Definitions

- **Data splits**: SFT 800/200, GRPO 1000/50, Final-200 Clean 200 tasks; `audit_splits()` enforces zero `task_id` overlap between training and Final-200.
- **Deterministic evaluation**: **greedy** (`do_sample=false`), seed 42, 8192 total context, 1024 observation tokens, 128 tokens per tool call, max 36 turns.
- **Strict success**: terminal result is `gold_purchase` **and** `reward_valid=true`. `partial_alternative_purchase` does not count toward strict success but contributes to mean reward.
- **Statistical tests**: exact paired McNemar test per task; 20,000-sample bootstrap 95% CI for mean-reward deltas; Wilson 95% CI per configuration.
- **Base model note**: The 200-task grid includes only the four SFT/GRPO runs. The base model does not follow the `<tool_call>` protocol (near-zero strict is structural); Task #2449 in [README](../README.en.md) serves as a single-episode qualitative illustration of protocol acquisition.

### 1.3 Why Expand from 50 to 200 Tasks: A Textbook Small-Sample False Negative

An initial 50-task pilot yielded `1.7B SFT 19/50` vs `1.7B GRPO 18/50`, creating the illusion that GRPO had zero effect. However, 50 tasks produced only 7 discordant pairs—leaving paired tests severely underpowered. Expanding to 200 tasks flipped the result to **97 vs 80 (p = 0.0033)**, underscoring why this report insists on confidence intervals and paired tests rather than raw point percentages.

---

## 2. Main Results & Full 6-Pair Statistical Table

### 2.1 Four Configurations

| Configuration | Strict | 95% Wilson CI | Mean Reward |
|---|---:|---:|---:|
| Qwen3-0.6B SFT | 68/200 = 34.0% | [27.8%, 40.8%] | +0.0021 |
| Qwen3-0.6B SFT + GRPO | 78/200 = 39.0% | [32.5%, 45.9%] | +0.1269 |
| Qwen3-1.7B SFT | 80/200 = 40.0% | [33.5%, 46.9%] | +0.1040 |
| **Qwen3-1.7B SFT + GRPO** | **97/200 = 48.5%** | **[41.7%, 55.4%]** | **+0.2468** |

### 2.2 Paired Comparisons

"Later only" and "earlier only" count the two directions of discordant pairs tested by McNemar.

| Comparison (before → after) | Later Only | Earlier Only | McNemar p | Mean Reward Δ [95% CI] |
|---|---:|---:|---:|---:|
| 0.6B SFT → 0.6B GRPO | 18 | 8 | 0.0755 | +0.125 [+0.039, +0.213] |
| 1.7B SFT → 1.7B GRPO | 24 | 7 | **0.0033** | +0.143 [+0.057, +0.229] |
| 0.6B SFT → 1.7B SFT | 31 | 19 | 0.1189 | +0.102 [−0.006, +0.213] |
| 0.6B GRPO → 1.7B GRPO | 34 | 15 | **0.0094** | +0.120 [+0.010, +0.231] |
| 0.6B GRPO → 1.7B SFT | 24 | 22 | 0.8830 | −0.023 [−0.132, +0.089] |
| 0.6B SFT → 1.7B GRPO | 40 | 11 | **5.7e−5** | +0.245 [+0.140, +0.352] |

Key takeaways:
- **1.7B RL gain is solid**: 24 GRPO-only wins vs 7 SFT-only wins (p = 0.0033), backed by mean reward.
- **0.6B strict gain is directional**: 18 vs 8 (p = 0.0755), while continuous mean reward already clears zero.
- **Scaling alone is not significant; scaling + RL is**: `1.7B SFT vs 0.6B SFT` is 31 vs 19 (p = 0.1189), whereas `1.7B GRPO vs 0.6B GRPO` is 34 vs 15 (p = 0.0094).
- **0.6B GRPO matches 1.7B SFT**: 78 vs 80 (24 vs 22, p = 0.883), directly supporting RL as a substitute for parameter count under this budget.

---

## 3. Deep Dive 1: Does RL Help 0.6B?

**Conclusion: Yes—positive signal is present, but strict significance is power-limited at n = 200; "not significant" must not be misread as "no effect."**

1. **Strict count**: 68 → 78 (+10 tasks / +5.0 pt), 18 GRPO-only vs 8 SFT-only, p = 0.0755.
2. **Mean reward**: +0.125 with bootstrap 95% CI `[+0.039, +0.213]`, cleanly **excluding 0**.
3. **Statistical power**: With 26 discordant pairs, post-hoc power at the observed effect size is only **≈0.43**. Confirming strict significance at this effect size requires roughly **500–700 tasks** (~3 h per configuration at 16–17 s/task).

---

## 4. Deep Dive 2: Scaling with Model Capacity

### 4.1 Interaction Point Estimates & CIs

| Metric | 0.6B | 1.7B | Difference (1.7B − 0.6B) |
|---|---:|---:|---:|
| Strict gain | +10 (+5.0 pt) | +17 (+8.5 pt) | +7 pt, bootstrap 95% CI `[0, +10]` |
| Mean-reward gain | +0.125 | +0.143 | +0.018, 95% CI `[−0.119, +0.155]` |
| Near-miss rescue rate | 6/55 = 10.9% | 12/54 = **22.2%** | **≈2.0×** |
| Wrong-purchase rescue rate | 11/72 = 15.3% | 11/62 = 17.7% | 1.16× |

Neither DiD interaction term strictly clears zero at n = 200, so "larger models benefit more from RL" is strong directional evidence rather than a proven scaling law.

### 4.2 Mechanism: Pushing Near-Misses Over the Line

| SFT Failure Mode | Rescued by GRPO (0.6B) | Rescued by GRPO (1.7B) |
|---|---:|---:|
| Wrong purchase | 11/72 = 15.3% | 11/62 = 17.7% |
| Wrong variant (near-miss) | 6/55 = 10.9% | 12/54 = **22.2%** |
| Reward unverifiable | 1/4 | 1/3 |
| Repeat loop | 0/1 | 0/1 |

1.7B rescues near-misses at **~2× the rate** of 0.6B, whereas completely wrong purchases remain difficult for both. GRPO primarily converts "almost-right" trajectories into exact purchases—an advantage that grows when base capacity places more trajectories near the boundary.

### 4.3 Boundary of "RL Substitutes for Parameters"

Under this task and budget, **0.6B SFT + GRPO (78/200, mean +0.127) matches 1.7B SFT (80/200, mean +0.104, p = 0.883)** at ~1/3 the inference parameters. However, this compares "add RL" vs "add parameters", not "3× SFT data/steps at equal compute" vs "add RL"—the iso-compute SFT control remains the highest-priority follow-up experiment.

---

## 5. Deep Dive 3: Behaviour & Error Structure

### 5.1 Outcome Composition

| Metric | 0.6B SFT | 0.6B GRPO | 1.7B SFT | 1.7B GRPO |
|---|---:|---:|---:|---:|
| `gold_purchase` | 68 | 78 | 80 | **97** |
| `wrong_purchase` | 72 | 56 | 62 | **52** |
| `wrong_variant` (partial) | 55 | 60 | 54 | **47** |
| Other (unverifiable / loop / limit) | 5 | 6 | 4 | 4 |
| Mean turns on success | 7.96 | 7.12 | 7.71 | **7.04** |
| Finished in ≤6 turns | 7 | 68 | 20 | **83** |
| Hit `max_turns = 36` | 0 | 0 | 0 | 0 |

- **1.7B GRPO reduces both wrong purchases (62 → 52) and wrong variants (54 → 47)** without introducing protocol failures.
- **0.6B GRPO cuts wrong purchases (72 → 56) while wrong variants rise (55 → 60)**, reflecting partial progress that stalls before strict conversion.

### 5.2 More Decisive, Not Blind Buying

1.7B GRPO compresses typical trajectories by skipping redundant `Features` / `Description` loops:
- **≤6-turn fast group (83 tasks)**: 42 gold (**50.6%**), 21 wrong purchases, 19 near-misses;
- **8-turn group (85 tasks)**: 36 gold (**42.4%**), 25 wrong purchases, 21 near-misses.

### 5.3 Asymmetric Failure Sets

- Among 120 tasks failed by 1.7B SFT, GRPO rescues **24** (11/62 wrong purchases, 12/54 near-misses).
- Among 103 tasks failed by 1.7B GRPO, SFT solves only **7** (5/52 wrong purchases, 2/47 near-misses).

---

## 6. Deep Dive 4: Training Dynamics (Why the Reward Curve Looks Flat)

| 1.7B GRPO Training Metric (250 Steps) | Value |
|---|---:|
| OLS slope | +0.042 reward / 100 steps, 95% CI `[−0.088, +0.084]` |
| First 50 vs last 50 steps | −0.100 vs −0.043, Mann-Whitney p = 0.620 |
| Spearman(step, reward) | +0.059, p = 0.355 |
| Zero-variance groups | 8.8% |
| Per-step reward SD | ≈0.46 |
| Completion length (first 20 → last 20) | 177 → 169 tokens |
| Policy entropy (first 20 → last 20) | 0.082 → 0.099 (no collapse) |
| Per-step time median / mean | 148 s / 227 s |
| Cumulative GPU compute | 15.76 h |
| Wall-clock time | ≈21.6 h (incl. one 5 h hang) |

High per-step sampling variance (1 task × 8 rollouts, SD ≈ 0.46), temperature-0.9 exploration vs greedy evaluation, sparse asymmetric penalties (−0.85 for wrong purchase), and 8.8% zero-gradient groups keep the training curve statistically flat even while greedy strict accuracy climbs by +17 tasks. **Always select checkpoints with held-out greedy evaluation, not training reward.**

---

## 7. Deep Dive 5: 117 Solvable vs. 83 All-Fail Tasks

Of the 200 benchmark tasks, **83 (41.5%) are failed by all four configurations**, leaving a union-solvable set of **117 tasks**:

| Configuration | Solved | Share of Solvable Set (n=117) | Exclusive Solves |
|---|---:|---:|---:|
| 0.6B SFT | 68 | 58.1% | 1 |
| 0.6B GRPO | 78 | 66.7% | 4 |
| 1.7B SFT | 80 | 68.4% | 4 |
| **1.7B GRPO** | **97** | **82.9%** | **9** |

### 7.1 Explicit Constraints & Instruction Length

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

All-fail (n = 83) vs all-succeed (n = 45) profile:

| Feature | All Fail (n=83) | All Succeed (n=45) |
|---|---:|---:|
| Mean option keys | 1.22 | 1.20 |
| Has price cap | 95.2% | 86.7% |
| Has brand constraint | 3.6% | 8.9% |
| Mean instruction length | 73.3 chars | 61.0 chars |

### 7.2 Top-Level Categories (n ≥ 6)

| Category | n | 0.6B SFT | 0.6B GRPO | 1.7B SFT | 1.7B GRPO |
|---|---:|---:|---:|---:|---:|
| Makeup / fragrance / beauty tools | 9 | 44.4% | 33.3% | 33.3% | 33.3% |
| Coffee / cereal / drinks | 8 | 50.0% | 50.0% | 37.5% | 62.5% |
| Instruments / guitar / piano | 6 | 16.7% | 16.7% | 33.3% | 33.3% |
| Home furniture | 6 | 16.7% | 33.3% | 50.0% | 50.0% |
| Women's shoes | 6 | 100.0% | 100.0% | 83.3% | 100.0% |
| Pet / pet food / supplies | 6 | 33.3% | 50.0% | 50.0% | 50.0% |

All-fail tasks are widely distributed across categories (makeup 5, baby 3, skincare 3, furniture 3, bedding 3, accessories 3, appliances 3, instruments 3, coffee 3, ...), pointing to long-tail retrieval, product metadata, or reward-boundary issues rather than a single broken category.

### 7.3 Four `reward_unverifiable` Tasks

Tasks **13679, 12128, 10467, 9819** score 0 across all four configurations under `reward_unverifiable`, capping maximum strict accuracy by ~2% and warranting first-priority audit.

---

## 8. Hyperparameters, Compute Cost & Software Stack

### 8.1 Hyperparameters

| Parameter | SFT | GRPO | Evaluation |
|---|---:|---:|---:|
| Total context (incl. observations) | 8192 | 8192 | 8192 |
| Max tokens per tool call | 128 | 128 | 128 |
| Max tool turns | Full teacher trajectory, chunked | 36 | 36 |
| Search observation budget | 1024 | 1024 | 1024 |
| Gradient micro-batch | 1 | 1 | Single inference |
| Gradient accumulation | 8 | 8 | — |
| Tasks per optimizer step | 8 windows | 1 task × 8 rollouts | — |
| Learning rate | 1e-4 | 1e-5 | — |
| Epochs / steps | 2 epochs (204 steps) | 250 steps | — |
| LoRA rank / alpha | 8 / 16 | Inherits SFT adapter | Loads adapter |
| Sampling temperature | — | 0.9 | greedy |
| KL beta / clip epsilon | — | 0 / 0.2 | — |

### 8.2 Compute Cost

| Stage | Scale | Recorded Metrics |
|---|---|---|
| SFT 1.7B | 204 updates (2 epochs, 814 windows/epoch) | loss 0.1543, token acc 0.9702 |
| GRPO 1.7B | 250 updates, 2,000 online trajectories | 15.76 h GPU compute; 21.6 h wall clock (incl. 5 h hang) |
| Final-200 eval | 4 configs × 200 tasks | ≈16–17 s/task, ≈1 h per config |

### 8.3 Software Stack

- **Measured run environment**: Windows 11, Python 3.13.5, `torch 2.7.1+cu128`, `transformers 4.57.3`, `trl 1.14.1`, `peft 0.16.0`, `datasets 4.8.4`.
- `requirements-training.txt` pins an interface-verified combination; run `python -X utf8 run.py --model ... check` after installation to confirm `rollout_func`, `env_mask`, and chunked SFT interfaces.
- **Python 3.11 is recommended**; Blackwell GPUs (RTX 5090) require CUDA 12.8+ PyTorch verified with `check --cuda-generate`.

---

## 9. Engineering Postmortem & Operational Notes

1. **Jinja2 template hang (data edge case, not a training deadlock)**:
   - A 5-hour stall was traced via `py-spy` to `Lexer.tokeniter (jinja2)` ← `render_template_string` ← `map_action_to_html (engine.py:91)`, triggered by malformed product options on ASIN `919989593603`. Resuming from `checkpoint-180` recovered cleanly (7 steps lost).
2. **CPython 3.13.5 interpreter crash**:
   - During the 50-task pilot, `Fatal Python error: _PyEval_EvalFrameDefault: Executing a cache.` occurred once (uncatchable by `try/except`); rerunning succeeded and the 200-task runs never hit it again. Python 3.11 and chunked result persistence are recommended.
3. **Checkpoint rotation**:
   - Keeping only `save_total_limit=2` discards mid-training checkpoints (e.g., steps 171–180). Raising the retention count costs only ~12–25 MB per LoRA checkpoint and enables mid-run analysis.
4. **Long-evaluation VRAM growth**:
   - Continuous 200-task evaluation grew reserved VRAM from ~12 GB to 31.6 GB due to KV-cache allocation, while latency stayed flat at 16–17 s/task (not a leak). Restarting the evaluation process every 50 tasks keeps comfortable headroom on 32 GB GPUs.
5. **Console encoding & offline tracking**:
   - Launch with `python -X utf8` on Windows to avoid console `UnicodeDecodeError`; pass `--swanlab-mode disabled` when running offline.
