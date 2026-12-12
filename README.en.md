# Tiny Agentic RL

**Single-GPU Long-Horizon Agentic RL for Small Language Models (LoRA SFT → Online Multi-Turn GRPO)**

**English** | [中文](README.md)

![OS](https://img.shields.io/badge/OS-Windows%2010%2F11-0078D4)
![GPU](https://img.shields.io/badge/GPU-Single%20RTX%205090%2032GB-76B900)
![Method](https://img.shields.io/badge/Post--Training-LoRA%20SFT%20%E2%86%92%20Online%20GRPO-7B61FF)
![Models](https://img.shields.io/badge/Models-Qwen3--0.6B%20%7C%201.7B-0EA5E9)
![Benchmark](https://img.shields.io/badge/Benchmark-Final--200%20Clean-F59E0B)
![License](https://img.shields.io/badge/License-MIT-22C55E)

---

## Project Overview (STAR)

- **S (Situation)**: Post-training long-horizon, multi-turn tool-use agents with online reinforcement learning typically requires multi-GPU Linux clusters, vLLM serving, Ray orchestration, and standalone environment microservices. Meanwhile, under a tight compute budget, rigorous paired evidence on **whether online RL still improves tiny models (0.6B / 1.7B) after SFT—and how those gains scale with model capacity**—remains scarce.
- **T (Task)**: Build a lightweight, deterministic, end-to-end reproducible **LoRA SFT → Online Multi-Turn GRPO** training and evaluation system that runs completely on a **single 32 GB consumer GPU (Windows + RTX 5090)**, and conduct a controlled 2×2 paired study on `Qwen3-0.6B` and `Qwen3-1.7B` over the frozen Final-200 Clean shopping benchmark.
- **A (Action)**:
  - **Lightweight single-GPU training stack**: Built on `HF Transformers + PEFT LoRA (r=8, α=16) + TRL GRPOTrainer (rollout_func + env_mask)` with BF16, SDPA, and gradient checkpointing—requiring no WSL, vLLM, Ray, bitsandbytes, or model merging;
  - **In-process, zero-port simulator**: Embedded ShopSimulator (Environment v2.1 / Reward v3) via an in-process Flask test client with SHA-256 verification over the catalog, runtime files, and disjoint train/eval splits;
  - **Rigorous statistical attribution**: Implemented unified tool-call protocol encoding, chunked sliding-window SFT, deterministic greedy evaluation, and paired exact McNemar tests alongside Wilson and 20,000-sample Bootstrap 95% CIs.
- **R (Result)**:
  - **Significant RL gain on 1.7B**: Strict task success jumps from **80/200 (40.0%) to 97/200 (48.5%, +8.5 pt, McNemar p = 0.0033)**, solving **82.9%** of all 117 union-solvable tasks;
  - **RL substitutes for parameter scale**: **0.6B SFT + GRPO (78/200, mean reward +0.127) statistically matches 1.7B SFT (80/200, p = 0.883)** at roughly 1/3 the inference parameter count;
  - **Capacity-dependent rescue mechanism**: 1.7B converts SFT near-misses (wrong variant) into gold purchases **~2× as often as 0.6B (22.2% vs 10.9%)**, while cutting average successful turns from 7.7 to 7.0 (≤6-turn completions jump from 20 to 83).

![Final-200 main results](docs/images/final200-results.png)

---

## Key Takeaways at a Glance

| Core Question | What the Data Shows |
|---|---|
| **Can RL improve small models on top of SFT?** | **Yes, with capacity-dependent returns.** On 1.7B, strict success climbs **80 → 97** (+17, McNemar **p = 0.0033**); on 0.6B, **68 → 78** (+10, p = 0.0755)—same direction with mean-reward 95% CI excluding 0, limited by statistical power (≈0.43) at n = 200. |
| **How does the RL gain scale with model size?** | **Point estimates favor larger capacity.** Mean-reward gain is `+0.125` (0.6B) vs `+0.143` (1.7B); mechanistically, 1.7B rescues near-misses into gold **~2× as often as 0.6B (22.2% vs 10.9%)**. |
| **Small model + RL, or swap to a bigger model?** | **Under this task and budget, 0.6B + GRPO matches 1.7B SFT.** 78 vs 80 (p = 0.883, statistically indistinguishable), mean reward `0.127` vs `0.104`, at ~1/3 the parameters. |
| **Why long-horizon shopping as the testbed?** | Combines **multi-turn planning** (6–10 tool calls: search, inspect, select options, verify, buy), **deterministic verifiable rewards** (Reward v3, no LLM judge), and **frozen reproducibility** (SHA-256 locked catalog and splits). |

> 📊 **Deep-Dive Report & Engineering Postmortem**: For all 6 paired tests, the 50-task pilot false-negative lesson, the 83 all-fail task & category audit, `py-spy` debugging of a Jinja2 template hang and CPython 3.13 crash, full hyperparameters and compute cost, read 👉 **[Experiment Report & Engineering Postmortem (docs/EXPERIMENT_REPORT.en.md)](docs/EXPERIMENT_REPORT.en.md)**.

---

## 1. Motivation & System Architecture

This project investigates two practical questions for Agentic RL under tight compute constraints:

1. **After SFT teaches the tool-call protocol, how much real gain does online GRPO add to tiny 0.6B / 1.7B models?**
2. **How does the RL benefit change with parameter scale?** Do 0.6B and 1.7B follow the same curve, or does extra capacity unlock stronger near-miss-to-gold conversion?

### 1.1 End-to-End Closed Loop

```mermaid
flowchart LR
    A["Frozen Task Splits\nSFT 800/200 · GRPO 1000/50\nFinal-200 Clean (Zero Overlap)"] --> B["Stage 1: Chunked LoRA SFT\nBF16 + LoRA (r=8, α=16)\nLearn Tool-Call Protocol"]
    B --> C["Stage 2: Online Multi-Turn GRPO\nTRL GRPOTrainer (rollout_func + env_mask)\n1 Task × 8 Rollouts / Step"]
    C <-->|"In-Process Flask Test Client\n(Zero Port / Zero Ray / Zero vLLM)"| D["Embedded ShopSimulator v2.1\nSQLite Multi-Field BM25\nObservation v2 + Tool Schema v2"]
    D -->|"Deterministic Terminal Utility\nReward v3 (No LLM Judge)"| C
    C --> E["Stage 3: Paired Greedy Eval\nFinal-200 · Seed 42 · Max 36 Turns\nMcNemar + Bootstrap/Wilson CI"]
```

### 1.2 Lightweight Single-GPU Design Choices

Instead of relying on heavy multi-GPU distributed RL infrastructure, the pipeline makes deliberate engineering trade-offs to run end-to-end on one 32 GB consumer GPU:

| Dimension | Typical Distributed Agent RL Stack | This Lightweight Single-GPU Architecture |
|---|---|---|
| Platform | Linux + multi-GPU / 80–96 GB cluster | **Windows 10/11 + Single RTX 5090 32 GB** |
| RL Trainer | Distributed RL engine + Ray | **HF Transformers + TRL `GRPOTrainer` (`rollout_func` + `env_mask`)** |
| Rollout Inference | Standalone vLLM server | **In-process `model.generate()`, serial multi-turn rollout** |
| Precision / Memory | Full-parameter / multi-GPU sharding | **BF16 + LoRA (r=8, α=16) + SDPA + Gradient Checkpointing** |
| Environment | External HTTP service + port binding | **In-process Flask test client, no listening port, zero network jitter** |
| Extra Dependencies | WSL / vLLM / Ray / bitsandbytes / merging | **None; evaluation loads LoRA adapters directly** |
| Reproducibility | External servers or mutable data | **19 MB compressed catalog shipped in-repo; SHA-256 verified SQLite index** |

---

## 2. Main Results & Mechanistic Analysis

### 2.1 2×2 Paired Grid (Final-200 Clean)

All four runs share identical data splits, hyperparameters, and deterministic evaluation (`greedy` decoding, seed 42, 8192 context, 128 tokens/turn, max 36 turns). Strict success requires terminal `gold_purchase` **and** `reward_valid=true`.

| Configuration | Strict Success | 95% Wilson CI | Mean Reward | Mean Turns (Success) | Finished in ≤6 Turns |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B SFT | 68/200 = 34.0% | [27.8%, 40.8%] | +0.0021 | 7.96 | 7 |
| Qwen3-0.6B SFT + GRPO | 78/200 = 39.0% | [32.5%, 45.9%] | +0.1269 | 7.12 | 68 |
| Qwen3-1.7B SFT | 80/200 = 40.0% | [33.5%, 46.9%] | +0.1040 | 7.71 | 20 |
| **Qwen3-1.7B SFT + GRPO** | **97/200 = 48.5%** | **[41.7%, 55.4%]** | **+0.2468** | **7.04** | **83** |

Selected paired comparisons (see [Experiment Report §3.2](docs/EXPERIMENT_REPORT.en.md) for all 6 pairs):

| Comparison (before → after) | Later Only | Earlier Only | McNemar p | Mean Reward Δ [95% CI] |
|---|---:|---:|---:|---:|
| 0.6B SFT → 0.6B GRPO | 18 | 8 | 0.0755 | +0.125 [+0.039, +0.213] |
| 1.7B SFT → 1.7B GRPO | 24 | 7 | **0.0033** | +0.143 [+0.057, +0.229] |
| 0.6B GRPO → 1.7B SFT | 24 | 22 | 0.8830 | −0.023 [−0.132, +0.089] |
| 0.6B SFT → 1.7B GRPO | 40 | 11 | **5.7e−5** | +0.245 [+0.140, +0.352] |

### 2.2 Mechanism: SFT Teaches Protocol; GRPO Pushes Near-Misses Over the Line

1. **Larger models rescue near-misses ~2× as effectively**:
   - Breaking down SFT failures, 1.7B GRPO converts "wrong variant (near-miss)" cases into `gold_purchase` at **12/54 = 22.2%**, versus **6/55 = 10.9%** on 0.6B; on completely wrong purchases, rescue rates are similar (17.7% vs 15.3%).
   - Online GRPO does not teach shopping from scratch—it **sharpens decision-making on trajectories that are already close to correct**.
2. **More decisive trajectories—not blind buying**:
   - 1.7B GRPO compresses typical paths from `search → open → select → Features → Prev → Description → Prev → Buy Now` to `search → open → select → Buy Now`.
   - Fast completions (≤6 turns) actually achieve a **higher** strict rate (**50.6%**, 42/83) than 8-turn runs (**42.4%**, 36/85), showing the policy learned to skip redundant browsing steps rather than buying recklessly.
3. **82.9% coverage of the solvable set**:
   - Across all 4 configurations, 117 of 200 tasks are solved by at least one model (83 are unsolved by all). On that solvable set, 1.7B GRPO already reaches **97/117 = 82.9%** (including 9 exclusive solves).

### 2.3 Full Trajectory Case Study: Base → LoRA SFT → Online GRPO

![The same shopping task across three checkpoints](docs/images/trajectory-2449.png)

On Final-200 Task #2449 (*small-pack condensed milk, 10–15 g × 15 packs, ≤ ¥10*) under identical environment and greedy decoding:

- **Base Qwen3-1.7B**: Emits semantically reasonable search JSON but omits the `<tool_call>` wrapper → `invalid_tool_call` in 1 turn. **It lacks protocol format, not domain knowledge.**
- **+ LoRA SFT**: Masters the 8-turn interaction loop but purchases a 350 g jar instead of 15 small packs → `wrong_purchase` (reward −0.85). **It learned how to call tools, not which SKU to buy.**
- **+ Online GRPO**: Encodes the size constraint directly in the search query (`小份装 10-15g 15包`), locates the 13 g × 15 pack (¥8), selects the right variant, verifies, and buys in 6 turns → `gold_purchase` (reward +1.00). **It learned the decision policy.**

### 2.4 Practical Engineering Insight: Flat Training Reward vs. Strong Eval Gains

Across 250 GRPO steps on 1.7B, the training reward curve is statistically flat (first 50 steps −0.100 vs last 50 steps −0.043, Mann-Whitney p = 0.620), yet greedy evaluation improves from 80 to 97. Four structural reasons explain this:

1. **Exploration noise dwarfs step-level signal**: 1 task × 8 rollouts per step yields a per-step SD ≈ 0.46;
2. **Sampling (T = 0.9) vs. greedy decoding**: GRPO raises probability mass on the highest-quality trajectory—masked in noisy sample averages, immediately realized under greedy decoding;
3. **Asymmetric sparse rewards**: `gold = +1.0` vs `wrong_purchase = −0.85` means a handful of exploratory wrong buys drag down the training mean;
4. **8.8% zero-variance groups**: Steps where all 8 rollouts receive identical rewards yield zero advantage gradient.

> **Takeaway**: In sparse-reward Agentic RL, **never use training reward curves for early stopping or checkpoint selection**. Use training logs only to detect entropy collapse or all-zero-variance groups, and select checkpoints via held-out greedy evaluation.

---

## 3. Project Structure

```text
tiny-agentic-rl/
├── run.py                          # Unified CLI (prepare-env / check / sft / grpo / evaluate)
├── pyproject.toml                  # Package metadata and pytest configuration
├── environment.json                # Frozen ShopSimulator v2.1 + Reward v3 SHA-256 contract
├── requirements-training.txt       # Training stack pins (TRL / Transformers / PEFT / Datasets / SwanLab)
├── requirements-simulator.txt      # Embedded simulator runtime dependencies
├── src/shopping_grpo/
│   ├── cli.py                      # SFT / GRPO / Evaluate / Check entry orchestration
│   ├── data.py                     # Split loading, disjoint audit (audit_splits), and chunked SFT windowing
│   ├── protocol.py                 # Qwen3 tool-call codec and strict parser
│   ├── rollout.py                  # Serial multi-turn on-policy GRPO rollout with env_mask alignment
│   ├── simulator.py                # SHA-256 verification, SQLite indexing, and in-process Flask client
│   ├── tracking.py                 # SwanLab experiment tracking callback
│   └── environment/                # Action guards, Observation v2 projection, Tool v2 mapping, manifest checks
├── data/
│   ├── sft/                        # 800 train / 200 validation teacher trajectories
│   ├── grpo/                       # 1000 train / 50 validation online RL task pools
│   └── evaluation/                 # Final-200 Clean frozen benchmark (zero train overlap)
├── environments/ShopSimulator/     # Embedded ShopSimulator v2.1 and 19 MB compressed catalog
├── docs/
│   ├── EXPERIMENT_REPORT.md        # Full experimental analysis & engineering postmortem (Chinese)
│   ├── EXPERIMENT_REPORT.en.md     # Full experimental analysis & engineering postmortem (English)
│   ├── make_figures.py             # Reproducible figure-generation script
│   ├── results/                    # Final-200 evaluation summary JSON
│   ├── trajectories/               # Task #2449 full three-stage transcripts
│   └── images/                     # README figures
└── tests/
    └── test_pipeline.py            # Unit tests for parser, SFT masks, multi-turn rollout, and split overlap
```

---

## 4. Quick Start

### 4.1 Environment Setup & Preflight Checks

**Python 3.11** is recommended (Blackwell GPUs such as RTX 5090 require a CUDA 12.8+ PyTorch build):

```powershell
git clone https://github.com/nickhuuu/tiny-agentic-rl.git
Set-Location .\tiny-agentic-rl

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1. Install CUDA 12.8 PyTorch build matching your driver
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128

# 2. Install training and simulator dependencies
python -m pip install -r requirements-training.txt
python -m pip install -r requirements-simulator.txt

# 3. Download base models locally (weights are not committed to the repo)
$ModelPath06 = '.\models\Qwen3-0.6B'
$ModelPath17 = '.\models\Qwen3-1.7B'

# 4. Verify catalog SHA-256, unpack, and build local SQLite BM25 index
python -X utf8 run.py prepare-env

# 5. Run full preflight checks (interfaces, disjoint splits, real CUDA generation, teacher replay)
python -X utf8 run.py --model "$ModelPath17" check --audit-sft --cuda-generate --simulator
```

Base models: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (or [ModelScope](https://modelscope.cn/models/Qwen/Qwen3-1.7B)).

### 4.2 Full Training & Evaluation Pipeline (Qwen3-1.7B Example)

0.6B uses the exact same recipe—simply swap `$ModelPath17` for `$ModelPath06` and change output directories:

```powershell
# Stage 1: LoRA SFT (2 epochs, lr=1e-4, 8192 context)
python -X utf8 run.py --model "$ModelPath17" sft `
  --output outputs/sft-17b `
  --epochs 2 --learning-rate 1e-4 `
  --batch-size 1 --gradient-accumulation-steps 8 `
  --context-tokens 8192 --max-new-tokens 128 --observation-tokens 1024 `
  --lora-rank 8 --lora-alpha 16 --save-steps 25 `
  --swanlab-mode disabled

# Stage 2: Online Multi-Turn GRPO (250 steps, 1 task × 8 rollouts/step, lr=1e-5)
python -X utf8 run.py --model "$ModelPath17" grpo `
  --sft-adapter outputs/sft-17b/final --output outputs/grpo-17b `
  --context-tokens 8192 --max-new-tokens 128 --max-turns 36 --observation-tokens 1024 `
  --batch-size 1 --gradient-accumulation-steps 8 --num-generations 8 `
  --learning-rate 1e-5 --temperature 0.9 --epochs 1 --max-steps 250 --save-steps 10 `
  --swanlab-mode disabled

# Stage 3: Deterministic Greedy Evaluation on Final-200 Clean
python -X utf8 run.py --model "$ModelPath17" evaluate `
  --split final --adapter outputs/grpo-17b/final `
  --context-tokens 8192 --max-new-tokens 128 --max-turns 36 --observation-tokens 1024 `
  --output outputs/grpo17b-final200.json
```

### 4.3 Smoke Test, Resume & Verification

```powershell
# 1-step end-to-end smoke test
python -X utf8 run.py --model "$ModelPath17" sft --max-steps 1 --output outputs/sft-smoke --swanlab-mode disabled
python -X utf8 run.py --model "$ModelPath17" grpo --max-steps 1 --sft-adapter outputs/sft-smoke/final --output outputs/grpo-smoke --swanlab-mode disabled

# Resume GRPO from a checkpoint
python -X utf8 run.py --model "$ModelPath17" grpo `
  --sft-adapter outputs/sft-17b/final --output outputs/grpo-17b `
  --resume-from-checkpoint outputs/grpo-17b/checkpoint-180 --swanlab-mode disabled

# Run CPU unit tests
pytest

# Regenerate both figures from checked-in artefacts (requires matplotlib)
python docs/make_figures.py
```

---

## 5. Limitations & Roadmap

**Current Limitations**:
- Single deterministic greedy evaluation per task (no multi-seed variance estimate);
- `n = 200` leaves the 0.6B strict test and the `size × RL` interaction near the statistical power boundary;
- No iso-compute control comparing "3× more SFT trajectories/steps on 0.6B" against "0.6B SFT + GRPO".

**Planned Next Steps**:
1. **Audit the 83 all-fail tasks & 4 `reward_unverifiable` cases**: Verify gold-product reachability and option-page integrity before tuning hyperparameters;
2. **Expand 0.6B evaluation to 500–600 tasks**: Resolve `p = 0.076` definitively (~3 h/config) and tighten the interaction CI;
3. **Add an iso-compute SFT scaling control**: Directly answer whether a small model benefits more from extra SFT data or online RL;
4. **Lower GRPO gradient variance**: Raise per-step distinct tasks from 1 to 4 (`4 tasks × 8 rollouts`, `grad_accum=2`) to reduce the 8.8% zero-variance steps.

---

## 6. Acknowledgements, License & Citation

### Acknowledgements

- Interactive e-commerce environment powered by [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator) (Environment v2.1 / Reward v3 / Observation v2 / Tool Schema v2).
- Base models built on [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0).
- Training pipeline built with [Hugging Face Transformers](https://github.com/huggingface/transformers), [TRL](https://github.com/huggingface/trl), and [PEFT](https://github.com/huggingface/peft).

### License

Released under the [MIT License](LICENSE). Third-party environments and base models remain subject to their respective licenses.

### Citation

```bibtex
@misc{tiny-agentic-rl,
  title  = {Tiny Agentic RL: Single-GPU Multi-Turn SFT and Online GRPO for Small Language Models},
  author = {nickhuuu},
  year   = {2026},
  url    = {https://github.com/nickhuuu/tiny-agentic-rl}
}
```
