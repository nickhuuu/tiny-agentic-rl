<div align="center">

<p align="center">
  <img src="docs/images/banner-workbench.png" alt="Tiny Agentic RL — LLM Post-Training (LoRA SFT -> Online Multi-Turn GRPO) & Live Visual Workbench" width="100%" />
</p>

<p align="center">
  <strong>Single-GPU LLM Post-Training &amp; Long-Horizon Agentic RL: Action-Only LoRA SFT, Online Multi-Turn GRPO (RLVR), and a Zero-Intrusion Remote GPU Workbench.</strong>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python_3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face Transformers" />
  <img src="https://img.shields.io/badge/TRL_%C2%B7_GRPOTrainer-4F46E5?style=for-the-badge&logo=huggingface&logoColor=white" alt="TRL GRPOTrainer" />
  <img src="https://img.shields.io/badge/PEFT_%C2%B7_LoRA-6366F1?style=for-the-badge" alt="PEFT LoRA" />
  <img src="https://img.shields.io/badge/Qwen3_0.6B_%7C_1.7B-7C3AED?style=for-the-badge" alt="Qwen3" />
  <img src="https://img.shields.io/badge/CUDA_%C2%B7_BF16_%C2%B7_SDPA-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA BF16 SDPA" />
  <img src="https://img.shields.io/badge/FastAPI_%C2%B7_SSE-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI SSE" />
  <img src="https://img.shields.io/badge/SwanLab-2563EB?style=for-the-badge" alt="SwanLab" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/LLM_Post--Training-1E293B?style=for-the-badge" alt="LLM Post-Training" />
  <img src="https://img.shields.io/badge/Action--Only_SFT-334155?style=for-the-badge" alt="Action-Only SFT" />
  <img src="https://img.shields.io/badge/Online_GRPO-4338CA?style=for-the-badge" alt="Online GRPO" />
  <img src="https://img.shields.io/badge/RLVR-0284C7?style=for-the-badge" alt="RLVR" />
  <img src="https://img.shields.io/badge/Multi--Turn_Agent_RL-0F766E?style=for-the-badge" alt="Multi-Turn Agent RL" />
  <img src="https://img.shields.io/badge/SQLite_BM25-003B57?style=for-the-badge&logo=sqlite&logoColor=white" alt="SQLite BM25" />
</p>

<p align="center">
  <a href="https://nickhuuu.github.io/tiny-agentic-rl/"><img src="docs/images/btn-workbench-en.svg" width="224" height="54" alt="Launch Workbench" /></a>
  <a href="DEPLOY.md"><img src="docs/images/btn-deploy-en.svg" width="224" height="54" alt="GPU Deploy Guide" /></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#core-post-training-stack">Post-Training Stack</a> ·
  <a href="#live-visual-workbench">Visual Workbench</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#experimental-results">Results</a> ·
  <a href="#trajectory-analysis">Trajectory</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="docs/EXPERIMENT_REPORT.en.md">Full Report</a>
</p>

<p align="center">
  <a href="https://github.com/nickhuuu/tiny-agentic-rl/actions/workflows/pages.yml"><img src="https://github.com/nickhuuu/tiny-agentic-rl/actions/workflows/pages.yml/badge.svg" alt="CI & Pages Deploy" /></a>
  <a href="#experimental-results"><img src="https://img.shields.io/badge/Final--200%20Clean-48.5%25%20(%2B8.5%20pp)-0f766e?style=flat-square" alt="Final-200" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="MIT License" /></a>
</p>

</div>

> **Live Online Workbench** — Configure all SFT / GRPO / Evaluation parameters directly in your browser, inspect frozen Final-200 paired statistics & Task #2449 trajectories, and click **连接算力** to connect any local or cloud CUDA GPU server for real training. **[Open Live Workbench →](https://nickhuuu.github.io/tiny-agentic-rl/)**

---

## Overview

**Tiny Agentic RL** is an end-to-end, single-GPU **LLM post-training** and evaluation platform for long-horizon, multi-turn tool-use agents based on small language models (`Qwen3-0.6B` and `Qwen3-1.7B`). It implements a complete **Action-Only LoRA SFT → Online Multi-Turn GRPO (RLVR)** loop on a single 32 GB GPU, evaluated via a controlled 2×2 paired study on the frozen **Final-200 Clean** e-commerce benchmark inside **ShopSimulator v2.1** (Reward v3), and ships with a **zero-intrusion Web Workbench** ([Launch Online](https://nickhuuu.github.io/tiny-agentic-rl/)) capable of configuring hyperparameters and remotely driving any local or cloud GPU server.

The repository addresses three core research and systems goals:

1. **Small-Model Post-Training Behavior**: Quantifying how online multi-turn GRPO changes task completion, specification rescue, failure modes, and trajectory length after LoRA SFT establishes tool-call formatting on `0.6B` and `1.7B` models.
2. **Minimal Single-GPU RL Infrastructure**: Running 8,192-token multi-turn rollouts, token-level observation masking (`-100` / `env_mask`), and deterministic terminal reward verification without WSL, vLLM, Ray, bitsandbytes, or checkpoint weight merging.
3. **Full-Stack Visual Control & Experiment Tracking**: Exposing 100% of CLI training, self-check, evaluation, real-time `nvidia-smi` GPU telemetry, and horizontal run comparison through an online web workbench connected to any remote GPU backend via FastAPI + SSE.

---

## Core Post-Training Stack

<p align="center">
  <img src="docs/images/post-training-rlvr-flow.png" alt="LLM Post-Training Pipeline Flowchart: Action-Only LoRA SFT -> Online Multi-Turn GRPO (RLVR) -> Paired Evaluation" width="100%" />
</p>

> **Engineering Scope (LLM Post-Training / RLVR / Multi-Turn Agent RL)** — Every capability below corresponds directly to tested production code in [`src/shopping_grpo/`](src/shopping_grpo/) and [`workbench/`](workbench/):

| Post-Training Pillar | Implemented Algorithm & Systems Technique | Primary Outcome / Verification |
|---|---|---|
| **Supervised Fine-Tuning (LoRA SFT)** | Action-only `-100` label masking, sliding-window trajectory chunking (`8,192` ctx, single-supervision guarantee), `chunked_nll`, PEFT LoRA (`r=8, α=16` on `q/k/v/o`), BF16 + SDPA + non-reentrant gradient checkpointing | Establishes strict `<tool_call>` schema adherence on Qwen3 (`0.6B`: 34.0%, `1.7B`: 40.0% strict on Final-200) |
| **Online Multi-Turn Policy Optimization (GRPO / RLVR)** | Custom TRL `GRPOTrainer` `rollout_func`, token-level `env_mask` (`1` policy / `0` env observation), group-relative advantage (`1 task × G=8` rollouts/step), PPO-style clipped objective (`ε=0.2`), reference-free KL option (`β=0`), verifiable deterministic terminal utility (`Reward v3`, zero LLM judge) | `Qwen3-1.7B` improves **40.0% → 48.5%** (`+8.5 pp`, McNemar `p = 0.0033`), mean reward **`+0.143`** (95% CI `[+0.057, +0.229]`), solving **82.9%** of union-solvable tasks |
| **Interactive Agent Simulator & Protocol** | In-process `ShopSimulator v2.1` via Flask `test_client` (zero port / zero vLLM / zero Ray), SHA-256 verified 19 MB catalog + SQLite multi-field BM25 index, Observation v2 token-budget projector (`1,024` tok), strict JSON tool parser & 3-strike action guard | Deterministic zero-port multi-turn interaction (agent loop cap `max_turns=36`, simulator terminal cap `max_steps=35`) with explicit single-slot lease release & `ShopProtocolError` fault isolation |
| **Evaluation, Tracking & Visual Workbench** | Zero-overlap 5-split audit (`2,250` disjoint tasks), greedy Final-200 paired evaluation (McNemar exact test, Wilson & 20k Bootstrap 95% CIs), SwanLab integration, zero-intrusion FastAPI + SSE Web Workbench with live GPU telemetry & horizontal run comparison | Automated unit, CLI↔UI full-parameter contract, and FastAPI/SSE tests run in GitHub Actions CI (`pytest`); zero modification to core training code |

**Why Online GRPO (RLVR) instead of Critic-Based PPO or Offline DPO?**
- **vs. PPO**: Dropping the separate value/critic network saves substantial VRAM and optimization complexity, allowing full 8,192-token multi-turn rollouts on a single 32 GB GPU while normalizing advantages within each `G=8` task group.
- **vs. Offline DPO**: Multi-turn tool use is inherently interactive—each shop observation depends on the model's on-policy query and click history. Online GRPO samples directly from the live simulator and optimizes against deterministic verifiable terminal rewards (`Reward v3`), avoiding offline distribution shift and LLM-judge reward hacking.

---

## Live Visual Workbench

<p align="center">
  <img src="docs/images/workbench-fullstack-flow.png" alt="Full-Stack Zero-Intrusion Remote GPU Workbench Architecture: GitHub Pages Cockpit <-> FastAPI/SSE Bridge <-> run.py Engine" width="100%" />
</p>

Unlike a read-only static mockup, the hosted workbench at **[https://nickhuuu.github.io/tiny-agentic-rl/](https://nickhuuu.github.io/tiny-agentic-rl/)** is an **interactive remote GPU workbench** backed by a zero-intrusion FastAPI bridge ([`workbench/server.py`](workbench/server.py)):

- **Unified 5-Step Cockpit**: `01 Data & Masking` → `02 Model & VRAM Budget` → `03 LoRA SFT` → `04 Online GRPO` → `05 Live Monitor, Experiment Comparison, Final-200 & Trajectory Replay`.
- **100% Backend CLI Coverage**: Every subcommand (`prepare-env`, `check`, `sft`, `grpo`, `evaluate`) and every hyperparameter in [`src/shopping_grpo/cli.py`](src/shopping_grpo/cli.py) is controllable from the UI (with workbench-recommended defaults aligned to the 1.7B recipe and full override support), hard pre-flight validation (blocking GRPO when `--sft-adapter` is missing or `(batch_size × grad_accum) % num_generations != 0`), and exact PowerShell/Bash CLI export.
- **Remote Cloud & Local GPU Control**: Connect any CUDA+BF16 GPU server over HTTPS reverse proxy or SSH local tunnel (`ssh -N -L 8765:127.0.0.1:8765`) with mandatory `TUNELAB_TOKEN` protection on non-loopback hosts, Chrome/Edge Private Network Access (`PNA`) support, and `Last-Event-ID` resumable SSE streaming. See [DEPLOY.md](DEPLOY.md).
- **Task-Manager GPU Telemetry & Local Run Comparison**: Persistent bottom-left live `nvidia-smi` sparkline (utilization, VRAM, temperature, power; honest disconnected idle state when offline) plus automatic saving of live SFT / GRPO / Evaluate runs locally under gitignored `outputs/_workbench_runs/*.json` alongside frozen Final-200 reference summaries (`docs/results/final200-summary.json`), supporting overlay live curves, run renaming/notes, hyperparameter diff highlighting, and one-click parameter backfill.

### Workbench Screenshots

> *Note: Screenshots show the current Simplified Chinese workbench UI connected to a local 8 GB RTX 4060 test host (demonstrating live `nvidia-smi` telemetry and the built-in low-VRAM warning for `Qwen3-1.7B` 8K). Benchmark & baseline comparison views display the frozen Final-200 summary until live runs complete. The language switch at the top applies to documentation.*

#### 1. Online GRPO Tuning Cockpit & Live GPU Monitor

![Step 04 Online GRPO & Reward v3 Tuning Cockpit with Live GPU Telemetry](docs/images/workbench-grpo.png)

<br />

#### 2. Horizontal Experiment Comparison & Final-200 Paired Statistics

| Horizontal Experiment Comparison (Overlay Curves & Hyperparameter Diff) | Final-200 Paired Benchmark (Wilson 95% CI & Bootstrap Forest Plot) |
| --- | --- |
| ![Step 05 Horizontal Experiment Comparison Cockpit](docs/images/workbench-compare.png) | ![Step 05 Final-200 Paired Statistical Benchmark Cockpit](docs/images/workbench-benchmark.png) |

---

## Highlights

- **Minimal single-GPU Agentic RL stack**: Built on `Transformers`, `PEFT` (LoRA `r=8, alpha=16` on `q_proj/k_proj/v_proj/o_proj`), and `TRL GRPOTrainer` with BF16, SDPA, and non-reentrant gradient checkpointing. Both training and evaluation operate directly on LoRA adapters in a single process on 32 GB VRAM.
- **Action-only masked, chunked SFT**: [data.py](src/shopping_grpo/data.py) supervises only teacher tool calls and `<|im_end|>` EOS tokens while masking prompts and tool observations with `-100`. Long trajectories split into sliding windows carrying only the preceding `(action, observation)` pair as masked context so every action is supervised exactly once.
- **On-policy multi-turn GRPO rollout with `env_mask`**: [rollout.py](src/shopping_grpo/rollout.py) implements TRL's `rollout_func` for serial on-policy sampling (`do_sample=True, top_k=0, top_p=1.0`), preserving exact sampled token IDs across turns without re-tokenization and aligning `env_mask` (`1` for policy tokens, `0` for environment observations).
- **In-process, zero-port interactive environment**: [simulator.py](src/shopping_grpo/simulator.py) runs embedded ShopSimulator v2.1 through a Flask `test_client` inside the training process, backed by a local SQLite multi-field BM25 index—eliminating standalone HTTP servers and port management.
- **Deterministic verifiable rewards & fault isolation**: ShopSimulator Reward v3 provides deterministic terminal utility without an LLM judge. Strict success requires `reward_type == "gold_purchase"`, `reward_valid == True`, and `purchase_success == True`. Policy violations (malformed JSON, unterminated calls, 3 consecutive action-guard rejections) receive fixed negative rewards, whereas infrastructure mismatches raise `ShopProtocolError`.
- **Leakage-free splits & paired statistical reporting**: `audit_splits()` verifies zero `task_id` overlap across all five splits. Evaluation reports exact paired McNemar tests, Wilson 95% CIs, and 20,000-sample bootstrap 95% CIs.

---

## Architecture

### End-to-End Closed Loop

<p align="center">
  <img src="docs/images/architecture.png" alt="Single-GPU Agentic RL Architecture: Chunked LoRA SFT, Online Multi-Turn GRPO, In-Process ShopSimulator, and Paired Evaluation" width="100%" />
</p>

### Interactive Mermaid Flow (Web Workbench + Training Loop)

```mermaid
flowchart LR
    classDef stage fill:#f8fafc,stroke:#334155,stroke-width:1.4px,color:#0f172a
    classDef accent fill:#eef2ff,stroke:#4f46e5,stroke-width:1.6px,color:#0f172a
    classDef env fill:#f0fdfa,stroke:#0f766e,stroke-width:1.5px,color:#0f172a
    classDef ui fill:#f5f3ff,stroke:#6366f1,stroke-width:1.5px,color:#0f172a

    UI["Web Workbench (GitHub Pages)<br/>5-Step Cockpit · Live GPU · Run Compare"]:::ui <-->|"HTTPS / SSH Tunnel + Token<br/>Thin FastAPI + Resumable SSE"| API["Zero-Intrusion Bridge<br/>workbench/server.py -> run.py"]:::ui
    API -.->|"Isolated Subprocess<br/>Zero Core Modification"| B
    API -.->|"Isolated Subprocess"| C
    API -.->|"Isolated Subprocess"| E

    A["Frozen Splits (Zero Overlap)<br/>SFT 800/200 · GRPO 1000/50<br/>Final-200 Clean"]:::stage --> B["Stage 1: Chunked LoRA SFT<br/>BF16 + LoRA (r=8, alpha=16)<br/>Action-Only Supervision (-100 Mask)"]:::stage
    B --> C["Stage 2: Online Multi-Turn GRPO<br/>TRL GRPOTrainer (rollout_func + env_mask)<br/>1 Task x 8 Rollouts / Step · beta=0"]:::accent
    C <-->|"In-Process Flask test_client<br/>Zero Port · No vLLM / Ray"| D["Embedded ShopSimulator v2.1<br/>SQLite Multi-Field BM25<br/>Observation v2 · Tool Schema v2"]:::env
    D -->|"Deterministic Terminal Utility<br/>Reward v3 (No LLM Judge)"| C
    C --> E["Stage 3: Deterministic Eval<br/>Greedy (seed=42) · Max 36 Turns<br/>Exact McNemar & Bootstrap/Wilson CI"]:::stage
```

### Systems Design Trade-Offs

| Dimension | Typical Distributed Agent RL Stack | This Single-GPU Architecture |
|---|---|---|
| Platform | Multi-GPU Linux / 80–96 GB cluster | Windows 10/11 + single RTX 5090 32 GB (or any remote CUDA GPU via Workbench) |
| RL Orchestration | Distributed RL engine + Ray | HF Transformers + TRL `GRPOTrainer` (`rollout_func` + `env_mask`) |
| Rollout Inference | Standalone vLLM server + weight sync | In-process `model.generate()` serial on-policy sampling |
| Tuning & Memory | Full-parameter or multi-GPU sharding | BF16 + LoRA (`r=8, alpha=16`) + SDPA + gradient checkpointing |
| Simulator Interface | External HTTP service + worker pool | In-process Flask `test_client` with explicit single-slot lease release |
| Extra Tooling | WSL / vLLM / Ray / bitsandbytes / merging | None; adapters load directly for GRPO and evaluation |
| Control & Observability | CLI scripts + manual log parsing | Optional zero-intrusion FastAPI + SSE Web Workbench + persistent run comparison |
| Environment Assets | External endpoints or mutable data | Embedded 19 MB catalog; SHA-256 verified local SQLite BM25 index |

### Repository Layout

```text
tiny-agentic-rl/
├── run.py                          # Unified CLI (prepare-env / check / sft / grpo / evaluate)
├── pyproject.toml                  # Package metadata and pytest configuration
├── environment.json                # Frozen ShopSimulator v2.1 + Reward v3 SHA-256 manifest
├── requirements-training.txt       # Interface-verified training dependency pins
├── requirements-simulator.txt      # Embedded simulator runtime dependencies
├── requirements-workbench.txt      # Lightweight FastAPI / Uvicorn web workbench dependencies
├── DEPLOY.md                       # Local GPU, cloud HTTPS proxy & SSH tunnel deployment guide
├── src/shopping_grpo/              # Core post-training & evaluation engine (zero-intrusion boundary)
│   ├── cli.py                      # SFT / GRPO / Evaluate / Check orchestration
│   ├── data.py                     # Split loading, zero-overlap audit (audit_splits), chunked SFT
│   ├── protocol.py                 # Qwen3 non-thinking tool transcript codec & strict parser
│   ├── rollout.py                  # On-policy serial multi-turn GRPO rollout & env_mask alignment
│   ├── simulator.py                # SHA-256 verification, SQLite indexing, in-process Flask client
│   ├── tracking.py                 # SwanLab experiment tracking callback
│   └── environment/                # Action guards, Observation v2 projection, Tool v2 mapping
├── workbench/                      # Thin zero-intrusion FastAPI adapter (subprocesses + SSE + store)
│   ├── server.py                   # REST API, TUNELAB_TOKEN guard, PNA/CORS, Last-Event-ID SSE
│   ├── schemas.py                  # Typed Pydantic schemas covering 100% of cli.py arguments
│   ├── specs.py                    # nvidia-smi GPU telemetry, VRAM estimator, CLI builder & log parser
│   └── store.py                    # Persistent experiment archive & archived baseline catalog
├── frontend/                       # Zero-build 5-step Web Workbench (served by FastAPI & GitHub Pages)
│   ├── index.html                  # Unified 5-step shell
│   ├── app.css                     # Neutral greyscale + single Indigo design system (dark & light)
│   ├── adapter.js                  # Same-origin auto-detect, remote HTTPS/SSH transport & VRAM parity
│   ├── app.js                      # 5-step cockpit, live GPU monitor & horizontal experiment comparison
│   └── static-data.js              # Frozen repo stats & trajectories exported for GitHub Pages
├── scripts/
│   └── export_static_data.py       # Rebuilds frontend/static-data.js from checked-in data & docs
├── .github/workflows/pages.yml     # Zero-build GitHub Pages deployment workflow
├── data/                           # Frozen splits (sft / grpo / evaluation)
├── environments/ShopSimulator/     # Embedded ShopSimulator v2.1 and 19 MB compressed catalog
├── docs/
│   ├── EXPERIMENT_REPORT.md        # Full statistical analysis & postmortem (Chinese)
│   ├── EXPERIMENT_REPORT.en.md     # Full statistical analysis & postmortem (English)
│   ├── make_figures.py             # Reproducible figure-generation script from checked-in JSON
│   ├── results/                    # Final-200 evaluation summary JSON
│   ├── trajectories/               # Verbatim Task #2449 three-stage transcripts
│   └── images/                     # Banner, SVG CTA buttons, RLVR & full-stack flowcharts, screenshots
└── tests/
    ├── test_pipeline.py            # CPU unit tests for parser, SFT masks, rollout, and split overlap
    ├── test_workbench_contract.py  # 100% CLI↔UI parameter parity, VRAM parity & UI static guards
    └── test_workbench_api.py       # FastAPI auth, PNA, subprocess orchestration, SSE & run store tests
```

---

## Experimental Results

<p align="center">
  <img src="docs/images/results-overview.png" alt="Final-200 Clean 2x2 Main Experimental Results Overview" width="100%" />
</p>

### Evaluation Protocol

All four configurations (`0.6B / 1.7B` × `SFT / SFT+GRPO`) share identical splits (SFT 800/200, GRPO 1000/50, Final-200 Clean 200 tasks), hyperparameters, and deterministic evaluation: `greedy` decoding (`do_sample=False`), `seed=42`, 8,192 total context, 1,024 observation token budget, 128 tokens per turn, and at most 36 turns. Base models were not evaluated across all 200 tasks because they do not emit the required `<tool_call>` wrapper (near-zero strict accuracy is structural).

### 2×2 Main Results (Final-200 Clean, n = 200)

| Configuration | Strict Success | 95% Wilson CI | Mean Reward | Mean Turns (Success) | Finished in ≤6 Turns |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B SFT | 68/200 (34.0%) | [27.8%, 40.8%] | +0.0021 | 7.96 | 7 |
| Qwen3-0.6B SFT + GRPO | 78/200 (39.0%) | [32.5%, 45.9%] | +0.1269 | 7.12 | 68 |
| Qwen3-1.7B SFT | 80/200 (40.0%) | [33.5%, 46.9%] | +0.1040 | 7.71 | 20 |
| **Qwen3-1.7B SFT + GRPO** | **97/200 (48.5%)** | **[41.7%, 55.4%]** | **+0.2468** | **7.04** | **83** |

### Paired Statistical Comparisons

| Comparison (before → after) | Later Only | Earlier Only | Exact McNemar p | Mean Reward Δ (95% Bootstrap CI) |
|---|---:|---:|---:|---:|
| 0.6B SFT → 0.6B GRPO | 18 | 8 | 0.0755 | +0.125 [+0.039, +0.213] |
| 1.7B SFT → 1.7B GRPO | 24 | 7 | **0.0033** | +0.143 [+0.057, +0.229] |
| 0.6B SFT → 1.7B SFT | 31 | 19 | 0.1189 | +0.102 [−0.006, +0.212] |
| 0.6B GRPO → 1.7B GRPO | 34 | 15 | **0.0094** | +0.120 [+0.010, +0.231] |
| 0.6B GRPO → 1.7B SFT | 24 | 22 | 0.8830 | −0.023 [−0.128, +0.084] |
| 0.6B SFT → 1.7B GRPO | 40 | 11 | **5.7e−5** | +0.245 [+0.140, +0.352] |

### Statistical Interpretation & Scope

1. **Statistically significant GRPO gain on 1.7B**: Strict successes increase from 80 to 97 (+8.5 pp; 24 vs. 7 discordant pairs; McNemar `p = 0.0033`), alongside a `+0.143` mean-reward gain (95% CI `[+0.057, +0.229]`). Across the 117 tasks solved by at least one configuration, 1.7B GRPO solves **97/117** (82.9%) while reducing both wrong purchases (62 → 52) and wrong variants (54 → 47).
2. **Positive continuous signal on 0.6B, power-limited strict test**: Strict success rises by 10 tasks (+5.0 pp; 18 vs. 8; `p = 0.0755`), which does not reach `alpha = 0.05`, whereas the continuous mean-reward delta `+0.125` (95% CI `[+0.039, +0.213]`) excludes 0. With only 26 discordant pairs (post-hoc power ≈ 0.43 at the observed effect), `p = 0.0755` is inconclusive rather than evidence of zero effect.
3. **Model-size × RL interaction is not statistically significant at n = 200**: The difference in strict gain between 1.7B and 0.6B is +7 tasks (+3.5 pp), and the mean-reward difference-in-differences is `+0.018` (95% CI `[−0.119, +0.155]`). Conditioned on SFT failure mode, observed conversion of `partial_alternative_purchase` (wrong variant) to `gold_purchase` is **22.2%** (12/54) on 1.7B vs. **10.9%** (6/55) on 0.6B, while `wrong_purchase` conversion is comparable (17.7% vs. 15.3%).
4. **No significant difference between 0.6B GRPO and 1.7B SFT does not imply equivalence**: Observed scores are close (78 vs. 80 strict; mean reward `+0.1269` vs. `+0.1040`; McNemar `p = 0.8830`), but the 95% CI on mean-reward delta spans `[−0.128, +0.084]` and no formal equivalence test (e.g., TOST) was performed. Formal equivalence is therefore not established.
5. **Shorter episodes vs. higher accuracy is observational**: On 1.7B GRPO, average turns on successful episodes drop from 7.71 to 7.04; episodes terminating in ≤6 turns achieve 50.6% strict accuracy (42/83) vs. 42.4% (36/85) for 8-turn episodes. Because latent task difficulty may confound both turn count and accuracy, this is an observational association rather than a causal effect, and 21 wrong purchases still occur within ≤6 turns.
6. **Flat training reward alongside greedy evaluation gains**: Across 250 steps of 1.7B GRPO, training reward exhibits no statistically significant trend (first 50 steps −0.100 vs. last 50 steps −0.043, Mann-Whitney `p = 0.620`; per-step SD ≈ 0.46; 8.8% zero-variance groups), while held-out greedy accuracy increases by 17 tasks. Under sparse asymmetric rewards (`+1.0` / `−0.85`) and `temperature=0.9` exploration, training reward is suited to monitoring policy entropy stability (0.082 → 0.099) and zero-variance rates rather than checkpoint selection.

> See [docs/EXPERIMENT_REPORT.en.md](docs/EXPERIMENT_REPORT.en.md) for the 50-task pilot false-negative analysis, profiling of the 83 unsolved tasks, category slices, full training costs, and engineering postmortem.

---

## Trajectory Analysis

<p align="center">
  <img src="docs/images/trajectory-overview.png" alt="Final-200 Task #2449 Three-Checkpoint Trajectory Case Study: Base Qwen3-1.7B, LoRA SFT, and Online GRPO" width="100%" />
</p>

The figure above compares three `Qwen3-1.7B` checkpoints on Final-200 **Task #2449** (*small-pack condensed milk: 10–15 g per pack, ~15 packs, price ≤ ¥10*) under identical environment state and greedy decoding:

- **Base Qwen3-1.7B**: Emits semantically relevant search JSON without the `<tool_call>` wrapper, terminating on turn 1 with `invalid_tool_call` (reward −0.65).
- **+ LoRA SFT**: Adheres to the multi-turn tool schema across 8 turns, but issues a broad query (`炼乳 小份装`) and purchases a 350 g jar (¥15), ending in `wrong_purchase` (reward −0.85).
- **+ Online GRPO**: Incorporates explicit size constraints into the initial query (`小份装炼乳 10-15g 15包`), locates the 13 g × 15 SKU (¥8), selects the matching option, checks the description, and purchases on turn 6 with `gold_purchase` (reward +1.00).

> This single-task trace is a qualitative illustration of behavioral differences across stages rather than population-level or causal proof. Verbatim JSON transcripts are checked in under `docs/trajectories/task-2449-{base,sft,grpo}.json`.

---

## Quick Start

### Option A. Launch the Visual Workbench (Online or Local GPU)

```powershell
# 1. Install lightweight web workbench dependencies (inside your training env)
python -m pip install -r requirements-workbench.txt

# 2. Start the thin FastAPI backend (set TUNELAB_TOKEN when exposing remotely)
python -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765
```

- **Same machine**: Open `http://127.0.0.1:8765/` — the UI auto-connects to your local GPU.
- **Remote cloud GPU**: Open **[https://nickhuuu.github.io/tiny-agentic-rl/](https://nickhuuu.github.io/tiny-agentic-rl/)**, click **`连接算力`**, and enter your HTTPS backend URL or SSH tunnel (`http://127.0.0.1:8765`) + `TUNELAB_TOKEN`. Full instructions in [DEPLOY.md](DEPLOY.md).

### Option B. Direct CLI Workflow

#### 1. Environment Setup & Local Weights

**Python 3.11** is recommended (`pyproject.toml` requires `>=3.11`). Blackwell GPUs (such as RTX 5090) require a CUDA 12.8+ PyTorch build. Because `run.py` sets `HF_HUB_OFFLINE=1`, `--model` must point to a local directory containing model weights and tokenizer files.

```powershell
git clone https://github.com/nickhuuu/tiny-agentic-rl.git
Set-Location .\tiny-agentic-rl

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1. Install a CUDA 12.8 PyTorch build matching your GPU driver
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128

# 2. Install training and embedded simulator dependencies
python -m pip install -r requirements-training.txt
python -m pip install -r requirements-simulator.txt

# 3. Download Qwen3-0.6B / Qwen3-1.7B locally (weights are not bundled)
$ModelPath06 = '.\models\Qwen3-0.6B'
$ModelPath17 = '.\models\Qwen3-1.7B'

# 4. Verify catalog SHA-256, unpack, and build local SQLite BM25 index
python -X utf8 run.py prepare-env

# 5. Run preflight checks (interfaces, disjoint splits, real CUDA generation, teacher replay)
python -X utf8 run.py --model "$ModelPath17" check --audit-sft --cuda-generate --simulator
```

Base models: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (also available via [ModelScope](https://modelscope.cn/models/Qwen/Qwen3-1.7B)).

#### 2. Full Pipeline (Qwen3-1.7B Example)

`Qwen3-0.6B` uses the identical recipe—replace `$ModelPath17` with `$ModelPath06` and choose separate output directories. To enable SwanLab tracking, drop `--swanlab-mode disabled` (or select `local` / `cloud`) and pass `--swanlab-project`.

```powershell
# Stage 1: LoRA SFT (2 epochs, lr=1e-4, 8,192 context)
python -X utf8 run.py --model "$ModelPath17" sft `
  --output outputs/sft-17b `
  --epochs 2 --learning-rate 1e-4 `
  --batch-size 1 --gradient-accumulation-steps 8 `
  --context-tokens 8192 --turn-tokens 128 --observation-tokens 1024 `
  --lora-rank 8 --lora-alpha 16 --save-steps 25 `
  --swanlab-mode disabled

# Stage 2: Online Multi-Turn GRPO (250 steps, 1 task x 8 rollouts/step, lr=1e-5)
python -X utf8 run.py --model "$ModelPath17" grpo `
  --sft-adapter outputs/sft-17b/final --output outputs/grpo-17b `
  --context-tokens 8192 --turn-tokens 128 --max-turns 36 --observation-tokens 1024 `
  --batch-size 1 --gradient-accumulation-steps 8 --num-generations 8 `
  --learning-rate 1e-5 --temperature 0.9 --beta 0.0 --epsilon 0.2 `
  --epochs 1 --max-steps 250 --save-steps 10 `
  --swanlab-mode disabled

# Stage 3: Deterministic greedy evaluation on Final-200 Clean (exclusive output creation)
python -X utf8 run.py --model "$ModelPath17" evaluate `
  --split final --adapter outputs/grpo-17b/final `
  --context-tokens 8192 --turn-tokens 128 --max-turns 36 --observation-tokens 1024 `
  --output outputs/grpo17b-final200.json
```

#### 3. Smoke Test, Checkpoint Resume & Unit Tests

```powershell
# 1-step end-to-end smoke test
python -X utf8 run.py --model "$ModelPath17" sft `
  --max-steps 1 --output outputs/sft-smoke --swanlab-mode disabled
python -X utf8 run.py --model "$ModelPath17" grpo `
  --max-steps 1 --sft-adapter outputs/sft-smoke/final `
  --output outputs/grpo-smoke --swanlab-mode disabled

# Resume GRPO (keep original --output and hyperparameters; checkpoint dir must contain trainer_state.json)
python -X utf8 run.py --model "$ModelPath17" grpo `
  --sft-adapter outputs/sft-17b/final --output outputs/grpo-17b `
  --resume-from-checkpoint outputs/grpo-17b/checkpoint-180 `
  --context-tokens 8192 --turn-tokens 128 --max-turns 36 --observation-tokens 1024 `
  --batch-size 1 --gradient-accumulation-steps 8 --num-generations 8 `
  --learning-rate 1e-5 --temperature 0.9 --beta 0.0 --epsilon 0.2 `
  --epochs 1 --max-steps 250 --save-steps 10 `
  --swanlab-mode disabled

# Run CPU unit, contract, and workbench API tests (no GPU required)
pytest

# Regenerate both documentation figures from checked-in JSON artefacts (requires matplotlib)
python docs/make_figures.py
```

> Non-empty `--output` directories are rejected unless `--resume-from-checkpoint` is specified. `save_total_limit=2` is currently fixed in `src/shopping_grpo/cli.py`, and `--max-new-tokens` is accepted as an alias for `--turn-tokens`.

---

## Reproducibility

This repository distinguishes three levels of reproducibility:

1. **Frozen environment, catalog & split integrity (SHA-256 verified)**: `prepare-env` and `embedded_factory()` verify the commit hash in `environments/ShopSimulator/EMBEDDED_SOURCE.json`, the catalog SHA-256, and five frozen simulator runtime files before execution; `audit_splits()` enforces zero `task_id` overlap across training, validation, and Final-200 Clean.
2. **Deterministic evaluation & figure generation**: Evaluation fixes `do_sample=False`, `seed=42`, context/turn caps, and deterministic Reward v3; `docs/make_figures.py` deterministically rebuilds both figures from `docs/results/final200-summary.json` and `docs/trajectories/task-2449-*.json`. (Minor floating-point boundary drift may still occur across different CUDA/PyTorch builds or GPU architectures.)
3. **Training reproducibility (stochastic / procedural)**: Online GRPO involves `temperature=0.9` sampling, GPU kernel nondeterminism (BF16 / TF32 / SDPA), and single-seed execution (`seed=42`). Retraining reproduces the training procedure and pipeline, not bit-identical checkpoints or exact per-task outcomes.

**Software stack note**: Reported Final-200 runs were measured on Windows 11, Python 3.13.5, `torch 2.7.1+cu128`, `transformers 4.57.3`, `trl 1.14.1`, `peft 0.16.0`, and `datasets 4.8.4`. [requirements-training.txt](requirements-training.txt) pins an interface-verified combination; run `check` after installation to validate `rollout_func`, `env_mask`, and `chunked_nll`. Python 3.11 is recommended to avoid an intermittent CPython 3.13.5 interpreter crash observed during long evaluation (see [docs/EXPERIMENT_REPORT.en.md](docs/EXPERIMENT_REPORT.en.md)).

---

## Limitations & Future Work

### Limitations

- **Single-seed training and evaluation**: Results reflect single runs at `seed=42` without multi-seed training variance or sampling variance estimates.
- **Statistical power at n = 200**: Sample size limits power for the 0.6B strict comparison (`p = 0.0755`), the size × RL interaction, and formal equivalence testing.
- **No iso-compute SFT scaling control**: Current experiments compare adding online GRPO against increasing model scale, rather than comparing online GRPO against expanding SFT data or steps under matched compute.
- **Environment edge cases & checkpoint retention**: Four tasks (`13679`, `12128`, `10467`, `9819`) terminate as `reward_unverifiable` across all four runs (capping strict accuracy by ~2%), and `save_total_limit=2` prevents retrospective inspection of mid-training checkpoints.

### Future Work

1. **Audit unsolved and unverifiable tasks**: Inspect gold-product reachability, option-page formatting, and BM25 retrieval recall across the four `reward_unverifiable` tasks and the 83 tasks unsolved by all configurations.
2. **Increase evaluation sample size**: Evaluate on a larger held-out set (post-hoc estimates suggest 500–700 tasks) to improve statistical power for testing 0.6B strict differences and model-size interactions without presupposing significance.
3. **Add an iso-compute SFT control**: Compare expanded 0.6B SFT training against 0.6B SFT + GRPO under matched GPU hours.
4. **Reduce GRPO gradient variance**: Increase distinct tasks per optimizer step while holding total rollouts constant (e.g., 4 tasks × 8 rollouts with `gradient_accumulation_steps=2`) and measure effects on zero-variance group frequency (currently 8.8%).

---

## Acknowledgements, License & Citation

### Acknowledgements

- Base language models from the Qwen team: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).
- Training pipeline built on [Hugging Face Transformers](https://github.com/huggingface/transformers), [TRL](https://github.com/huggingface/trl), and [PEFT](https://github.com/huggingface/peft).

### Licensing

- Original code and documentation in this repository are released under the [MIT License](LICENSE).
- Qwen3 weights (not distributed in this repository) and Transformers / TRL / PEFT are licensed under Apache-2.0.

### Citation

```bibtex
@misc{tiny-agentic-rl,
  title  = {Tiny Agentic RL: Single-GPU Multi-Turn SFT and Online GRPO for Small Language Models},
  author = {nickhuuu},
  year   = {2026},
  url    = {https://github.com/nickhuuu/tiny-agentic-rl}
}
```
