<div align="center">

<p align="center">
  <img src="docs/images/banner-workbench.png" alt="Tiny Agentic RL — 单卡大模型后训练（LoRA SFT → 在线多轮 GRPO）与可视化远程训练工作台" width="100%" />
</p>

<p align="center">
  <strong>单卡大模型后训练与长程 Agentic RL：动作掩码 LoRA SFT、在线多轮 GRPO（RLVR）与零侵入远程 GPU 可视化工作台。</strong>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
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
  <a href="https://nickhuuu.github.io/tiny-agentic-rl/"><img src="docs/images/btn-workbench-zh.svg" width="224" height="54" alt="在线体验工作台" /></a>
  <a href="DEPLOY.md"><img src="docs/images/btn-deploy-zh.svg" width="224" height="54" alt="远程 GPU 部署" /></a>
</p>

<p align="center">
  <a href="#概述">概述</a> ·
  <a href="#核心后训练技术栈">后训练技术栈</a> ·
  <a href="#可视化训练工作台">可视化工作台</a> ·
  <a href="#系统架构">系统架构</a> ·
  <a href="#实验结果">实验结果</a> ·
  <a href="#轨迹案例分析">轨迹案例</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="docs/EXPERIMENT_REPORT.md">实验报告</a>
</p>

<p align="center">
  <a href="https://github.com/nickhuuu/tiny-agentic-rl/actions/workflows/pages.yml"><img src="https://github.com/nickhuuu/tiny-agentic-rl/actions/workflows/pages.yml/badge.svg" alt="CI 与 Pages 发布" /></a>
  <a href="#实验结果"><img src="https://img.shields.io/badge/Final--200%20Clean-48.5%25%20(%2B8.5%20pp)-0f766e?style=flat-square" alt="Final-200" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="MIT License" /></a>
</p>

</div>

> **在线可视化训练工作台** — 打开网页即可在线调好全部 SFT / GRPO / 评测超参、浏览冻结 Final-200 统计与 Task #2449 轨迹回放，点击右上角 **连接算力** 接入任意本机或云端 CUDA GPU 服务器即可直接开训。 **[立即打开在线工作台 →](https://nickhuuu.github.io/tiny-agentic-rl/)**

---

## 概述

**Tiny Agentic RL** 是一个面向小参数语言模型（`Qwen3-0.6B` / `Qwen3-1.7B`）的单卡 **LLM 后训练（Post-Training）** 与评测平台。项目在单张 32 GB GPU 上实现完整的 **动作掩码 LoRA SFT → 在线多轮 GRPO（RLVR）** 训练闭环，并在内置交互式电商环境 **ShopSimulator v2.1**（Reward v3）及冻结评测集 **Final-200 Clean** 上开展 2×2 控制变量配对实验；同时提供**零侵入式 Web 可视化训练工作台**（[在线访问](https://nickhuuu.github.io/tiny-agentic-rl/)），支持线上调参并远程连接任意本机或云端 GPU 服务器直接操控训练与横向对比。

项目聚焦三个核心研究与工程问题：

1. **小模型后训练收益量化**：在 SFT 建立多轮工具调用协议后，在线多轮 GRPO 在 `0.6B` 与 `1.7B` 模型上的严格成功率、规格修复率与轨迹长度变化特征。
2. **单卡轻量化 RL 基础设施**：在不依赖 WSL、vLLM、Ray、bitsandbytes 或权重合并的前提下，单进程实现 8,192 长上下文多轮采样、token 级掩码（`-100` / `env_mask`）与确定性终局奖励校验。
3. **全栈远程控制与实验管理**：通过零侵入 FastAPI + SSE 适配层，将 `cli.py` 全部命令与超参、实时 `nvidia-smi` 显卡监控与持久化实验横向对照整合为开箱即用的 Web 工作台。

---

## 核心后训练技术栈

<p align="center">
  <img src="docs/images/post-training-rlvr-flow.png" alt="大模型后训练算法流程图：动作掩码 LoRA SFT → 在线多轮 GRPO (RLVR) → 配对统计评测" width="100%" />
</p>

> **大模型后训练 / RLVR / Multi-Turn Agent RL 工程能力一览**（以下每一项均对应 [`src/shopping_grpo/`](src/shopping_grpo/) 与 [`workbench/`](workbench/) 中的实测代码）：

| 后训练模块 | 关键算法与系统实现 | 核心成效与验证 |
|---|---|---|
| **监督微调（LoRA SFT）** | 动作级 `-100` 标签掩码、8,192 上下文滑窗分块（每条动作仅监督一次）、`chunked_nll`、PEFT LoRA（`r=8, α=16`，注入 `q/k/v/o`）、BF16 + SDPA + 非重入梯度检查点 | 在 Qwen3 底座上稳定收敛严格 `<tool_call>` 协议（Final-200 严格成功率：`0.6B` 34.0%，`1.7B` 40.0%） |
| **在线多轮强化学习（GRPO / RLVR）** | 自定义 TRL `GRPOTrainer` `rollout_func`、token 级 `env_mask`（策略 token 置 `1` / 环境观察置 `0`）、组内相对优势（`1 题 × G=8` 条轨迹/步）、PPO 式比率裁剪（`ε=0.2`）、免参考前向 KL 选项（`β=0`）、确定性可验证终局奖励（`Reward v3`，无 LLM Judge） | `Qwen3-1.7B` 严格成功率从 **40.0% → 48.5%**（`+8.5 pp`，精确 McNemar `p = 0.0033`），平均奖励 **`+0.143`**（95% CI `[+0.057, +0.229]`），覆盖联合可解集 **82.9%** |
| **交互式环境与 Agent 协议** | 基于 Flask `test_client` 的进程内 `ShopSimulator v2.1`（免端口 / 免 vLLM / 免 Ray）、SHA-256 冻结 19 MB 商品库 + SQLite 多字段 BM25 检索、Observation v2 预算投影（`1,024` tok）、严格 JSON 解析器与 3 次连续违规守卫 | 支持确定性多轮交互（Agent 轮次上限 `max_turns=36`、模拟器终局步数上限 `max_steps=35`）、显式单槽租约释放与 `ShopProtocolError` 异常隔离 |
| **统计评测与全栈可视化工作台** | 五份切分 SHA-256 防泄露审计（2,250 题零重叠）、Final-200 2×2 配对统计（精确 McNemar、Wilson 与 20,000 次 Bootstrap 95% CI）、SwanLab 追踪、零侵入 FastAPI + SSE Web 工作台（实时显卡监控 + 横向实验对照） | 自动化单元测试、CLI↔前端全参数契约与 FastAPI/SSE 测试均接入 GitHub Actions CI（`pytest`），核心训练代码零改动 |

**为什么选择在线多轮 GRPO（RLVR），而非价值网络 PPO 或离线 DPO？**
- **相比 PPO**：GRPO 通过同一任务 `G=8` 组采样计算相对优势，省去独立的 Critic 价值网络显存开销，使 8K 长上下文多轮采样得以在单张 32 GB GPU 上跑通；
- **相比离线 DPO**：多轮工具交互中商店页面反馈强依赖模型当前的 on-policy 查询与点击路径。在线 GRPO 直接在进程内模拟器采样并以确定性可验证规则（`Reward v3`）打分，避免离线分布偏移与 LLM 裁判奖励作弊。

---

## 可视化训练工作台

<p align="center">
  <img src="docs/images/workbench-fullstack-flow.png" alt="全栈零侵入远程 GPU 训练工作台架构流程图：GitHub Pages 驾驶舱 ↔ FastAPI/SSE 桥接层 ↔ run.py 训练引擎" width="100%" />
</p>

托管在 **[https://nickhuuu.github.io/tiny-agentic-rl/](https://nickhuuu.github.io/tiny-agentic-rl/)** 的站点不是静态展示壳，而是**交互式远程 GPU 训练工作台**（由零侵入薄后端 [`workbench/server.py`](workbench/server.py) 驱动）：

- **统一 5 步驾驶舱**：`01 数据与掩码` → `02 模型与显存` → `03 监督微调 (SFT)` → `04 在线强化 (GRPO)` → `05 监控与基准评测`（实时监控 / 横向实验对照 / Final-200 基准 / Task #2449 轨迹回放）。
- **100% 后端 CLI 能力覆盖**：全部 5 条子命令（`prepare-env` / `check` / `sft` / `grpo` / `evaluate`）及所有超参均可在界面配置（工作台默认预设对齐 1.7B 主实验方案，所有参数均可自由覆盖），实时校验前置约束（缺 `--sft-adapter` 或 `(batch_size × grad_accum) % G != 0` 自动硬拦截），并支持导出 PowerShell / Bash CLI。
- **任意云端与本机 GPU 接入**：支持通过 HTTPS 反向代理或 SSH 本地隧道（`ssh -N -L 8765:127.0.0.1:8765`）连接具备 CUDA + BF16 的单卡 GPU 服务器，非回环远程访问强制要求 `TUNELAB_TOKEN` 口令鉴权，内置 Chrome/Edge Private Network Access（PNA）放行与 `Last-Event-ID` 断点续传 SSE。详见 [DEPLOY.md](DEPLOY.md)。
- **任务管理器级实时显卡监控与本地实验对照**：左下角常驻 `nvidia-smi` 实时利用率/显存/温度微监控卡（未连接时诚实待机，点击展开多曲线详情）；每次实机 SFT / GRPO / Evaluate 自动保存在 gitignored 的 `outputs/_workbench_runs/*.json`，可与冻结 Final-200 汇总基线（`docs/results/final200-summary.json`）做横向对照、叠加实机逐 step 收敛曲线、重命名与记录改进备注，以及一键回填参数继续迭代。

### 工作台实机截图

> *说明：以下截图实拍自本机 8 GB RTX 4060 联调环境（展示了实时 `nvidia-smi` 遥测与针对 `Qwen3-1.7B` 8K 的低显存超限预警）；基准与对比视图在完成实机训练前展示仓库冻结的 Final-200 汇总指标。*

#### 1. 在线强化 (GRPO) 调参驾驶舱与实时显卡监控

![Step 04 在线强化 GRPO 调参驾驶舱与左下角实时显卡监控](docs/images/workbench-grpo.png)

<br />

#### 2. 横向实验对照与 Final-200 配对统计驾驶舱

| 横向实验对照（叠加收敛曲线、差异参数高亮与档案备注） | Final-200 配对基准（Wilson 95% CI、Bootstrap 森林图与轨迹回放） |
| --- | --- |
| ![Step 05 横向实验对照驾驶舱](docs/images/workbench-compare.png) | ![Step 05 Final-200 基准与配对统计驾驶舱](docs/images/workbench-benchmark.png) |

---

## 核心特性

- **单卡轻量化 Agentic RL 训练栈**：基于 `Transformers`、`PEFT`（LoRA `r=8, alpha=16`，作用于 `q_proj/k_proj/v_proj/o_proj`）与 `TRL GRPOTrainer`，结合 BF16、SDPA 与非重入梯度检查点，在单进程单卡 32 GB 显存下完成 8,192 上下文多轮训练，评测阶段直接挂载 LoRA Adapter。
- **动作级掩码与滑窗分块 SFT**：[data.py](src/shopping_grpo/data.py) 仅对教师工具调用及 `<|im_end|>` 结束符计算交叉熵损失，环境观察与提示词统一置为 `-100`；轨迹超出上下文窗口时按滑窗切分，仅保留前一组 `(action, observation)` 作为掩码上下文，避免重复监督。
- **在线多轮 GRPO Rollout 与 `env_mask` 对齐**：[rollout.py](src/shopping_grpo/rollout.py) 通过 TRL `rollout_func` 接口执行纯 on-policy 串行多轮采样（`do_sample=True, top_k=0, top_p=1.0`），跨轮次保留原始采样 token ID 而不重新分词，并以 `env_mask`（模型动作 `1`、环境反馈 `0`）确保策略梯度仅作用于模型生成 token。
- **进程内免端口交互环境**：[simulator.py](src/shopping_grpo/simulator.py) 通过 Flask `test_client` 在训练进程内直接调用嵌入式 ShopSimulator v2.1，基于本地 SQLite 多字段 BM25 索引检索商品，无需独立 HTTP 服务与端口管理。
- **确定性终局奖励与异常隔离**：采用 ShopSimulator Reward v3 确定性终局效用（无需 LLM Judge），严格成功要求同时满足 `reward_type == "gold_purchase"`、`reward_valid == True` 与 `purchase_success == True`；策略级违规（格式错误、未闭合调用、连续 3 次动作守卫拦截）给予确定性负奖励，基础设施协议异常则直接抛出 `ShopProtocolError`。
- **防泄露切分与配对统计评测**：[data.py](src/shopping_grpo/data.py) 中的 `audit_splits()` 强制校验 5 个数据切分间 `task_id` 零重叠；评测报告逐题精确 McNemar 检验、Wilson 95% 置信区间与 20,000 次 Bootstrap 95% 置信区间。

---

## 系统架构

### 端到端数据与训练闭环

<p align="center">
  <img src="docs/images/architecture.png" alt="单卡 Agentic RL 核心架构图：LoRA SFT、在线多轮 GRPO、进程内 ShopSimulator 与配对统计评测" width="100%" />
</p>

### 全链路 Mermaid 交互流程图

```mermaid
flowchart LR
    classDef stage fill:#f8fafc,stroke:#334155,stroke-width:1.4px,color:#0f172a
    classDef accent fill:#eef2ff,stroke:#4f46e5,stroke-width:1.6px,color:#0f172a
    classDef env fill:#f0fdfa,stroke:#0f766e,stroke-width:1.5px,color:#0f172a
    classDef ui fill:#f5f3ff,stroke:#6366f1,stroke-width:1.5px,color:#0f172a

    UI["Web 工作台（GitHub Pages）<br/>五步驾驶舱 · 实时 GPU · 实验对照"]:::ui <-->|"HTTPS / SSH 隧道 + Token<br/>薄 FastAPI + 断点续传 SSE"| API["零侵入桥接层<br/>workbench/server.py -> run.py"]:::ui
    API -.->|"独立子进程调用<br/>零修改核心算法"| B
    API -.->|"独立子进程调用"| C
    API -.->|"独立子进程调用"| E

    A["Frozen Splits (Zero Overlap)<br/>SFT 800/200 · GRPO 1000/50<br/>Final-200 Clean"]:::stage --> B["Stage 1: Chunked LoRA SFT<br/>BF16 + LoRA (r=8, alpha=16)<br/>Action-Only Supervision (-100 Mask)"]:::stage
    B --> C["Stage 2: Online Multi-Turn GRPO<br/>TRL GRPOTrainer (rollout_func + env_mask)<br/>1 Task x 8 Rollouts / Step · beta=0"]:::accent
    C <-->|"In-Process Flask test_client<br/>Zero Port · No vLLM / Ray"| D["Embedded ShopSimulator v2.1<br/>SQLite Multi-Field BM25<br/>Observation v2 · Tool Schema v2"]:::env
    D -->|"Deterministic Terminal Utility<br/>Reward v3 (No LLM Judge)"| C
    C --> E["Stage 3: Deterministic Eval<br/>Greedy (seed=42) · Max 36 Turns<br/>Exact McNemar & Bootstrap/Wilson CI"]:::stage
```

### 关键架构取舍

| 架构维度 | 传统多卡分布式 Agent RL 方案 | 本项目单卡轻量架构 |
|---|---|---|
| 运行环境 | Linux 多卡 / 80–96 GB 级集群 | Windows 10/11 + 单卡 RTX 5090 32 GB（或通过工作台接入任意云端 GPU） |
| RL 训练框架 | 分布式 RL 调度引擎 + Ray | HF Transformers + TRL `GRPOTrainer`（`rollout_func` + `env_mask`） |
| 采样推理 | 独立 vLLM 推理服务与权重同步 | 进程内 `model.generate()` 串行 on-policy 采样 |
| 微调与显存控制 | 全参微调或跨卡切分 | BF16 + LoRA（`r=8, alpha=16`）+ SDPA + Gradient Checkpointing |
| 环境交互 | 独立 HTTP 微服务与端口池 | 进程内 Flask `test_client`，单槽显式租约释放 |
| 额外依赖 | WSL / vLLM / Ray / bitsandbytes / 模型合并 | 无需上述依赖；训练与评测直接加载 LoRA Adapter |
| 交互与可观测性 | 纯命令行脚本 + 手工翻日志 | 零侵入 FastAPI + SSE Web 工作台 + 实时显卡监控 + 持久化实验对照 |
| 环境数据封装 | 外部服务或动态在线接口 | 内置 19 MB 压缩商品库，SHA-256 校验后构建本地 SQLite 索引 |

### 目录结构

```text
tiny-agentic-rl/
├── run.py                          # 统一 CLI 入口（prepare-env / check / sft / grpo / evaluate）
├── pyproject.toml                  # 包元数据与 pytest 配置
├── environment.json                # ShopSimulator v2.1 + Reward v3 契约与 SHA-256 清单
├── requirements-training.txt       # 训练栈接口验证版本清单
├── requirements-simulator.txt      # 嵌入式模拟器运行依赖
├── requirements-workbench.txt      # 轻量 Web 工作台依赖（FastAPI / Uvicorn）
├── DEPLOY.md                       # 本机、云端 HTTPS 代理与 SSH 隧道接入指南
├── src/shopping_grpo/              # 核心训练与评测算法本体（严格零侵入）
│   ├── cli.py                      # SFT / GRPO / Evaluate / Check 流程编排
│   ├── data.py                     # 数据加载、零重叠审计（audit_splits）与滑窗分块 SFT
│   ├── protocol.py                 # Qwen3 非思考模板工具协议编解码与严格解析
│   ├── rollout.py                  # On-policy 串行多轮 GRPO Rollout 与 env_mask 对齐
│   ├── simulator.py                # 语料校验、SQLite 索引构建与进程内环境封装
│   ├── tracking.py                 # SwanLab 训练指标回调
│   └── environment/                # 动作守卫、Observation v2 投影、Tool v2 映射与契约验证
├── workbench/                      # 零侵入薄 FastAPI 适配层（独立子进程 + SSE + 实验存储）
│   ├── server.py                   # REST API、TUNELAB_TOKEN 鉴权、PNA/CORS 与 Last-Event-ID SSE
│   ├── schemas.py                  # 100% 覆盖 cli.py 全部参数的 Pydantic 契约
│   ├── specs.py                    # nvidia-smi GPU 遥测、显存公式、CLI 构造与指标解析
│   └── store.py                    # 持久化实验档案库与归档基线目录
├── frontend/                       # 零构建 5 步 Web 工作台（FastAPI 与 GitHub Pages 共享）
│   ├── index.html                  # 统一五步工作台入口
│   ├── app.css                     # 纯中性灰阶 + 单主色 Indigo 设计系统（深浅双主题）
│   ├── adapter.js                  # 同源自动探测、远程 HTTPS/SSH 传输与显存公式同步
│   ├── app.js                      # 五步驾驶舱、实时 GPU 监控与横向实验对照逻辑
│   └── static-data.js              # 由仓库真实数据导出的冻结统计与轨迹包
├── scripts/
│   └── export_static_data.py       # 从仓库真实数据重新导出 frontend/static-data.js
├── .github/workflows/pages.yml     # GitHub Pages 零构建自动部署工作流
├── data/                           # 冻结任务切分（sft / grpo / evaluation）
├── environments/ShopSimulator/     # 嵌入式 ShopSimulator v2.1 与 19 MB 压缩商品语料
├── docs/
│   ├── EXPERIMENT_REPORT.md        # 完整统计检验、误差分析与工程复盘（中文）
│   ├── EXPERIMENT_REPORT.en.md     # Full statistical analysis & engineering postmortem (English)
│   ├── make_figures.py             # 基于真实结果 JSON 的图表生成脚本
│   ├── results/                    # Final-200 评测汇总 JSON
│   ├── trajectories/               # Task #2449 三阶段完整轨迹 JSON
│   └── images/                     # 头图、SVG 体验按钮、RLVR 与全栈流程图、实机截图
└── tests/
    ├── test_pipeline.py            # 协议解析、SFT 掩码、多轮 Rollout 与零重叠单元测试
    ├── test_workbench_contract.py  # CLI↔前端 100% 参数契约、显存一致性与 UI 静态守卫
    └── test_workbench_api.py       # FastAPI 鉴权、PNA、子进程控制、SSE 与实验档案测试
```

---

## 实验结果

<p align="center">
  <img src="docs/images/results-overview.png" alt="Final-200 Clean 2×2 主实验结果展示图" width="100%" />
</p>

### 实验协议

四个配置（`0.6B / 1.7B` × `SFT / SFT+GRPO`）共享一致的数据切分（SFT 800/200、GRPO 1000/50、Final-200 Clean 200 题）、超参设置与评测协议：确定性 `greedy` 解码（`do_sample=False`）、`seed=42`、总上下文 8,192 tokens、观察投影预算 1,024 tokens、单轮上限 128 tokens、最多 36 轮。未对 Base 模型运行全量 200 题评测（其不遵循 `<tool_call>` 协议，结构性接近零成功）。

### 2×2 主结果（Final-200 Clean, n = 200）

| 配置 | Strict 成功数（率） | 95% Wilson CI | Mean Reward | 成功轨迹平均轮数 | ≤6 轮结束题数 |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B SFT | 68/200 (34.0%) | [27.8%, 40.8%] | +0.0021 | 7.96 | 7 |
| Qwen3-0.6B SFT + GRPO | 78/200 (39.0%) | [32.5%, 45.9%] | +0.1269 | 7.12 | 68 |
| Qwen3-1.7B SFT | 80/200 (40.0%) | [33.5%, 46.9%] | +0.1040 | 7.71 | 20 |
| **Qwen3-1.7B SFT + GRPO** | **97/200 (48.5%)** | **[41.7%, 55.4%]** | **+0.2468** | **7.04** | **83** |

### 逐题配对统计比较

| 对比（前 → 后） | 仅后者成功 | 仅前者成功 | 精确 McNemar p | Mean Reward Δ（95% Bootstrap CI） |
|---|---:|---:|---:|---:|
| 0.6B SFT → 0.6B GRPO | 18 | 8 | 0.0755 | +0.125 [+0.039, +0.213] |
| 1.7B SFT → 1.7B GRPO | 24 | 7 | **0.0033** | +0.143 [+0.057, +0.229] |
| 0.6B SFT → 1.7B SFT | 31 | 19 | 0.1189 | +0.102 [−0.006, +0.212] |
| 0.6B GRPO → 1.7B GRPO | 34 | 15 | **0.0094** | +0.120 [+0.010, +0.231] |
| 0.6B GRPO → 1.7B SFT | 24 | 22 | 0.8830 | −0.023 [−0.128, +0.084] |
| 0.6B SFT → 1.7B GRPO | 40 | 11 | **5.7e−5** | +0.245 [+0.140, +0.352] |

### 核心统计结论与边界

1. **1.7B 上的在线 GRPO 提升具有统计显著性**：strict 成功数从 80 提升至 97（+8.5 pp，24 vs. 7 不一致对，McNemar `p = 0.0033`），mean reward 同步提升 `+0.143`（95% CI `[+0.057, +0.229]`）。在四配置并集可解的 117 题中，1.7B GRPO 解出 **97/117**（82.9%），且同时降低了错买（62 → 52）与错选规格（54 → 47）。
2. **0.6B 上存在正向信号，但 strict 检验受限于统计功效**：0.6B strict 提升 10 题（+5.0 pp，18 vs. 8，`p = 0.0755`），未达到 0.05 显著性水平；其连续指标 mean reward 差值 `+0.125`（95% CI `[+0.039, +0.213]`）不包含 0。该比较仅有 26 个不一致对（基于观测效应量的事后功效估算约 0.43），因此 `p = 0.0755` 不能解释为“无效应”。
3. **模型容量与 RL 增益的交互项在 n = 200 下未达显著**：1.7B 与 0.6B 的 strict 增益差为 +7 题（+3.5 pp），mean reward 双重差分（DiD）为 `+0.018`（95% CI `[−0.119, +0.155]`），置信区间跨越 0。按 SFT 失败类型拆分，1.7B 将 `partial_alternative_purchase`（规格不匹配）转化为 `gold_purchase` 的观测比例为 **22.2%**（12/54），0.6B 为 **10.9%**（6/55）；而 `wrong_purchase` 的转化率两者接近（17.7% vs. 15.3%）。
4. **0.6B GRPO 与 1.7B SFT 之间未检出显著差异，但不等同于统计等效**：两者观测分数接近（78 vs. 80 strict；mean reward `+0.1269` vs. `+0.1040`；McNemar `p = 0.8830`），但 mean reward 差值 95% CI 仍覆盖 `[−0.128, +0.084]`，且未开展预设边界的等效性检验（如 TOST），因此不能据此断言两者严格等效。
5. **交互轮数缩短与成功率的关联属于观测现象**：1.7B GRPO 将成功轨迹平均轮数从 7.71 降至 7.04，≤6 轮结束的 83 题严格成功率为 50.6%（42/83），8 轮结束的 85 题为 42.4%（36/85）。由于任务本身难度可能同时影响轮数与成功率，该差异为观测相关而非因果关系，且 ≤6 轮组仍包含 21 次错买。
6. **训练 Reward 曲线统计平坦与 Greedy 评测提升并存**：1.7B GRPO 250 步训练期间，训练 reward 均值无显著上升趋势（前 50 步 −0.100 vs. 后 50 步 −0.043，Mann-Whitney `p = 0.620`，单步标准差约 0.46，零方差组占 8.8%），但 held-out greedy 评测显著提升。在高方差稀疏奖励（`+1.0` / `−0.85`）与 `temperature=0.9` 采样设定下，训练 reward 仅适合监控策略熵塌缩（0.082 → 0.099）或零方差异常，不宜直接用于 checkpoint 选择。

> 完整的 50 题 pilot 假阴性分析、83 道四配置均未解题的特征与类目分布、训练耗时统计与环境排障记录详见 [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md)。

---

## 轨迹案例分析

<p align="center">
  <img src="docs/images/trajectory-overview.png" alt="Final-200 Task #2449 三阶段轨迹案例图：Base Qwen3-1.7B、LoRA SFT 与 Online GRPO" width="100%" />
</p>

上图展示了 Final-200 中 **Task #2449**（需求：小份装炼乳，每包 10–15 g，约 15 包，价格不超过 10 元）在相同环境与 greedy 解码下的单题定性对比：

- **Base Qwen3-1.7B**：输出了语义相关的搜索 JSON，但缺少 `<tool_call>` 包装标签，在第 1 轮触发 `invalid_tool_call`（reward −0.65）。
- **+ LoRA SFT**：遵循多轮工具调用格式并完成 8 轮交互，但检索词过于宽泛（`炼乳 小份装`），最终购买了 350 g 罐装商品（¥15），终局为 `wrong_purchase`（reward −0.85）。
- **+ Online GRPO**：在首轮查询中显式编码规格约束（`小份装炼乳 10-15g 15包`），定位 13 g×15 包目标商品（¥8），选择匹配规格并查看描述后于第 6 轮购买，终局为 `gold_purchase`（reward +1.00）。

> 该轨迹用于直观说明三个阶段在协议遵循与商品检索决策上的行为差异，属于单题定性案例，不构成整体因果或总体增益的统计证明。完整原始记录见 `docs/trajectories/task-2449-{base,sft,grpo}.json`。

---

## 快速开始

### 方式一：启动可视化训练工作台（本机或远程 GPU）

```powershell
# 1. 在训练环境中安装轻量 Web 适配层依赖
python -m pip install -r requirements-workbench.txt

# 2. 启动薄 FastAPI 服务（远程公网暴露时请设置 TUNELAB_TOKEN）
python -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765
```

- **本机直接操控**：浏览器打开 `http://127.0.0.1:8765/`，工作台自动探测同源后端并接入实机 GPU 遥测。
- **线上站点连远程云端 GPU**：打开 **[https://nickhuuu.github.io/tiny-agentic-rl/](https://nickhuuu.github.io/tiny-agentic-rl/)**，点击右上角 **`连接算力`**，填入你的 HTTPS 代理地址或 SSH 隧道地址（`http://127.0.0.1:8765`）与 `TUNELAB_TOKEN` 即可远程开训。详细部署见 [DEPLOY.md](DEPLOY.md)。

### 方式二：纯命令行（CLI）流水线

#### 1. 环境准备与本地模型配置

推荐使用 **Python 3.11**（`pyproject.toml` 要求 `>=3.11`）。Blackwell 架构 GPU（如 RTX 5090）需要 CUDA 12.8+ 的 PyTorch 构建。`run.py` 默认设置 `HF_HUB_OFFLINE=1`，因此 `--model` 必须指向本地已下载的模型目录。

```powershell
git clone https://github.com/nickhuuu/tiny-agentic-rl.git
Set-Location .\tiny-agentic-rl

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1. 安装适配驱动的 CUDA 12.8 PyTorch
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128

# 2. 安装训练与嵌入式模拟器依赖
python -m pip install -r requirements-training.txt
python -m pip install -r requirements-simulator.txt

# 3. 将 Qwen3-0.6B / Qwen3-1.7B 权重下载至本地目录（仓库不含权重）
$ModelPath06 = '.\models\Qwen3-0.6B'
$ModelPath17 = '.\models\Qwen3-1.7B'

# 4. 校验商品语料 SHA-256、解压并构建本地 SQLite BM25 索引
python -X utf8 run.py prepare-env

# 5. 运行环境、接口、数据零重叠、CUDA 真实生成与教师回放自检
python -X utf8 run.py --model "$ModelPath17" check --audit-sft --cuda-generate --simulator
```

模型下载：[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)（国内亦可通过 [ModelScope](https://modelscope.cn/models/Qwen/Qwen3-1.7B) 获取）。

#### 2. 训练与评测流水线（以 Qwen3-1.7B 为例）

`Qwen3-0.6B` 使用相同参数，仅替换 `$ModelPath17` 为 `$ModelPath06` 并更改输出目录即可。如需启用 SwanLab 云端追踪，移除 `--swanlab-mode disabled` 或改为 `local` / `cloud` 并指定 `--swanlab-project`。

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

# Stage 3: Final-200 Clean 确定性 Greedy 评测（输出文件采用独占创建，避免覆盖）
python -X utf8 run.py --model "$ModelPath17" evaluate `
  --split final --adapter outputs/grpo-17b/final `
  --context-tokens 8192 --turn-tokens 128 --max-turns 36 --observation-tokens 1024 `
  --output outputs/grpo17b-final200.json
```

#### 3. 冒烟验证、断点续训与单元测试

```powershell
# 1 步端到端冒烟测试
python -X utf8 run.py --model "$ModelPath17" sft `
  --max-steps 1 --output outputs/sft-smoke --swanlab-mode disabled
python -X utf8 run.py --model "$ModelPath17" grpo `
  --max-steps 1 --sft-adapter outputs/sft-smoke/final `
  --output outputs/grpo-smoke --swanlab-mode disabled

# GRPO 断点续训（保持原输出目录与超参一致；目标目录须包含 trainer_state.json）
python -X utf8 run.py --model "$ModelPath17" grpo `
  --sft-adapter outputs/sft-17b/final --output outputs/grpo-17b `
  --resume-from-checkpoint outputs/grpo-17b/checkpoint-180 `
  --context-tokens 8192 --turn-tokens 128 --max-turns 36 --observation-tokens 1024 `
  --batch-size 1 --gradient-accumulation-steps 8 --num-generations 8 `
  --learning-rate 1e-5 --temperature 0.9 --beta 0.0 --epsilon 0.2 `
  --epochs 1 --max-steps 250 --save-steps 10 `
  --swanlab-mode disabled

# 运行 CPU 单元测试、前后端契约与 API 回归测试（无需 GPU）
pytest

# 基于仓库内真实 JSON 重新生成两张展示图表（需安装 matplotlib）
python docs/make_figures.py
```

> 若 `--output` 目录非空且未传入 `--resume-from-checkpoint`，程序将拒绝覆盖。`src/shopping_grpo/cli.py` 当前固定 `save_total_limit=2`，且 `--turn-tokens` 与 `--max-new-tokens` 为等效参数别名。

---

## 可复现性

本项目严格区分三个层次的可复现性：

1. **环境、语料与切分契约（SHA-256 冻结）**：`prepare-env` 与 `embedded_factory()` 在运行前校验 `environments/ShopSimulator/EMBEDDED_SOURCE.json` 提交哈希、压缩商品语料 SHA-256 及 5 个核心运行时文件校验和；`audit_splits()` 确保训练集、验证集与 Final-200 Clean 的 `task_id` 零重叠。
2. **确定性评测与图表复现**：评测阶段固定 `do_sample=False`、`seed=42`、统一上下文/轮数上限与确定性 Reward v3；`docs/make_figures.py` 可从 `docs/results/final200-summary.json` 与 `docs/trajectories/task-2449-*.json` 确定性重建全部图表。（不同 CUDA/PyTorch 版本或 GPU 架构上的贪婪推理仍可能存在极少量浮点边界差异。）
3. **训练过程复现（随机性受控，非逐比特一致）**：在线 GRPO 包含 `temperature=0.9` 随机采样与 GPU 算子非确定性（BF16 / TF32 / SDPA），且本报告结果为单次 `seed=42` 运行记录。重新训练可复现完整工程流水线与统计趋势，但不保证得到逐比特相同的权重或逐题完全一致的分数。

**版本说明**：本次实验实测环境为 Windows 11、Python 3.13.5、`torch 2.7.1+cu128`、`transformers 4.57.3`、`trl 1.14.1`、`peft 0.16.0`、`datasets 4.8.4`；[requirements-training.txt](requirements-training.txt) 记录了接口兼容性核验后的版本组合（安装后请先运行 `check` 验证 `rollout_func`、`env_mask` 与 `chunked_nll` 接口）。推荐使用 Python 3.11 以规避 CPython 3.13.5 在长评测中偶发的解释器崩溃，详细排障记录见 [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md)。

---

## 局限性与后续工作

### 当前局限

- **单次确定性评测与单一种子训练**：训练与评测均基于 `seed=42` 单次运行，未量化训练随机种子方差或采样解码方差。
- **样本量与统计功效边界**：`n = 200` 对 0.6B strict 检验（`p = 0.0755`）与模型尺寸 × RL 交互项的统计功效有限，无法检验较小的交互效应或证明等效性。
- **缺少等算力 SFT 扩展对照**：当前实验对比的是“增加在线 GRPO”与“增加模型参数规模”，尚未对比“同等算力下扩展 0.6B SFT 轨迹数量或训练步数”与“0.6B SFT + GRPO”。
- **环境数据与检查点限制**：4 个任务（`13679`、`12128`、`10467`、`9819`）在所有配置下均为 `reward_unverifiable`，压低理论上限约 2%；受 `save_total_limit=2` 限制，仅保留末尾检查点，无法回溯训练中段。

### 后续工作

1. **不可解样本与环境数据审计**：优先排查 4 个 `reward_unverifiable` 任务及 83 道四配置均未解出任务中的商品可达性、规格解析与检索召回瓶颈。
2. **扩大评测集规模以提升检验功效**：在更大规模的独立 held-out 评测集（按事后功效估算约 500–700 题）上重新检验 0.6B strict 差异与尺寸交互效应，而不预设检验结果的方向或显著性。
3. **补充等算力 SFT 对照实验**：在相近训练算力预算下，比较扩大 SFT 数据/步数与引入在线 GRPO 的相对收益。
4. **降低 GRPO 梯度方差**：在保持每步总 rollout 数不变的前提下提高单步不同任务数（例如 4 任务 × 8 rollout、`gradient_accumulation_steps=2`），观察其对零方差组占比（当前 8.8%）与收敛稳定性的影响。

---

## 致谢、许可与引用

### 致谢

- 实验基座模型为通义千问团队开源的 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 与 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)。
- 训练与微调组件基于 [Hugging Face Transformers](https://github.com/huggingface/transformers)、[TRL](https://github.com/huggingface/trl) 与 [PEFT](https://github.com/huggingface/peft)。

### 许可说明

- 本仓库的原创代码与文档采用 [MIT License](LICENSE) 发布。
- Qwen3 模型权重（未随仓分发）及 Transformers / TRL / PEFT 均遵循 Apache-2.0 许可。

### 引用

```bibtex
@misc{tiny-agentic-rl,
  title  = {Tiny Agentic RL: Single-GPU Multi-Turn SFT and Online GRPO for Small Language Models},
  author = {nickhuuu},
  year   = {2026},
  url    = {https://github.com/nickhuuu/tiny-agentic-rl}
}
```
