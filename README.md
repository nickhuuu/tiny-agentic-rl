# Tiny Agentic RL

**单卡 32GB 消费级 GPU 上的小参数模型长程 Agentic RL（LoRA SFT → 在线多轮 GRPO）**

[English](README.en.md) | **中文**

![OS](https://img.shields.io/badge/OS-Windows%2010%2F11-0078D4)
![GPU](https://img.shields.io/badge/GPU-Single%20RTX%205090%2032GB-76B900)
![Method](https://img.shields.io/badge/Post--Training-LoRA%20SFT%20%E2%86%92%20Online%20GRPO-7B61FF)
![Models](https://img.shields.io/badge/Models-Qwen3--0.6B%20%7C%201.7B-0EA5E9)
![Benchmark](https://img.shields.io/badge/Benchmark-Final--200%20Clean-F59E0B)
![License](https://img.shields.io/badge/License-MIT-22C55E)

---

## 项目概览（STAR）

- **S（Situation｜背景与痛点）**：长程多轮工具调用 Agent 的强化学习后训练通常高度依赖 Linux 多卡集群、vLLM 推理引擎、Ray 分布式调度与独立部署的环境微服务，开发与实验门槛极高；同时在算力受限场景下，**小参数模型（0.6B / 1.7B）在 SFT 之后引入在线 RL 究竟能否持续提效、收益如何随模型容量缩放**，缺乏严格的配对统计实证。
- **T（Task｜项目目标）**：在**单张消费级 32GB GPU（Windows + RTX 5090）**上构建一套轻量、确定性、端到端可复现的 **LoRA SFT → 在线多轮 GRPO** 训练与评测系统，并在冻结的 Final-200 电商购物基准上对 `Qwen3-0.6B` 与 `Qwen3-1.7B` 开展严格的 2×2 配对实验与机制归因。
- **A（Action｜核心方案与实现）**：
  - **单卡轻量训练栈**：基于 `HF Transformers + PEFT LoRA (r=8, α=16) + TRL GRPOTrainer (rollout_func + env_mask)` 构建端到端流程，结合 BF16、SDPA 与梯度检查点，无需 WSL、vLLM、Ray、bitsandbytes 或模型权重合并；
  - **进程内免端口交互环境**：通过 Flask test client 在训练进程内直接托管 ShopSimulator（Environment v2.1 / Reward v3），并用 SHA-256 锁定商品语料、运行时文件与数据切分（严格保证训练/评测零重叠）；
  - **严谨评测与统计归因**：设计统一协议编解码、滑窗分块 SFT 与确定性 Greedy 多轮评测，采用逐题配对 McNemar 精确检验、Wilson 95% CI 与 20,000 次 Bootstrap CI 量化策略收益与失败转化机制。
- **R（Result｜核心成果）**：
  - **1.7B 上在线 GRPO 带来显著跃升**：严格成功率从 **80/200（40.0%）提升至 97/200（48.5%，+8.5pt，McNemar p = 0.0033）**，在全部 117 道可解题中拿下 **82.9%**；
  - **验证"以 RL 换参数"的工程性价比**：**0.6B SFT + GRPO（78/200，mean reward +0.127）统计上追平 1.7B SFT（80/200，p = 0.883）**，推理侧参数规模仅约 1/3；
  - **揭示容量相关的增益机制**：1.7B 将 near-miss（买错规格）救回正确购买的比例是 0.6B 的 **约 2 倍（22.2% vs 10.9%）**，且成功轨迹平均轮数从 7.7 缩至 7.0（≤6 轮完结率由 20 题增至 83 题）。

![Final-200 主结果](docs/images/final200-results.png)

---

## 核心结论一览

| 核心问题 | 实验数据给出的回答 |
|---|---|
| **RL 能在 SFT 之上继续提升小模型吗？** | **能，但收益依赖容量。** 1.7B 上 strict **80 → 97**（+17，McNemar **p = 0.0033**）；0.6B 上 **68 → 78**（+10，p = 0.0755），方向一致且 mean reward 95% CI 已排除 0，200 题下受统计功效（≈0.43）限制。 |
| **收益如何随模型尺寸变化？** | **点估计支持"越大越吃 RL"。** mean reward 增益 0.6B `+0.125` vs 1.7B `+0.143`；机制上，1.7B 将 near-miss 救回 gold 的比例是 0.6B 的 **约 2 倍（22.2% vs 10.9%）**。 |
| **小模型加 RL，还是直接换更大模型？** | **在本任务与预算下，0.6B + GRPO 已追平 1.7B SFT。** 78 vs 80（p = 0.883，统计上不可区分），mean reward `0.127` vs `0.104`，参数量约 1/3。 |
| **为什么选择长程电商购物作为载体？** | 同时满足 **长程多轮**（6–10 轮搜索/详情/选规格/核验/下单）、**确定性可验证奖励**（Reward v3，无 LLM Judge 噪声）与 **完全可复现**（语料与评测集 SHA-256 冻结）。 |

> 📊 **深度分析与工程排障实录**：完整的 6 组配对检验、50 题 pilot 小样本假阴性教训、83 题全灭画像与类目分析、`py-spy` 定位 Jinja2 模板卡死与 CPython 3.13 崩溃排障、完整超参与算力成本详见 👉 **[实验分析与工程复盘报告（docs/EXPERIMENT_REPORT.md）](docs/EXPERIMENT_REPORT.md)**。

---

## 1. 研究动机与系统架构

本项目围绕算力受限时最现实的两个 Agentic RL 问题展开：

1. **在 SFT 教会工具调用协议之后，在线强化学习（GRPO）还能给 0.6B / 1.7B 级别的小模型带来多大真实收益？**
2. **RL 收益如何随模型尺寸变化？** 0.6B 与 1.7B 是同一条收益曲线，还是模型容量越大越能把 RL 转化为严格成功？

### 1.1 端到端系统闭环

```mermaid
flowchart LR
    A["Frozen Task Splits\nSFT 800/200 · GRPO 1000/50\nFinal-200 Clean (Zero Overlap)"] --> B["Stage 1: Chunked LoRA SFT\nBF16 + LoRA (r=8, α=16)\nLearn Tool-Call Protocol"]
    B --> C["Stage 2: Online Multi-Turn GRPO\nTRL GRPOTrainer (rollout_func + env_mask)\n1 Task × 8 Rollouts / Step"]
    C <-->|"In-Process Flask Test Client\n(Zero Port / Zero Ray / Zero vLLM)"| D["Embedded ShopSimulator v2.1\nSQLite Multi-Field BM25\nObservation v2 + Tool Schema v2"]
    D -->|"Deterministic Terminal Utility\nReward v3 (No LLM Judge)"| C
    C --> E["Stage 3: Paired Greedy Eval\nFinal-200 · Seed 42 · Max 36 Turns\nMcNemar + Bootstrap/Wilson CI"]
```

### 1.2 单卡轻量架构设计取舍

相比依赖多卡 Linux 集群的传统分布式 Agent RL 方案，本项目通过以下工程取舍将完整多轮后训练压缩到单张 32GB Windows 显卡：

| 架构维度 | 传统分布式 Agent RL 方案 | 本项目单卡轻量架构 |
|---|---|---|
| 运行环境 | Linux + 多卡 / 大显存集群 | **Windows 10/11 + 单卡 RTX 5090 32GB** |
| RL 训练框架 | 分布式 RL 引擎 + Ray | **HF Transformers + TRL `GRPOTrainer`（`rollout_func` + `env_mask`）** |
| Rollout 推理 | 独立 vLLM 推理服务 | **进程内 `model.generate()` 串行多轮 rollout** |
| 显存与微调 | 全参微调 / 多卡切分 | **BF16 + LoRA（r=8, α=16）+ SDPA + Gradient Checkpointing** |
| 模拟器交互 | 独立 HTTP 服务 + 端口管理 | **进程内 Flask test client，不监听端口，无网络抖动** |
| 额外依赖 | WSL / vLLM / Ray / bitsandbytes / 模型合并 | **全部免除；训练与评测直接挂载 LoRA Adapter** |
| 可复现保障 | 外部环境或在线接口 | **19MB 商品语料内置随仓，SHA-256 校验并构建本地 SQLite 索引** |

---

## 2. 主实验结果与机制分析

### 2.1 2×2 配对主表（Final-200 Clean）

四个配置共享同一套数据切分、超参配置与确定性评测协议（`greedy` 解码、seed 42、上下文 8192、单轮 128 tokens、最多 36 轮），严格成功（strict）定义为终局 `gold_purchase` 且 `reward_valid=true`。

| 配置 | Strict 成功率 | 95% Wilson CI | Mean Reward | 成功轨迹平均轮数 | ≤6 轮完结数 |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B SFT | 68/200 = 34.0% | [27.8%, 40.8%] | +0.0021 | 7.96 | 7 |
| Qwen3-0.6B SFT + GRPO | 78/200 = 39.0% | [32.5%, 45.9%] | +0.1269 | 7.12 | 68 |
| Qwen3-1.7B SFT | 80/200 = 40.0% | [33.5%, 46.9%] | +0.1040 | 7.71 | 20 |
| **Qwen3-1.7B SFT + GRPO** | **97/200 = 48.5%** | **[41.7%, 55.4%]** | **+0.2468** | **7.04** | **83** |

关键配对统计检验（完整 6 组配对表见 [实验报告 §3.2](docs/EXPERIMENT_REPORT.md)）：

| 配对比较（前 → 后） | 仅后者成功 | 仅前者成功 | McNemar p | Mean Reward Δ [95% CI] |
|---|---:|---:|---:|---:|
| 0.6B SFT → 0.6B GRPO | 18 | 8 | 0.0755 | +0.125 [+0.039, +0.213] |
| 1.7B SFT → 1.7B GRPO | 24 | 7 | **0.0033** | +0.143 [+0.057, +0.229] |
| 0.6B GRPO → 1.7B SFT | 24 | 22 | 0.8830 | −0.023 [−0.132, +0.089] |
| 0.6B SFT → 1.7B GRPO | 40 | 11 | **5.7e−5** | +0.245 [+0.140, +0.352] |

### 2.2 机制发现：SFT 教协议，GRPO 把"差一点"推过线

1. **大模型转化 near-miss 的能力约是小模型的 2 倍**：
   - 将 SFT 失败题按原因拆解，1.7B GRPO 将"买错规格（near-miss）"救回 `gold_purchase` 的比例为 **12/54 = 22.2%**，而 0.6B 仅为 **6/55 = 10.9%**；对于"完全买错（wrong purchase）"，两者救回率接近（17.7% vs 15.3%）。
   - 这说明在线 GRPO 并非从零教会模型购物，而是**强化模型把已接近目标的候选轨迹精准推过决策边界的能力**。
2. **更果断的交互路径，且不是盲目早买**：
   - 1.7B GRPO 将典型路径从 `search → 开商品 → 选规格 → Features → Prev → Description → Prev → Buy Now` 压缩为 `search → 开商品 → 选规格 → Buy Now`。
   - 数据验证显示，1.7B GRPO 中 ≤6 轮快速完结组的成功率（**50.6%**，42/83）反而高于 8 轮组（**42.4%**，36/85），证明模型学到了**省略冗余浏览步骤**而非无脑下单。
3. **可解集利用率达 82.9%**：
   - 200 题中四个配置至少有一个解出的共 117 题（83 题全灭）。以可解集为分母，1.7B GRPO 已解出 **97/117 = 82.9%**（含 9 道独占解题）。

### 2.3 单题完整轨迹剖析：Base → LoRA SFT → Online GRPO

![同一道购物题在三个 checkpoint 上的表现](docs/images/trajectory-2449.png)

以 Final-200 的 Task #2449（需求：*小份装炼乳，10–15g × 15 包，≤10 元*）为例，在同一环境与确定性 greedy 解码下：

- **Base Qwen3-1.7B**：语义上知道该搜什么，却未包裹 `<tool_call>` 标签，第 1 轮协议解析失败（`invalid_tool_call`）——**缺的是格式协议，不是常识**。
- **+ LoRA SFT**：学会完整 8 轮工具交互，但误买 350g 罐装（`wrong_purchase`，reward −0.85）——**学会了"怎么调工具"，还没学会"买哪个"**。
- **+ Online GRPO**：搜索词直接显式纳入规格约束（`小份装 10-15g 15包`），精准定位 13g×15 条装（¥8），选中规格并核验后 6 轮下单（`gold_purchase`，reward +1.00）——**真正学会了任务决策**。

### 2.4 一条关键工程洞见：为何训练 Reward 曲线平坦，评测却显著跃升？

在 1.7B GRPO 的 250 步训练中，训练 reward 的 OLS 斜率与 Mann-Whitney 检验均统计平坦（前 50 步 −0.100 vs 后 50 步 −0.043，p = 0.620），但 Final-200 greedy 评测却从 80 稳步跃升至 97。核心原因有四点：

1. **单步方差远大于均值漂移**：每步 1 个任务 × 8 rollout，单步标准差约 0.46，探索噪声淹没了短期斜率；
2. **训练采样（T=0.9）与评测（greedy）的分布差异**：GRPO 显著抬高了最优决策路径的概率质量，采样均值被长尾探索拉低，而 greedy 解码直接兑现收益；
3. **非对称稀疏奖励结构**：`gold = +1.0` 而 `wrong_purchase = −0.85`，少量探索错买会大幅拉低训练均值；
4. **8.8% 零方差组**：组内 8 条 rollout 奖励完全相同时不产生优势梯度。

> **实践启示**：在稀疏奖励的 Agentic RL 中，**切勿仅凭训练 reward 曲线做 Early Stop 或 Checkpoint 选择**；训练曲线仅用于监控熵塌缩或全零方差异常，策略评估必须依赖 held-out 确定性评测。

---

## 3. 项目结构

```text
tiny-agentic-rl/
├── run.py                          # 统一 CLI 入口（prepare-env / check / sft / grpo / evaluate）
├── pyproject.toml                  # 项目元数据与 pytest 配置
├── environment.json                # ShopSimulator v2.1 + Reward v3 冻结契约与 SHA-256 清单
├── requirements-training.txt       # 训练依赖清单（TRL / Transformers / PEFT / Datasets / SwanLab）
├── requirements-simulator.txt      # 嵌入式模拟器运行依赖
├── src/shopping_grpo/
│   ├── cli.py                      # SFT / GRPO / Evaluate / Check 主流程编排
│   ├── data.py                     # 数据集加载、零重叠校验（audit_splits）与滑窗分块 SFT 构造
│   ├── protocol.py                 # Qwen3 工具调用协议编解码与严格格式解析器
│   ├── rollout.py                  # 串行多轮 On-policy GRPO Rollout 与 env_mask 对齐实现
│   ├── simulator.py                # 语料 SHA-256 校验、SQLite 索引构建与进程内 Flask Client 封装
│   ├── tracking.py                 # SwanLab 实验追踪回调
│   └── environment/                # 动作守卫、Observation v2 投影、Tool v2 映射与契约校验
├── data/
│   ├── sft/                        # 800 train / 200 validation 教师轨迹
│   ├── grpo/                       # 1000 train / 50 validation 在线 RL 任务池
│   └── evaluation/                 # Final-200 Clean 冻结评测集（与训练集零重叠）
├── environments/ShopSimulator/     # 嵌入式 ShopSimulator v2.1 与 19MB 压缩商品库
├── docs/
│   ├── EXPERIMENT_REPORT.md        # 完整深度实验分析与工程复盘（中文）
│   ├── EXPERIMENT_REPORT.en.md     # 完整深度实验分析与工程复盘（English）
│   ├── make_figures.py             # 图表一键复现脚本
│   ├── results/                    # Final-200 评测汇总 JSON
│   ├── trajectories/               # Task #2449 三阶段完整轨迹 JSON
│   └── images/                     # README 展示图
└── tests/
    └── test_pipeline.py            # 协议解析、SFT 掩码、多轮 Rollout 与数据防泄露单元测试
```

---

## 4. 快速开始

### 4.1 环境安装与自检

推荐使用 **Python 3.11**（Windows + Blackwell 架构显卡需匹配 CUDA 12.8+ 的 PyTorch 构建）：

```powershell
git clone https://github.com/nickhuuu/tiny-agentic-rl.git
Set-Location .\tiny-agentic-rl

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1. 安装适配显卡驱动的 CUDA 12.8 PyTorch
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128

# 2. 安装训练与嵌入式模拟器依赖
python -m pip install -r requirements-training.txt
python -m pip install -r requirements-simulator.txt

# 3. 本地准备基础模型（仓库不含权重，可从 HuggingFace 或 ModelScope 下载）
$ModelPath06 = '.\models\Qwen3-0.6B'
$ModelPath17 = '.\models\Qwen3-1.7B'

# 4. 校验商品语料 SHA-256、解压并构建本地 SQLite BM25 索引
python -X utf8 run.py prepare-env

# 5. 一键自检（依赖接口、数据零重叠、CUDA 真实生成、教师轨迹回放）
python -X utf8 run.py --model "$ModelPath17" check --audit-sft --cuda-generate --simulator
```

模型获取：[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)（国内可用 [ModelScope](https://modelscope.cn/models/Qwen/Qwen3-1.7B) 镜像）。

### 4.2 一键运行完整流水线（以 Qwen3-1.7B 为例）

0.6B 使用完全相同的超参，只需将 `$ModelPath17` 替换为 `$ModelPath06` 并更换输出目录：

```powershell
# Stage 1: LoRA SFT（2 epochs, lr=1e-4, 8192 context）
python -X utf8 run.py --model "$ModelPath17" sft `
  --output outputs/sft-17b `
  --epochs 2 --learning-rate 1e-4 `
  --batch-size 1 --gradient-accumulation-steps 8 `
  --context-tokens 8192 --max-new-tokens 128 --observation-tokens 1024 `
  --lora-rank 8 --lora-alpha 16 --save-steps 25 `
  --swanlab-mode disabled

# Stage 2: Online Multi-Turn GRPO（250 steps, 1 task × 8 rollouts/step, lr=1e-5）
python -X utf8 run.py --model "$ModelPath17" grpo `
  --sft-adapter outputs/sft-17b/final --output outputs/grpo-17b `
  --context-tokens 8192 --max-new-tokens 128 --max-turns 36 --observation-tokens 1024 `
  --batch-size 1 --gradient-accumulation-steps 8 --num-generations 8 `
  --learning-rate 1e-5 --temperature 0.9 --epochs 1 --max-steps 250 --save-steps 10 `
  --swanlab-mode disabled

# Stage 3: Final-200 Clean 确定性 Greedy 评测
python -X utf8 run.py --model "$ModelPath17" evaluate `
  --split final --adapter outputs/grpo-17b/final `
  --context-tokens 8192 --max-new-tokens 128 --max-turns 36 --observation-tokens 1024 `
  --output outputs/grpo17b-final200.json
```

### 4.3 冒烟验收、断点续跑与测试

```powershell
# 1 步端到端冒烟验证
python -X utf8 run.py --model "$ModelPath17" sft --max-steps 1 --output outputs/sft-smoke --swanlab-mode disabled
python -X utf8 run.py --model "$ModelPath17" grpo --max-steps 1 --sft-adapter outputs/sft-smoke/final --output outputs/grpo-smoke --swanlab-mode disabled

# GRPO 断点续跑
python -X utf8 run.py --model "$ModelPath17" grpo `
  --sft-adapter outputs/sft-17b/final --output outputs/grpo-17b `
  --resume-from-checkpoint outputs/grpo-17b/checkpoint-180 --swanlab-mode disabled

# 运行单元测试（纯 CPU，秒级完成）
pytest

# 重新生成两张分析图（需安装 matplotlib）
python docs/make_figures.py
```

---

## 5. 局限与后续方向（Roadmap）

**当前局限**：
- 评测采用单次确定性 greedy 解码，未计算多 seed 方差；
- 200 题样本量对 0.6B strict 显著性及"尺寸 × RL"交互项仍处于统计功效边缘；
- 尚未补充"同算力下把 0.6B SFT 数据/步数扩 3 倍 vs 加 GRPO"的等算力对照实验。

**下一步高性价比改进**：
1. **审计 83 道全灭题与 4 个 `reward_unverifiable` 任务**：优先核查 gold 商品可达性与规格页数据完整性，修复数据瓶颈的上限高于调参；
2. **扩增 0.6B 评测规模至 500–600 题**：在约 3 h/配置的成本下将 p = 0.076 推进为确定结论；
3. **补充等算力 SFT 数据扩展对照**：直接回答"小模型预算该投更多 SFT 轨迹还是投在线 RL"；
4. **降低 GRPO 梯度方差**：保持总 rollout 不变，将每步任务数从 1 提到 4（4 任务 × 8 采样，grad accum 2），压缩 8.8% 零方差步。

---

## 6. 致谢、许可与引用

### 致谢（Acknowledgements）

- 交互式电商评测环境基于开源项目 [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator)（Environment v2.1 / Reward v3 / Observation v2 / Tool Schema v2）。
- 实验基座模型采用通义千问团队开源的 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 与 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)（Apache-2.0）。
- 训练与微调组件构建于 [Hugging Face Transformers](https://github.com/huggingface/transformers)、[TRL](https://github.com/huggingface/trl) 与 [PEFT](https://github.com/huggingface/peft) 之上。

### 许可证

本项目代码采用 [MIT License](LICENSE) 开源；所依赖的第三方环境与基座模型遵循其各自许可条款。

### 引用

如果本项目的代码或实验分析对你有帮助，欢迎引用：

```bibtex
@misc{tiny-agentic-rl,
  title  = {Tiny Agentic RL: Single-GPU Multi-Turn SFT and Online GRPO for Small Language Models},
  author = {nickhuuu},
  year   = {2026},
  url    = {https://github.com/nickhuuu/tiny-agentic-rl}
}
```
