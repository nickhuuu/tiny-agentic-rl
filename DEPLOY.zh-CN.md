# 远程 GPU 与可视化工作台部署指南

[English](DEPLOY.md) · **简体中文** · [返回中文 README](README.zh-CN.md) · [打开在线工作台](https://nickhuuu.github.io/tiny-agentic-rl/)

**Tiny Agentic RL** 提供部署在 GitHub Pages 的**在线可视化训练工作台**（[`https://nickhuuu.github.io/tiny-agentic-rl/`](https://nickhuuu.github.io/tiny-agentic-rl/)）与零侵入 FastAPI 后端适配层（`workbench/server.py`）。你可以在网页里直接完成全部 **LoRA SFT**、**在线多轮 GRPO（RLVR）** 与 **基准评测** 参数调优，然后远程接入任意本机或云端 CUDA GPU 服务器真正启动训练、查看实时 `nvidia-smi` 显卡监控并横向对照每轮实验结果——全程不修改 `src/shopping_grpo/` 核心算法代码。

---

## 快速导览：按你的使用场景选择路线

| 你的场景 | 需要做什么 | 访问地址 |
|---|---|---|
| **只想体验界面 / 看实验结果** | 零部署，直接点开网页浏览 5 步调参、动作掩码、Final-200 统计与 Task #2449 轨迹回放 | [在线工作台](https://nickhuuu.github.io/tiny-agentic-rl/) |
| **本机就有 NVIDIA GPU** | 完成第 1 步初始化后，在本机启动 `uvicorn`，浏览器直开本地地址（自动探测显卡） | `http://127.0.0.1:8765/` |
| **租了云端 GPU 服务器（最常见）** | 在云端设 `TUNELAB_TOKEN` 启动 `uvicorn`，通过 SSH 隧道或 HTTPS 代理接入在线工作台 | [在线工作台](https://nickhuuu.github.io/tiny-agentic-rl/) → 右上角 **连接算力** |

---

## 0. 硬件与显存前置条件

- **显卡要求**：单张支持 **CUDA + BF16** 的 NVIDIA GPU（实时显卡遥测依赖 `nvidia-smi`）。
  - **32 GB 显存**（如单卡 5090 / 32G 云卡）：可完整复现主实验 `Qwen3-1.7B` 8,192 上下文在线多轮 GRPO（峰值估算约 17–24 GB）。
  - **16–24 GB 显存**：建议先跑 `Qwen3-0.6B`（8K 峰值约 9.6 GB），或在工作台步骤 02 将 `--context-tokens` 下调至 `4096–6144` 后运行 `1.7B`。
  - **8 GB 显存**：仅适合低上下文轻量 SFT 测试或链路联调；工作台左下角显存卡会在检测到超限时自动给出红色「超限」预警。
- **软件环境**：Python **3.11**（推荐，要求 `>=3.11`）、匹配驱动的 CUDA PyTorch（Blackwell 架构需 CUDA 12.8+）。
- **本地权重说明**：`run.py` 默认开启 `HF_HUB_OFFLINE=1` 以保障可复现性，因此 GPU 主机本地必须预先下载好 `Qwen3-0.6B` 或 `Qwen3-1.7B` 目录。

---

## 1. 首次在 GPU 主机上初始化（只需执行一次）

> 如果你还没在 GPU 服务器上安装训练依赖、下载模型权重或构建商品检索索引，请先完成本节，否则连接工作台后启动训练会报缺少权重或索引。

### Linux 云端 GPU（Ubuntu / Bash，最常见）

```bash
# 1. 拉取仓库并进入目录
git clone https://github.com/nickhuuu/tiny-agentic-rl.git
cd tiny-agentic-rl

# 2. 创建并激活虚拟环境（也可直接复用云镜像已有的 Conda PyTorch 环境）
python3 -m venv .venv
source .venv/bin/activate

# 3. 安装 CUDA PyTorch（若云镜像已预装 PyTorch 可跳过此行）
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 4. 安装训练、嵌入式环境与 Web 工作台依赖
pip install -r requirements-training.txt
pip install -r requirements-simulator.txt
pip install -r requirements-workbench.txt

# 5. 下载 Qwen3 权重到 ./models/（国内推荐 ModelScope，海外可用 huggingface-cli）
pip install modelscope
modelscope download --model Qwen/Qwen3-1.7B --local_dir ./models/Qwen3-1.7B
# 如需 0.6B 对照：
# modelscope download --model Qwen/Qwen3-0.6B --local_dir ./models/Qwen3-0.6B

# 6. 校验商品库 SHA-256 并构建本地 SQLite BM25 索引（只需跑一次）
python -X utf8 run.py prepare-env
```

### Windows 本机 GPU（PowerShell）

```powershell
git clone https://github.com/nickhuuu/tiny-agentic-rl.git
Set-Location .\tiny-agentic-rl

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-training.txt
python -m pip install -r requirements-simulator.txt
python -m pip install -r requirements-workbench.txt

# 下载权重到 .\models\Qwen3-1.7B（亦可用 modelscope download）
# 校验商品库并构建本地 SQLite BM25 索引
python -X utf8 run.py prepare-env
```

---

## 2. 场景 A：本机 GPU 直连（同机使用）

在本机终端（仓库根目录）启动薄后端：

```bash
# Linux / macOS
python -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765
```

```powershell
# Windows PowerShell
python -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765
```

用浏览器打开 **`http://127.0.0.1:8765/`** 即可：
- 前端会自动探测同源后端，右上角状态切为 **`已连 GPU`**（若无 NVIDIA 显卡则显示 `已连后端 (无GPU)`）；
- 左下角实时显示真实显卡型号、实机显存占用、利用率与核心温度曲线。

> **Web 环境与 CUDA 训练环境分开怎么办？**  
> 启动 `uvicorn` 前通过环境变量 `WORKBENCH_TRAIN_PYTHON` 指向你的 CUDA 训练 Python 解释器即可（FastAPI 可以跑在轻量环境里）：
> ```bash
> # Linux
> export WORKBENCH_TRAIN_PYTHON="/opt/conda/envs/rl-cuda/bin/python"
> python -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765
> ```
> ```powershell
> # Windows PowerShell
> $env:WORKBENCH_TRAIN_PYTHON = "D:\envs\rl-cuda\python.exe"
> python -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765
> ```

---

## 3. 场景 B：云端 GPU 接入在线工作台（GitHub Pages）

### 方案 1：SSH 本地端口转发（强烈推荐，零公网端口暴露）

无需配置域名、HTTPS 证书或开放防火墙端口，安全且适用于几乎所有云算力平台：

1. **在云端 GPU 服务器上**设置访问口令并仅监听回环地址 `127.0.0.1`：
   ```bash
   # Linux 云端 GPU (Bash)
   export TUNELAB_TOKEN="rl-$(openssl rand -hex 8)"
   echo "你的访问口令: $TUNELAB_TOKEN"
   python -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765
   ```
   *(如果远端服务器是 Windows PowerShell：)*
   ```powershell
   $env:TUNELAB_TOKEN = "rl-$(-join ((1..16) | ForEach-Object { '{0:x}' -f (Get-Random -Max 16) }))"
   Write-Host "你的访问口令: $env:TUNELAB_TOKEN"
   python -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765
   ```
2. **在你自己电脑的本地终端**建立 SSH 端口转发（保留此终端运行即可）：
   ```bash
   ssh -N -L 8765:127.0.0.1:8765 -p <SSH端口> <用户名>@<云端服务器IP>
   ```
3. **打开在线工作台** [`https://nickhuuu.github.io/tiny-agentic-rl/`](https://nickhuuu.github.io/tiny-agentic-rl/)（推荐使用 Chrome / Edge）：
   - 点击右上角 **`连接算力`**
   - **后端地址**填：`http://127.0.0.1:8765`
   - **访问口令**填：第 1 步输出的 `TUNELAB_TOKEN`
   - 点击 **`测试并连接`**，右上角变为 **`已连 GPU`** 即接入成功！

> **关于浏览器 PNA（私有网络访问）提示**：`workbench/server.py` 已内置 `CORSMiddleware(allow_private_network=True)` 并响应 `Access-Control-Allow-Private-Network: true`。若 Chrome/Edge 弹出“允许此网站访问本地网络设备”，点击**允许**即可；若公司内网策略或浏览器禁止 HTTPS 页面访问 `127.0.0.1`，请使用下方的 **方案 2（HTTPS 代理）**。

### 方案 2：HTTPS 反向代理 / 隧道（直连公网 HTTPS 地址）

如果你希望通过公网 `https://...` 直接访问（如 Cloudflare Tunnel `cloudflared tunnel --url http://127.0.0.1:8765`、Caddy、Nginx 或云算力平台自带的 HTTPS 端口代理）：

```bash
export TUNELAB_TOKEN="rl-$(openssl rand -hex 12)"
echo "你的访问口令: $TUNELAB_TOKEN"
python -m uvicorn workbench.server:app --host 0.0.0.0 --port 8765
```

> **强制安全保护**：未设置 `TUNELAB_TOKEN`（或 `WORKBENCH_TOKEN`）时，后端仅允许本机回环请求，所有来自远程 IP 的 `/api/*` 请求都会被自动拦截并返回 **`403`**。

随后在 [`https://nickhuuu.github.io/tiny-agentic-rl/`](https://nickhuuu.github.io/tiny-agentic-rl/) 点击 **`连接算力`**，填入你的 `https://your-gpu-domain.example.com` 与口令即可连接。

---

## 4. 连接成功后的 3 分钟首训自检流程

首次接入实机 GPU 后，建议按以下顺序验证整条链路无误，再发起正式 250 步训练：

1. **检查显卡与权重目录**：确认左下角显示真实 GPU 型号与显存；进入 **步骤 02「模型与显存」** 点右上角 **`路径与依赖`**，确认页面已扫描到 `./models/Qwen3-...`（或手动填入你的本地模型路径）。
2. **跑一次环境自检**：进入 **步骤 01「数据与掩码」** 点右上角 **`环境自检与索引`** → 点击 **`启动环境自检 (check)`**，页面会自动切到步骤 05 实时滚动输出日志，确认零重叠审计与模拟器回放通过。
3. **1 步冒烟跑通全链路**：点击右上角时钟图标 **`实验配方与实机记录`** → 一键套用 **`快速链路冒烟方案 (1 步)`** → 依次在步骤 03 启动 1 步 SFT、步骤 04 启动 1 步 GRPO。
4. **横向对照与归档**：每次实机训练和评测都会自动保存在 `outputs/_workbench_runs/` 下，进入 **步骤 05「实验对照」** 即可叠加真实步级曲线、重命名方案、记录改进备注或一键回填参数继续迭代。

---

## 5. 常见排障 FAQ

| 现象 / 报错 | 原因 | 解决方法 |
|---|---|---|
| 连接报 **`403`**（`远程访问必须先设置 TUNELAB_TOKEN`） | 后端未设置 `TUNELAB_TOKEN` 就从非本机访问 | 在启动 `uvicorn` 前先 `export TUNELAB_TOKEN="..."`（PowerShell 用 `$env:TUNELAB_TOKEN="..."`）并重启服务 |
| 连接报 **`401`**（`访问口令无效`） | 网页输入的口令与服务端不一致或前后有空格 | 核对服务端 `TUNELAB_TOKEN` 原值并重新粘贴 |
| 顶栏显示 **`已连后端 (无GPU)`** | 后端可达，但宿主机 `nvidia-smi` 执行失败或容器未挂载 GPU | 在服务器终端运行 `nvidia-smi` 检查驱动与容器 `--gpus all` 挂载 |
| Chrome/Edge 连 `http://127.0.0.1:8765` 超时或被拦 | SSH 隧道未保持运行，或浏览器拦截了 HTTPS → 本地回环（PNA） | 先确认本地 SSH 隧道终端仍在运行、浏览器地址栏允许访问本地网络；若仍受限请改用方案 2（HTTPS 代理） |
| 点击训练立即报错找不到模型或索引 | 未下载本地权重目录或未执行 `prepare-env` | 按第 1 节下载 `Qwen3` 到 `./models/` 并执行 `python -X utf8 run.py prepare-env`（或直接在步骤 01 点「运行 prepare-env 构建索引」） |
| 端口 `8765` 已被占用 | 本机已有服务监听 8765 | 启动时换用 `--port 8777` 等空闲端口，并在 SSH 隧道与网页连接地址中同步修改端口 |

---

## 6. 安全、SSE 与本地持久化边界

- **口令不落盘**：前端输入的 `TUNELAB_TOKEN` 仅保存在当前浏览器页面内存中，绝不写入 `localStorage` 或 `cookie`，刷新页面后需重新输入。
- **SSE 断点续传与反代日志注意**：实时日志流 `/api/jobs/stream` 返回 `Cache-Control: no-cache, no-transform`、`X-Accel-Buffering: no` 与 `retry: 3000`，并在内存中保留最近 1,200 条带递增 `Last-Event-ID` 的事件以支持短暂断网续传。由于浏览器原生 `EventSource` 通过 `?token=` 携带口令，使用自建 Nginx/Caddy 反代时建议对 `/api/jobs/stream` 关闭 query string 访问日志（或优先使用方案 1 的 SSH 隧道）。
- **实验记录持久化**：所有实机 `sft` / `grpo` / `evaluate` 运行记录自动保存在已 gitignore 的 `outputs/_workbench_runs/<run_id>.json` 中，不污染代码仓库。
