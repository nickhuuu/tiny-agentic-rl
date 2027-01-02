# Remote GPU & Web Workbench Deployment Guide

**English** · [简体中文](DEPLOY.zh-CN.md) · [Back to README](README.md) · [Launch Live Workbench](https://nickhuuu.github.io/tiny-agentic-rl/)

**Tiny Agentic RL** ships a zero-build static web workbench on GitHub Pages ([`https://nickhuuu.github.io/tiny-agentic-rl/`](https://nickhuuu.github.io/tiny-agentic-rl/)) paired with a zero-intrusion thin FastAPI server (`workbench/server.py`).

You can configure all **LoRA SFT**, **Online Multi-Turn GRPO**, and **Evaluation** parameters directly in the online workbench, then connect a **CUDA + BF16 single-GPU host** over HTTPS or an SSH local tunnel to launch, monitor, stop, and horizontally compare real runs—without modifying `src/shopping_grpo/` or `environments/ShopSimulator/`.

---

## Quick Path Selector

| Your Scenario | What to Do | Where to Open |
|---|---|---|
| **Explore UI & archived Final-200 results** | Zero setup — browse the 5-step workbench, masking inspector, paired stats & Task #2449 replay | [Live Workbench](https://nickhuuu.github.io/tiny-agentic-rl/) |
| **Local NVIDIA GPU workstation** | Run Step 1 setup once, start `uvicorn` locally, and open the local URL (auto-detects GPU) | `http://127.0.0.1:8765/` |
| **Remote cloud GPU server (most common)** | Start `uvicorn` on the cloud host with `TUNELAB_TOKEN`, connect via SSH tunnel or HTTPS proxy | [Live Workbench](https://nickhuuu.github.io/tiny-agentic-rl/) → **`连接算力`** |

---

## 0. Hardware & Software Prerequisites

- Single NVIDIA GPU supporting **CUDA + BF16** (`nvidia-smi` required for live GPU telemetry):
  - **32 GB VRAM**: recommended for full `Qwen3-1.7B` 8,192-token multi-turn GRPO.
  - **16–24 GB VRAM**: run `Qwen3-0.6B` (8K ~9.6 GB) or reduce `--context-tokens` in Step 02.
  - **8 GB VRAM**: suitable for low-context smoke checks and UI integration; the sidebar VRAM meter automatically flags OOM risk.
- **Python 3.11+** with CUDA PyTorch (CUDA 12.8+ for Blackwell GPUs), `requirements-training.txt`, `requirements-simulator.txt`, and `requirements-workbench.txt`.
- Local `Qwen3-0.6B` / `Qwen3-1.7B` weight directories (`run.py` runs with `HF_HUB_OFFLINE=1`).

---

## 1. One-Time GPU Host Bootstrap (Required Before Real Training)

### Linux Cloud GPU (Bash)

```bash
git clone https://github.com/nickhuuu/tiny-agentic-rl.git
cd tiny-agentic-rl

python3 -m venv .venv
source .venv/bin/activate

# Install CUDA PyTorch (skip if your cloud image already includes CUDA PyTorch)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# Install training, embedded simulator, and lightweight web workbench dependencies
pip install -r requirements-training.txt
pip install -r requirements-simulator.txt
pip install -r requirements-workbench.txt

# Download local Qwen3 weights (example with huggingface-cli; ModelScope also works)
huggingface-cli download Qwen/Qwen3-1.7B --local-dir ./models/Qwen3-1.7B

# Verify catalog SHA-256 and build the local SQLite BM25 index (one-time)
python -X utf8 run.py prepare-env
```

### Windows GPU Workstation (PowerShell)

```powershell
git clone https://github.com/nickhuuu/tiny-agentic-rl.git
Set-Location .\tiny-agentic-rl

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-training.txt
python -m pip install -r requirements-simulator.txt
python -m pip install -r requirements-workbench.txt

# Place local Qwen3 weights under .\models\Qwen3-1.7B, then build the simulator index:
python -X utf8 run.py prepare-env
```

---

## 2. Local GPU Workstation (Same Machine)

```bash
# Linux / macOS (Bash)
python -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765
```

```powershell
# Windows (PowerShell)
python -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765
```

Open **`http://127.0.0.1:8765/`** in your browser. The UI automatically detects the same-origin backend, switches the top-right status to **`已连 GPU`** (or **`已连后端 (无GPU)`** if `nvidia-smi` is unavailable), streams real `nvidia-smi` GPU telemetry, and invokes `run.py` in isolated subprocesses.

> **Separate web and CUDA training environments?**  
> Point `WORKBENCH_TRAIN_PYTHON` to your CUDA training interpreter before starting `uvicorn`:
> ```bash
> export WORKBENCH_TRAIN_PYTHON="/opt/conda/envs/rl-cuda/bin/python"
> python -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765
> ```
> ```powershell
> $env:WORKBENCH_TRAIN_PYTHON = "D:\envs\rl-cuda\python.exe"
> python -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765
> ```

---

## 3. Connecting a Remote GPU Host from GitHub Pages (`https://nickhuuu.github.io/tiny-agentic-rl/`)

### Option A — SSH Local Port Forwarding (Recommended, Zero Public Port Exposure)

1. On the remote GPU server (**Linux Bash**):
   ```bash
   export TUNELAB_TOKEN="rl-$(openssl rand -hex 8)"
   echo "Token: $TUNELAB_TOKEN"
   python -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765
   ```
   *(Or on a **Windows PowerShell** GPU server:)*
   ```powershell
   $env:TUNELAB_TOKEN = "rl-$(-join ((1..16) | ForEach-Object { '{0:x}' -f (Get-Random -Max 16) }))"
   Write-Host "Token: $env:TUNELAB_TOKEN"
   python -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765
   ```
2. On your local machine, forward port `8765` (keep this terminal open):
   ```bash
   ssh -N -L 8765:127.0.0.1:8765 user@your-gpu-host
   ```
3. Open **`https://nickhuuu.github.io/tiny-agentic-rl/`** in Chrome or Edge, click **`连接算力`**:
   - **Backend URL**: `http://127.0.0.1:8765`
   - **Access Token**: paste your `TUNELAB_TOKEN`
   - Click **`测试并连接`**.

> **Private Network Access (PNA) note**: `workbench/server.py` enables `CORSMiddleware(allow_private_network=True)` and responds with `Access-Control-Allow-Private-Network: true` for Chrome/Edge PNA preflights. Enterprise policies or browsers that block HTTPS→loopback requests should use **Option B (HTTPS reverse proxy)**.

### Option B — HTTPS Reverse Proxy / Tunnel (Direct HTTPS Endpoint)

Expose port `8765` behind any HTTPS terminator (Cloudflare Tunnel `cloudflared tunnel --url http://127.0.0.1:8765`, Caddy, Nginx, or a cloud HTTPS proxy) **with `TUNELAB_TOKEN` set** (remote non-loopback requests are rejected with `403` whenever `TUNELAB_TOKEN` is unset):

```bash
export TUNELAB_TOKEN="rl-$(openssl rand -hex 12)"
python -m uvicorn workbench.server:app --host 0.0.0.0 --port 8765
```

Enter `https://your-gpu-domain.example.com` and your token in the **`连接算力`** panel on **`https://nickhuuu.github.io/tiny-agentic-rl/`**.

---

## 4. First 3-Minute Smoke Check After Connecting

1. Confirm the bottom-left card displays your real GPU model and VRAM; open Step 02 → **`路径与依赖`** to verify your `./models/Qwen3-...` directory is detected (or enter the path manually).
2. Open Step 01 → **`环境自检与索引`** → run **`启动环境自检 (check)`** to verify zero-overlap splits and simulator health in real time.
3. Click the top-right history icon → load the **`快速链路冒烟方案 (1 步)`** preset → run 1-step SFT and 1-step GRPO, then inspect curves and diff comparison in Step 05.

---

## 5. Troubleshooting FAQ

| Symptom | Cause | Fix |
|---|---|---|
| `403` (`TUNELAB_TOKEN` required) | Remote non-loopback client accessed backend without `TUNELAB_TOKEN` set | Export `TUNELAB_TOKEN` on the GPU server and restart `uvicorn` |
| `401` (Invalid token) | Token mismatch or stray whitespace | Copy the exact `TUNELAB_TOKEN` printed by the server |
| Top bar shows `已连后端 (无GPU)` | Server reachable, but `nvidia-smi` failed or container lacks GPU passthrough | Run `nvidia-smi` on the host / check `--gpus all` |
| HTTPS → `http://127.0.0.1:8765` blocked | SSH tunnel stopped or browser blocked PNA | Keep SSH tunnel open & click Allow on browser prompt, or switch to Option B (HTTPS proxy) |
| Training fails with missing model / index | Weights not downloaded or `prepare-env` not run yet | Complete Section 1 (download `Qwen3` + `python -X utf8 run.py prepare-env`) |

---

## 6. Security, SSE & Persistence Boundaries

- **Loopback-Only by Default**: When `TUNELAB_TOKEN` (or `WORKBENCH_TOKEN`) is unset, `/api/*` only accepts loopback clients (`127.0.0.1` / `::1`); remote clients receive `403`. When set, all `/api/*` routes require `X-TuneLab-Token`, `Authorization: Bearer`, or SSE `?token=` (`401` with CORS headers on mismatch).
- **SSE Token & Proxy Log Note**: Browser `EventSource` passes the session token via `?token=` on `/api/jobs/stream`. Tokens are never persisted to `localStorage`, but reverse proxies should disable query-string access logging (or prefer Option A SSH tunneling) to keep tokens out of HTTP access logs.
- **SSE Retention & Local Run Storage**: The server buffers the most recent 1,200 events in memory with monotonic IDs (`Last-Event-ID`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`, `retry: 3000`) for brief reconnects while the server process remains alive. Completed `sft`, `grpo`, and `evaluate` runs are stored locally under gitignored `outputs/_workbench_runs/<run_id>.json`.
