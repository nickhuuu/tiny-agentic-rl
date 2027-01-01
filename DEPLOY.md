# Remote GPU & Web Workbench Deployment Guide

**Tiny Agentic RL** ships a zero-build static web workbench on GitHub Pages (**`https://nickhuuu.github.io/tiny-agentic-rl/`**) paired with a zero-intrusion thin FastAPI server (`workbench/server.py`).

You can configure all **LoRA SFT**, **Online Multi-Turn GRPO**, and **Evaluation** parameters directly in the online workbench, then connect a **CUDA + BF16 single-GPU host** (with local `Qwen3` weights and prepared `ShopSimulator` index) over HTTPS or an SSH local tunnel to launch, monitor, stop, and horizontally compare real runs—without modifying `src/shopping_grpo/` or `environments/ShopSimulator/`.

---

## Prerequisites on the GPU Host

- Single NVIDIA GPU supporting **CUDA + BF16** (32 GB recommended for full `Qwen3-1.7B` 8K multi-turn GRPO; `nvidia-smi` required for live GPU telemetry).
- Python 3.11+ environment with CUDA PyTorch, `requirements-training.txt`, `requirements-simulator.txt`, and `requirements-workbench.txt`.
- Local `Qwen3-0.6B` / `Qwen3-1.7B` model directories (`run.py` runs with `HF_HUB_OFFLINE=1`).

---

## 1. Local GPU Workstation (Same Machine)

### Linux / macOS (Bash)

```bash
pip install -r requirements-workbench.txt
python -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765
```

### Windows (PowerShell)

```powershell
python -m pip install -r requirements-workbench.txt
python -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765
```

Open **`http://127.0.0.1:8765/`** in your browser. The UI automatically detects the same-origin backend (`已连后端`), streams `nvidia-smi` GPU telemetry, and invokes `run.py` in isolated subprocesses.

> **Separate web and CUDA training environments?**  
> Point `WORKBENCH_TRAIN_PYTHON` to your CUDA training interpreter before starting `uvicorn`:
> ```powershell
> $env:WORKBENCH_TRAIN_PYTHON = "D:\envs\rl-cuda\python.exe"
> python -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765
> ```

---

## 2. Connecting a Remote GPU Host from GitHub Pages (`https://nickhuuu.github.io/tiny-agentic-rl/`)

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
2. On your local machine, forward port `8765`:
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

## 3. Security, SSE & Persistence Boundaries

- **Loopback-Only by Default**: When `TUNELAB_TOKEN` (or `WORKBENCH_TOKEN`) is unset, `/api/*` only accepts loopback clients (`127.0.0.1` / `::1`); remote clients receive `403`. When set, all `/api/*` routes require `X-TuneLab-Token`, `Authorization: Bearer`, or SSE `?token=` (`401` with CORS headers on mismatch).
- **SSE Token & Proxy Log Note**: Browser `EventSource` passes the session token via `?token=` on `/api/jobs/stream`. Tokens are never persisted to `localStorage`, but reverse proxies should disable query-string access logging (or prefer Option A SSH tunneling) to keep tokens out of HTTP access logs.
- **SSE Retention & Local Run Storage**: The server buffers the most recent 1,200 events in memory with monotonic IDs (`Last-Event-ID`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`, `retry: 3000`) for brief reconnects while the server process remains alive. Completed `sft`, `grpo`, and `evaluate` runs are stored locally under gitignored `outputs/_workbench_runs/<run_id>.json`.
