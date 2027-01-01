"""Zero-intrusion FastAPI backend bridging the visual workbench to run.py / src/shopping_grpo."""
from __future__ import annotations

import asyncio
import hmac
import inspect
import json
import logging
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("workbench.server")

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .schemas import (
    CheckRequest,
    CliPreviewRequest,
    EstimateRequest,
    EvaluateRequest,
    ExperimentUpdateRequest,
    GrpoRequest,
    PrepareEnvRequest,
    SftRequest,
)
from .store import ExperimentStore, format_auto_run_name, summarize_metrics
from .specs import (
    MODEL_SPECS,
    clean_log_line,
    discover_evaluations,
    discover_local_adapters,
    discover_local_models,
    discover_runs,
    estimate_vram,
    format_cli_command,
    parse_trainer_metric_line,
    read_gpu_stats,
    validate_and_build_cli,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
JOBS_DIR = OUTPUTS_DIR / "_workbench_jobs"
RUNS_DIR = OUTPUTS_DIR / "_workbench_runs"

app = FastAPI(title="Tiny Agentic RL Workbench", version="1.1.0")
GPU_HISTORY: deque[dict[str, Any]] = deque(maxlen=60)
STORE = ExperimentStore(RUNS_DIR)


def _expected_token() -> str:
    return (os.environ.get("TUNELAB_TOKEN") or os.environ.get("WORKBENCH_TOKEN") or "").strip()


def _extract_request_token(request: Request) -> str:
    auth = request.headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    for hdr in ("x-tunelab-token", "x-workbench-token"):
        val = request.headers.get(hdr, "").strip()
        if val:
            return val
    return request.query_params.get("token", "").strip()


def _is_loopback_client(request: Request) -> bool:
    host = (request.client.host if request.client else "") or ""
    return host in ("127.0.0.1", "::1", "localhost", "testclient", "")


@app.middleware("http")
async def _api_token_guard(request: Request, call_next):
    expected = _expected_token()
    if request.url.path.startswith("/api/") and request.method != "OPTIONS":
        if expected:
            provided = _extract_request_token(request)
            if not provided or not hmac.compare_digest(provided, expected):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "访问口令无效或未填写，请输入后端启动时设置的 TUNELAB_TOKEN"},
                )
        elif not _is_loopback_client(request):
            return JSONResponse(
                status_code=403,
                content={"detail": "远程访问必须先设置 TUNELAB_TOKEN 环境变量；未设置口令时仅允许本机回环访问"},
            )
    return await call_next(request)


_cors_kwargs: dict[str, Any] = {
    "allow_origins": ["*"],
    "allow_methods": ["*"],
    "allow_headers": ["*"],
}
if "allow_private_network" in inspect.signature(CORSMiddleware.__init__).parameters:
    _cors_kwargs["allow_private_network"] = True
app.add_middleware(CORSMiddleware, **_cors_kwargs)


@app.middleware("http")
async def _no_stale_static_cache_and_pna(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    if request.headers.get("access-control-request-private-network", "").lower() == "true":
        response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


class JobManager:
    """Single-GPU job runner isolating all execution inside run.py subprocesses."""

    def __init__(self) -> None:
        self.running: bool = False
        self.job_id: str | None = None
        self.command: str | None = None
        self.stage: str = "idle"
        self.stage_label: str = "空闲"
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.last_error: str | None = None
        self.last_argv: list[str] = []
        self.last_eval_result: dict[str, Any] | None = None
        self.step_count: int = 0
        self.metrics: list[dict[str, Any]] = []
        self.proc: asyncio.subprocess.Process | None = None
        self.events: deque[dict[str, Any]] = deque(maxlen=1200)
        self.subscribers: set[asyncio.Queue] = set()
        self._seq: int = 0

    def broadcast(self, event: dict[str, Any]) -> None:
        self._seq += 1
        stamped = {**event, "_seq": self._seq, "ts": round(time.time(), 3)}
        self.events.append(stamped)
        for q in list(self.subscribers):
            try:
                q.put_nowait(stamped)
            except asyncio.QueueFull:
                pass

    def status_payload(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "job_id": self.job_id,
            "command": self.command,
            "stage": self.stage,
            "stage_label": self.stage_label,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "step_count": self.step_count,
            "last_error": self.last_error,
            "cli_preview": format_cli_command(self.last_argv, "ps1") if self.last_argv else "",
        }


JOBS = JobManager()


def _load_static_workbench_data() -> dict[str, Any]:
    """Load real frozen data directly from repo files (falls back to scripts/export_static_data)."""
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from export_static_data import build_payload  # noqa: E402

    return build_payload()


_DATA_CACHE: dict[str, Any] | None = None


def _get_workbench_data() -> dict[str, Any]:
    global _DATA_CACHE
    if _DATA_CACHE is None:
        _DATA_CACHE = _load_static_workbench_data()
    return _DATA_CACHE


async def _spawn_run_py(argv: list[str]) -> asyncio.subprocess.Process:
    """Spawn `python -X utf8 run.py <argv>` cleanly in PROJECT_ROOT (overridable in tests or via WORKBENCH_TRAIN_PYTHON)."""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["WORLD_SIZE"] = "1"
    py_exe = (os.environ.get("WORKBENCH_TRAIN_PYTHON") or "").strip() or sys.executable
    return await asyncio.create_subprocess_exec(
        py_exe,
        "-X",
        "utf8",
        str(PROJECT_ROOT / "run.py"),
        *argv,
        cwd=str(PROJECT_ROOT),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=env,
    )


def _sample_gpu_point() -> dict[str, Any]:
    gpu = read_gpu_stats()
    if gpu.get("available"):
        GPU_HISTORY.append({
            "ts": round(time.time(), 1),
            "util_pct": gpu.get("util_pct", 0.0),
            "vram_used_gb": gpu.get("vram_used_gb", 0.0),
            "vram_total_gb": gpu.get("vram_total_gb", 0.0),
            "vram_pct": gpu.get("vram_pct", 0.0),
            "temp_c": gpu.get("temp_c", 0),
            "power_w": gpu.get("power_w"),
        })
    return gpu


def _save_experiment_snapshot(
    job_id: str,
    command: str,
    status: str,
    config_dict: dict[str, Any] | None = None,
    eval_summary: dict[str, Any] | None = None,
) -> None:
    if command not in ("sft", "grpo", "evaluate"):
        return
    try:
        existing = STORE.get(job_id)
        cfg = config_dict if config_dict is not None else (existing.get("config", {}) if existing else {})
        created = existing.get("created_at", JOBS.started_at or time.time()) if existing else (JOBS.started_at or time.time())
        finished = JOBS.finished_at if status != "running" else None
        duration = round(finished - created, 1) if finished else None
        summary = summarize_metrics(JOBS.metrics, existing.get("summary") if existing else None)
        if eval_summary:
            tasks = max(1, int(eval_summary.get("tasks", 0)))
            strict = int(eval_summary.get("strict_successes", 0))
            summary["strict_rate"] = round(strict / tasks, 4)
            summary["strict_successes"] = strict
            summary["eval_tasks"] = tasks
            summary["final_reward"] = round(float(eval_summary.get("mean_reward", 0.0)), 4)

        out_dir = str(cfg.get("output") or "")
        adapter_path = f"{out_dir.rstrip('/')}/final" if command in ("sft", "grpo") and out_dir else str(cfg.get("adapter") or "")
        default_name = (cfg.get("run_name") or "").strip() or format_auto_run_name(command, cfg, STORE.next_seq_num())
        rec = {
            "run_id": job_id,
            "name": existing.get("name", default_name) if existing else default_name,
            "source": "live",
            "command": command,
            "status": status,
            "created_at": created,
            "finished_at": finished,
            "duration_sec": duration,
            "model_id": cfg.get("model_id", "qwen3-1.7b"),
            "model_path": cfg.get("model_path", ""),
            "output_dir": out_dir,
            "adapter_path": adapter_path,
            "note": existing.get("note", "") if existing else "",
            "last_error": JOBS.last_error,
            "config": cfg,
            "summary": summary,
            "metrics": list(JOBS.metrics),
        }
        STORE.save(rec)
    except Exception as exc:
        LOGGER.warning("Failed to persist experiment snapshot %s: %s", job_id, exc)


def _persist_job_manifest(job_id: str, command: str, argv: list[str], status: str, extra: dict[str, Any] | None = None) -> None:
    try:
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "job_id": job_id,
            "command": command,
            "argv": argv,
            "status": status,
            "started_at": JOBS.started_at,
            "finished_at": JOBS.finished_at,
            "step_count": JOBS.step_count,
            "last_error": JOBS.last_error,
            **(extra or {}),
        }
        (JOBS_DIR / f"{job_id}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


async def _watch_job(
    proc: asyncio.subprocess.Process,
    job_id: str,
    command: str,
    argv: list[str],
    eval_output: str = "",
    config_dict: dict[str, Any] | None = None,
) -> None:
    assert proc.stdout is not None
    tail_lines: deque[str] = deque(maxlen=120)
    try:
        while True:
            raw_line = await proc.stdout.readline()
            if not raw_line:
                break
            cleaned = clean_log_line(raw_line.decode("utf-8", errors="replace"))
            if not cleaned:
                continue
            tail_lines.append(cleaned)
            metric = parse_trainer_metric_line(cleaned)
            if metric is not None:
                JOBS.step_count += 1
                point = {"step": JOBS.step_count, "command": command, **metric}
                JOBS.metrics.append(point)
                if JOBS.step_count % 5 == 0:
                    _save_experiment_snapshot(job_id, command, "running", config_dict)
                JOBS.broadcast({"type": "metric", "job_id": job_id, "command": command, "metric": point})
            else:
                JOBS.broadcast({"type": "log", "job_id": job_id, "command": command, "level": "info", "message": cleaned})

        rc = await proc.wait()
        JOBS.finished_at = time.time()
        if rc == 0:
            JOBS.stage = "completed"
            JOBS.stage_label = "已完成"
            eval_summary: dict[str, Any] | None = None
            if command == "evaluate":
                if eval_output and (PROJECT_ROOT / eval_output).is_file():
                    try:
                        eval_summary = json.loads((PROJECT_ROOT / eval_output).read_text(encoding="utf-8"))
                    except Exception:
                        eval_summary = None
                if eval_summary is None:
                    joined = "\n".join(tail_lines)
                    dec = json.JSONDecoder()
                    for pos in [i for i, ch in enumerate(joined) if ch == "{"]:
                        try:
                            obj, _ = dec.raw_decode(joined[pos:])
                            if isinstance(obj, dict) and "strict_successes" in obj and "tasks" in obj:
                                eval_summary = {"summary": obj, "episodes": []}
                                break
                        except Exception:
                            continue
                JOBS.last_eval_result = eval_summary
                if eval_summary:
                    STORE.attach_eval_result((config_dict or {}).get("adapter"), eval_summary.get("summary") or {})
                    JOBS.broadcast({"type": "eval_done", "job_id": job_id, "result": eval_summary})
            _persist_job_manifest(job_id, command, argv, "completed")
            _save_experiment_snapshot(job_id, command, "completed", config_dict, eval_summary=(eval_summary or {}).get("summary"))
            JOBS.broadcast({"type": "done", "job_id": job_id, "command": command, "returncode": rc})
        else:
            if JOBS.stage == "stopping":
                JOBS.stage = "stopped"
                JOBS.stage_label = "已手动停止"
                JOBS.last_error = None
                _persist_job_manifest(job_id, command, argv, "stopped")
                _save_experiment_snapshot(job_id, command, "stopped", config_dict)
                JOBS.broadcast({"type": "stopped", "job_id": job_id, "command": command, "returncode": rc})
            else:
                err_tail = " | ".join(list(tail_lines)[-3:]) if tail_lines else f"子进程退出码 {rc}"
                JOBS.stage = "error"
                JOBS.stage_label = "执行失败"
                JOBS.last_error = err_tail[:600]
                _persist_job_manifest(job_id, command, argv, "error")
                _save_experiment_snapshot(job_id, command, "error", config_dict)
                JOBS.broadcast({"type": "error", "job_id": job_id, "command": command, "returncode": rc, "message": JOBS.last_error})
    finally:
        JOBS.running = False
        JOBS.proc = None
        JOBS.broadcast({"type": "status", "job": JOBS.status_payload()})


async def _start_job(
    command: str,
    argv: list[str],
    eval_output: str = "",
    config_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if JOBS.running:
        raise HTTPException(status_code=409, detail=f"已有任务正在运行（{JOBS.command} / {JOBS.job_id}），请等待完成或先停止")

    job_id = time.strftime("%Y%m%d-%H%M%S") + f"-{command}"
    JOBS.running = True
    JOBS.job_id = job_id
    JOBS.command = command
    JOBS.stage = "running"
    JOBS.stage_label = f"运行中 · {command}"
    JOBS.started_at = time.time()
    JOBS.finished_at = None
    JOBS.last_error = None
    JOBS.last_argv = list(argv)
    JOBS.step_count = 0
    JOBS.metrics = []
    JOBS.events.clear()

    _persist_job_manifest(job_id, command, argv, "running")
    _save_experiment_snapshot(job_id, command, "running", config_dict)
    JOBS.broadcast({"type": "status", "job": JOBS.status_payload()})
    JOBS.broadcast({"type": "log", "job_id": job_id, "command": command, "level": "cmd", "message": "$ " + format_cli_command(argv, "bash").replace(" \\\n  ", " ")})

    try:
        proc = await _spawn_run_py(argv)
    except Exception as exc:
        JOBS.running = False
        JOBS.stage = "error"
        JOBS.stage_label = "启动失败"
        JOBS.last_error = str(exc)
        _persist_job_manifest(job_id, command, argv, "error")
        _save_experiment_snapshot(job_id, command, "error", config_dict)
        JOBS.broadcast({"type": "error", "job_id": job_id, "command": command, "message": str(exc)})
        raise HTTPException(status_code=500, detail=f"无法启动子进程：{exc}")

    JOBS.proc = proc
    asyncio.create_task(_watch_job(proc, job_id, command, argv, eval_output=eval_output, config_dict=config_dict))
    return {"job_id": job_id, "command": command, "status": "started", "argv": argv}


@app.get("/api/system")
async def api_system():
    gpu = await asyncio.to_thread(_sample_gpu_point)
    sim_index = PROJECT_ROOT / "environments" / "ShopSimulator" / "shop_env" / "search_engine"
    return {
        "gpu": gpu,
        "gpu_history": list(GPU_HISTORY)[-36:],
        "job": JOBS.status_payload(),
        "metrics_count": len(JOBS.metrics),
        "local_models": discover_local_models(PROJECT_ROOT),
        "local_adapters": discover_local_adapters(PROJECT_ROOT),
        "runs_count": len(discover_runs(PROJECT_ROOT)),
        "experiments_count": len(STORE.list_all(include_metrics=False)),
        "evals_count": len(discover_evaluations(PROJECT_ROOT)),
        "simulator_indexed": sim_index.is_dir() and any(sim_index.iterdir()),
        "python": sys.version.split()[0],
        "auth_required": bool(_expected_token()),
        "version": "1.1.0",
    }


@app.get("/api/telemetry")
async def api_telemetry():
    gpu = await asyncio.to_thread(_sample_gpu_point)
    return {
        "gpu": gpu,
        "gpu_history": list(GPU_HISTORY),
        "job": JOBS.status_payload(),
        "metrics": JOBS.metrics[-300:],
    }


@app.get("/api/experiments")
async def api_experiments():
    return {"experiments": STORE.list_all(include_metrics=True)}


@app.get("/api/experiments/{run_id}")
async def api_experiment_detail(run_id: str):
    rec = STORE.get(run_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"未找到实验记录：{run_id}")
    return rec


@app.patch("/api/experiments/{run_id}")
async def api_experiment_update(run_id: str, req: ExperimentUpdateRequest):
    try:
        return STORE.update_meta(run_id, name=req.name, note=req.note)
    except PermissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/experiments/{run_id}")
async def api_experiment_delete(run_id: str):
    if JOBS.running and JOBS.job_id == run_id:
        raise HTTPException(status_code=409, detail="无法删除正在运行中的实验记录")
    try:
        STORE.delete(run_id)
        return {"deleted": run_id}
    except PermissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/workbench-data")
async def api_workbench_data():
    data = await asyncio.to_thread(_get_workbench_data)
    return {
        **data,
        "models": list(MODEL_SPECS.values()),
        "local_models": discover_local_models(PROJECT_ROOT),
        "local_adapters": discover_local_adapters(PROJECT_ROOT),
    }


@app.post("/api/estimate")
async def api_estimate(req: EstimateRequest):
    if req.gpu_limit_gb is not None:
        limit = float(req.gpu_limit_gb)
    else:
        gpu = await asyncio.to_thread(read_gpu_stats)
        limit = float(gpu["vram_total_gb"]) if gpu.get("available") else 32.0
    return estimate_vram(
        model_id=req.model_id,
        context_tokens=req.context_tokens,
        lora_rank=req.lora_rank,
        batch_size=req.batch_size,
        beta=req.beta,
        stage=req.stage,
        gpu_limit_gb=limit,
    )


@app.get("/api/runs")
async def api_runs():
    manifests: list[dict[str, Any]] = []
    if JOBS_DIR.is_dir():
        for jf in sorted(JOBS_DIR.glob("*.json"), reverse=True)[:30]:
            try:
                manifests.append(json.loads(jf.read_text(encoding="utf-8")))
            except Exception:
                continue
    return {
        "runs": discover_runs(PROJECT_ROOT),
        "jobs": manifests,
        "adapters": discover_local_adapters(PROJECT_ROOT),
        "live_metrics": JOBS.metrics[-300:],
    }


@app.get("/api/evaluations")
async def api_evaluations():
    return {"evaluations": discover_evaluations(PROJECT_ROOT)}


@app.get("/api/evaluations/{eval_id}")
async def api_evaluation_detail(eval_id: str):
    if not eval_id or ".." in eval_id or "/" in eval_id or "\\" in eval_id:
        raise HTTPException(status_code=400, detail="非法的评测 ID")
    rel = eval_id.replace("__", "/")
    target = (PROJECT_ROOT / rel).resolve()
    outputs_root = OUTPUTS_DIR.resolve()
    if outputs_root not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="未找到指定评测文件")
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取评测文件失败：{exc}")


@app.post("/api/cli/preview")
async def api_cli_preview(req: CliPreviewRequest):
    try:
        prep_argv = validate_and_build_cli("prepare-env")
        chk_argv = validate_and_build_cli("check", req.check)
        sft_argv = validate_and_build_cli("sft", req.sft)
        grpo_argv = validate_and_build_cli("grpo", req.grpo)
        eval_argv = validate_and_build_cli("evaluate", req.evaluate)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return {
        "shell": req.shell,
        "commands": {
            "prepare_env": format_cli_command(prep_argv, req.shell),
            "check": format_cli_command(chk_argv, req.shell),
            "sft": format_cli_command(sft_argv, req.shell),
            "grpo": format_cli_command(grpo_argv, req.shell),
            "evaluate": format_cli_command(eval_argv, req.shell),
        },
    }


@app.post("/api/jobs/prepare-env")
async def api_job_prepare_env(_req: PrepareEnvRequest | None = None):
    argv = validate_and_build_cli("prepare-env")
    return await _start_job("prepare-env", argv)


@app.post("/api/jobs/check")
async def api_job_check(req: CheckRequest):
    try:
        argv = validate_and_build_cli("check", req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return await _start_job("check", argv)


@app.post("/api/jobs/sft")
async def api_job_sft(req: SftRequest):
    try:
        argv = validate_and_build_cli("sft", req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return await _start_job("sft", argv, config_dict=req.model_dump())


@app.post("/api/jobs/grpo")
async def api_job_grpo(req: GrpoRequest):
    try:
        argv = validate_and_build_cli("grpo", req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return await _start_job("grpo", argv, config_dict=req.model_dump())


@app.post("/api/jobs/evaluate")
async def api_job_evaluate(req: EvaluateRequest):
    try:
        argv = validate_and_build_cli("evaluate", req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return await _start_job("evaluate", argv, eval_output=req.output.strip(), config_dict=req.model_dump())


@app.post("/api/jobs/stop")
async def api_job_stop():
    if not JOBS.running or JOBS.proc is None:
        return {"status": "not_running"}
    JOBS.stage = "stopping"
    JOBS.stage_label = "正在停止…"
    JOBS.broadcast({"type": "status", "job": JOBS.status_payload()})
    try:
        JOBS.proc.terminate()
    except ProcessLookupError:
        pass
    return {"status": "stopping", "job_id": JOBS.job_id}


@app.get("/api/jobs/stream")
async def api_job_stream(request: Request):
    queue: asyncio.Queue = asyncio.Queue(maxsize=300)
    JOBS.subscribers.add(queue)
    raw_last = request.headers.get("last-event-id", "") or request.query_params.get("last_event_id", "")
    last_seq = int(raw_last) if str(raw_last).isdigit() else 0

    async def gen():
        try:
            yield "retry: 3000\n\n"
            for ev in list(JOBS.events):
                seq = int(ev.get("_seq", 0))
                if seq <= last_seq:
                    continue
                yield f"id: {seq}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
            while True:
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                    seq = int(ev.get("_seq", 0))
                    yield f"id: {seq}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            JOBS.subscribers.discard(queue)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))
