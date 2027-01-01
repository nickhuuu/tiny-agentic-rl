"""FastAPI workbench backend tests: endpoints, auth, PNA, validation, mocked subprocess & SSE."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import workbench.server as srv
from workbench.specs import parse_trainer_metric_line
from workbench.store import ExperimentStore


@pytest.fixture(autouse=True)
def reset_job_state(monkeypatch, tmp_path):
    monkeypatch.delenv("TUNELAB_TOKEN", raising=False)
    monkeypatch.delenv("WORKBENCH_TOKEN", raising=False)
    monkeypatch.setattr(srv, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(srv, "STORE", ExperimentStore(tmp_path / "runs"))
    srv.JOBS.running = False
    srv.JOBS.job_id = None
    srv.JOBS.command = None
    srv.JOBS.stage = "idle"
    srv.JOBS.stage_label = "空闲"
    srv.JOBS.last_error = None
    srv.JOBS.step_count = 0
    srv.JOBS.metrics.clear()
    srv.JOBS.events.clear()
    srv.JOBS.proc = None
    yield


def test_core_get_and_estimate_and_cli_preview():
    client = TestClient(srv.app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Tiny Agentic RL" in r_home.text
    assert "no-cache" in r_home.headers.get("cache-control", "")

    r_sys = client.get("/api/system")
    assert r_sys.status_code == 200
    sys_data = r_sys.json()
    assert "gpu" in sys_data and "job" in sys_data and sys_data["auth_required"] is False

    r_data = client.get("/api/workbench-data")
    assert r_data.status_code == 200
    wb = r_data.json()
    assert wb["splits"]["eval_final200"] == 200
    assert wb["splits"]["overlap"] == 0
    assert len(wb["final200"]["configs"]) == 4
    assert "grpo" in wb["trajectories_2449"]

    r_est = client.post("/api/estimate", json={"model_id": "qwen3-1.7b", "context_tokens": 8192, "lora_rank": 8, "stage": "grpo", "gpu_limit_gb": 32})
    assert r_est.status_code == 200
    assert r_est.json()["status"] == "ok"

    r_cli = client.post("/api/cli/preview", json={"shell": "bash"})
    assert r_cli.status_code == 200
    cmds = r_cli.json()["commands"]
    for key in ("prepare_env", "check", "sft", "grpo", "evaluate"):
        assert "run.py" in cmds[key]


def test_auth_guard_and_pna_headers(monkeypatch):
    monkeypatch.setenv("TUNELAB_TOKEN", "secret-rl-token")
    client = TestClient(srv.app)

    r_unauth = client.get("/api/system", headers={"Origin": "https://nickhuuu.github.io"})
    assert r_unauth.status_code == 401
    assert r_unauth.headers.get("access-control-allow-origin") == "*"

    r_ok_hdr = client.get("/api/system", headers={"X-TuneLab-Token": "secret-rl-token"})
    assert r_ok_hdr.status_code == 200 and r_ok_hdr.json()["auth_required"] is True

    r_ok_bearer = client.get("/api/system", headers={"Authorization": "Bearer secret-rl-token"})
    assert r_ok_bearer.status_code == 200

    r_ok_qs = client.get("/api/system?token=secret-rl-token")
    assert r_ok_qs.status_code == 200

    r_pna = client.options(
        "/api/system",
        headers={
            "Origin": "https://nickhuuu.github.io",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert r_pna.status_code in (200, 204)
    assert r_pna.headers.get("access-control-allow-private-network") == "true"


def test_remote_non_loopback_blocked_without_token(monkeypatch):
    monkeypatch.delenv("TUNELAB_TOKEN", raising=False)
    monkeypatch.delenv("WORKBENCH_TOKEN", raising=False)
    monkeypatch.setattr(srv, "_is_loopback_client", lambda req: False)
    client = TestClient(srv.app)
    r = client.get("/api/system")
    assert r.status_code == 403
    assert "TUNELAB_TOKEN" in r.json()["detail"]


def test_grpo_validation_blocks_illegal_configurations():
    client = TestClient(srv.app)

    r_no_ad = client.post("/api/jobs/grpo", json={"sft_adapter": "   "})
    assert r_no_ad.status_code == 400

    r_bad_batch = client.post("/api/jobs/grpo", json={
        "sft_adapter": "outputs/sft-17b/final",
        "batch_size": 1,
        "gradient_accumulation_steps": 5,
        "num_generations": 8,
    })
    assert r_bad_batch.status_code == 400
    assert "整数倍" in r_bad_batch.json()["detail"]


def test_metric_parser_supports_sft_and_grpo_dicts():
    sft_m = parse_trainer_metric_line("{'loss': 0.421, 'grad_norm': 0.31, 'learning_rate': 9.2e-05, 'epoch': 0.5}")
    assert sft_m is not None and sft_m["loss"] == pytest.approx(0.421)

    grpo_m = parse_trainer_metric_line("{'reward': 0.25, 'reward_std': 0.41, 'entropy': 0.092, 'completions/mean_length': 171.5}")
    assert grpo_m is not None and grpo_m["reward"] == pytest.approx(0.25)
    assert grpo_m["entropy"] == pytest.approx(0.092) and grpo_m["completion_length"] == pytest.approx(171.5)

    assert parse_trainer_metric_line("normal stdout log line") is None


def test_mocked_subprocess_job_and_sse_last_event_id(monkeypatch, tmp_path):
    """Spawn a safe fast Python stub on a real asyncio loop to test job orchestration, metrics & SSE Last-Event-ID."""
    import httpx

    monkeypatch.setattr(srv, "JOBS_DIR", tmp_path / "jobs")

    async def fake_spawn(argv):
        code = (
            "print('Workbench stub starting', flush=True)\n"
            "print(\"{'loss': 0.91, 'learning_rate': 0.0001, 'epoch': 0.2}\", flush=True)\n"
            "print(\"{'loss': 0.48, 'learning_rate': 0.00005, 'epoch': 1.0}\", flush=True)\n"
            "print('Saved LoRA adapter', flush=True)\n"
        )
        return await asyncio.create_subprocess_exec(
            sys.executable, "-c", code,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )

    monkeypatch.setattr(srv, "_spawn_run_py", fake_spawn)

    async def scenario():
        transport = httpx.ASGITransport(app=srv.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_start = await client.post("/api/jobs/sft", json={"model_path": "./models/Qwen3-0.6B", "output": "outputs/stub-sft"})
            assert r_start.status_code == 200
            assert r_start.json()["command"] == "sft"

            for _ in range(80):
                st = (await client.get("/api/system")).json()["job"]
                if not st["running"]:
                    break
                await asyncio.sleep(0.05)

            st = (await client.get("/api/system")).json()["job"]
            assert st["stage"] == "completed"
            assert st["step_count"] == 2
            assert len(srv.JOBS.metrics) == 2
            assert srv.JOBS.metrics[-1]["loss"] == pytest.approx(0.48)
            assert any(ev.get("type") == "done" for ev in srv.JOBS.events)
            # Verify monotonic _seq for Last-Event-ID incremental resume
            seqs = [ev["_seq"] for ev in srv.JOBS.events]
            assert seqs == sorted(seqs) and len(seqs) == len(set(seqs))

    asyncio.run(scenario())


def test_mocked_evaluate_job_emits_eval_done(monkeypatch, tmp_path):
    import httpx

    monkeypatch.setattr(srv, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(srv, "OUTPUTS_DIR", tmp_path / "outputs")

    async def fake_spawn(argv):
        payload = {
            "summary": {
                "split": "grpo/validation",
                "adapter": "outputs/grpo-17b/final",
                "tasks": 10,
                "strict_successes": 5,
                "mean_reward": 0.31,
                "reasons": {"gold_purchase": 5, "wrong_purchase": 5},
            },
            "episodes": [],
        }
        code = f"print({json.dumps(json.dumps(payload['summary']))}, flush=True)"
        return await asyncio.create_subprocess_exec(
            sys.executable, "-c", code,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )

    monkeypatch.setattr(srv, "_spawn_run_py", fake_spawn)

    async def scenario():
        transport = httpx.ASGITransport(app=srv.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.post("/api/jobs/evaluate", json={"split": "validation", "limit": 10, "output": ""})
            assert r.status_code == 200
            for _ in range(80):
                if not (await client.get("/api/system")).json()["job"]["running"]:
                    break
                await asyncio.sleep(0.05)

            assert srv.JOBS.stage == "completed"
            assert any(ev.get("type") == "eval_done" for ev in srv.JOBS.events)
            assert srv.JOBS.last_eval_result["summary"]["strict_successes"] == 5

    asyncio.run(scenario())


def test_mocked_stop_and_conflict_guard(monkeypatch, tmp_path):
    import httpx

    monkeypatch.setattr(srv, "JOBS_DIR", tmp_path / "jobs")

    async def fake_long_spawn(argv):
        code = "import time; print('sleeping', flush=True); time.sleep(30)"
        return await asyncio.create_subprocess_exec(
            sys.executable, "-c", code,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )

    monkeypatch.setattr(srv, "_spawn_run_py", fake_long_spawn)

    async def scenario():
        transport = httpx.ASGITransport(app=srv.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r1 = await client.post("/api/jobs/prepare-env")
            assert r1.status_code == 200
            r_dup = await client.post("/api/jobs/prepare-env")
            assert r_dup.status_code == 409

            r_stop = await client.post("/api/jobs/stop")
            assert r_stop.status_code == 200
            assert r_stop.json()["status"] == "stopping"

            for _ in range(80):
                if not (await client.get("/api/system")).json()["job"]["running"]:
                    break
                await asyncio.sleep(0.05)

            assert srv.JOBS.stage == "stopped"

    asyncio.run(scenario())


def test_telemetry_and_experiment_persistence_crud(monkeypatch, tmp_path):
    """Verify GPU telemetry endpoint, persistent experiment saving, note editing, eval linking, and deletion."""
    import httpx

    runs_dir = tmp_path / "runs"
    monkeypatch.setattr(srv, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(srv, "STORE", ExperimentStore(runs_dir))

    async def fake_sft(argv):
        code = (
            "print(\"{'loss': 0.88, 'learning_rate': 0.0001, 'epoch': 0.5}\", flush=True)\n"
            "print(\"{'loss': 0.31, 'learning_rate': 0.00005, 'epoch': 1.0}\", flush=True)\n"
        )
        return await asyncio.create_subprocess_exec(
            sys.executable, "-c", code, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )

    async def fake_eval(argv):
        payload = {"split": "evaluation/tasks", "adapter": "outputs/exp-sft-1/final", "tasks": 200, "strict_successes": 88, "mean_reward": 0.19, "reasons": {"gold_purchase": 88}}
        code = f"print({json.dumps(json.dumps(payload))}, flush=True)"
        return await asyncio.create_subprocess_exec(
            sys.executable, "-c", code, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )

    async def scenario():
        transport = httpx.ASGITransport(app=srv.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_tele = await client.get("/api/telemetry")
            assert r_tele.status_code == 200
            assert "gpu" in r_tele.json() and "gpu_history" in r_tele.json()

            monkeypatch.setattr(srv, "_spawn_run_py", fake_sft)
            r1 = await client.post("/api/jobs/sft", json={"model_path": "./models/Qwen3-0.6B", "output": "outputs/exp-sft-1", "run_name": "SFT-实验A"})
            assert r1.status_code == 200
            run_id = r1.json()["job_id"]
            for _ in range(80):
                if not (await client.get("/api/system")).json()["job"]["running"]:
                    break
                await asyncio.sleep(0.05)

            # Verify persisted experiment record + 4 archived baselines
            r_list = await client.get("/api/experiments")
            assert r_list.status_code == 200
            exps = r_list.json()["experiments"]
            assert any(e["run_id"] == run_id and e["summary"]["final_loss"] == pytest.approx(0.31) for e in exps)
            assert any(e["run_id"] == "archive-17b-grpo" for e in exps)

            # Update name & note
            r_patch = await client.patch(f"/api/experiments/{run_id}", json={"name": "SFT-调参对比A", "note": "r=8 收敛快且无过拟合"})
            assert r_patch.status_code == 200
            assert r_patch.json()["note"] == "r=8 收敛快且无过拟合"

            # Run mocked evaluate for same adapter and verify auto-linking back onto run_id
            monkeypatch.setattr(srv, "_spawn_run_py", fake_eval)
            r_ev = await client.post("/api/jobs/evaluate", json={"split": "final", "adapter": "outputs/exp-sft-1/final", "output": ""})
            assert r_ev.status_code == 200
            for _ in range(80):
                if not (await client.get("/api/system")).json()["job"]["running"]:
                    break
                await asyncio.sleep(0.05)

            r_det = await client.get(f"/api/experiments/{run_id}")
            assert r_det.status_code == 200
            assert r_det.json()["summary"]["strict_rate"] == pytest.approx(0.44)

            # Archived baseline cannot be deleted
            r_del_arch = await client.delete("/api/experiments/archive-17b-grpo")
            assert r_del_arch.status_code == 400

            # Live run can be deleted cleanly
            r_del = await client.delete(f"/api/experiments/{run_id}")
            assert r_del.status_code == 200
            assert (await client.get(f"/api/experiments/{run_id}")).status_code == 404

    asyncio.run(scenario())
