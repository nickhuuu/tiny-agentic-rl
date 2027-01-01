"""Model specifications, VRAM estimator, GPU telemetry, CLI builder, and log parser."""
from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from .schemas import CheckRequest, EvaluateRequest, GrpoRequest, SftRequest

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen3-1.7b": {
        "id": "qwen3-1.7b",
        "label": "Qwen3-1.7B",
        "path": "./models/Qwen3-1.7B",
        "params_b": 1.72,
        "num_layers": 28,
        "hidden_size": 2048,
        "num_q_heads": 16,
        "num_kv_heads": 8,
        "head_dim": 128,
        "weight_bf16_gb": 3.44,
        "act_8k_gb": 8.4,
    },
    "qwen3-0.6b": {
        "id": "qwen3-0.6b",
        "label": "Qwen3-0.6B",
        "path": "./models/Qwen3-0.6B",
        "params_b": 0.60,
        "num_layers": 28,
        "hidden_size": 1024,
        "num_q_heads": 16,
        "num_kv_heads": 8,
        "head_dim": 128,
        "weight_bf16_gb": 1.20,
        "act_8k_gb": 4.8,
    },
    "custom": {
        "id": "custom",
        "label": "自定义本地模型",
        "path": "./models/Qwen3-Custom",
        "params_b": 1.72,
        "num_layers": 28,
        "hidden_size": 2048,
        "num_q_heads": 16,
        "num_kv_heads": 8,
        "head_dim": 128,
        "weight_bf16_gb": 3.44,
        "act_8k_gb": 8.4,
    },
}


def get_model_spec(model_id: str) -> dict[str, Any]:
    return MODEL_SPECS.get(model_id, MODEL_SPECS["qwen3-1.7b"])


def _parse_float_opt(raw: str) -> float | None:
    s = raw.strip()
    if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def read_gpu_stats() -> dict[str, Any]:
    """Read local NVIDIA GPU telemetry via nvidia-smi (Windows, Linux, WSL2)."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit",
        "--format=csv,noheader,nounits",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
        if res.returncode != 0 or not res.stdout.strip():
            return {"available": False, "error": res.stderr.strip() or "nvidia-smi 无输出"}
        line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        name = parts[0]
        used_mb = _parse_float_opt(parts[1]) or 0.0
        total_mb = _parse_float_opt(parts[2]) or 0.0
        util = _parse_float_opt(parts[3]) if len(parts) > 3 else 0.0
        temp = _parse_float_opt(parts[4]) if len(parts) > 4 else 0.0
        power_w = _parse_float_opt(parts[5]) if len(parts) > 5 else None
        power_limit_w = _parse_float_opt(parts[6]) if len(parts) > 6 else None
        return {
            "available": True,
            "name": name,
            "vram_used_gb": round(used_mb / 1024.0, 2),
            "vram_total_gb": round(total_mb / 1024.0, 2),
            "vram_pct": round((used_mb / total_mb) * 100.0, 1) if total_mb else 0.0,
            "util_pct": round(util or 0.0, 1),
            "temp_c": int(round(temp or 0.0)),
            "power_w": round(power_w, 1) if power_w is not None else None,
            "power_limit_w": round(power_limit_w, 1) if power_limit_w is not None else None,
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def estimate_vram(
    model_id: str = "qwen3-1.7b",
    context_tokens: int = 8192,
    lora_rank: int = 8,
    batch_size: int = 1,
    beta: float = 0.0,
    stage: str = "grpo",
    gpu_limit_gb: float = 32.0,
    no_ckpt_hypothetical: bool = False,
) -> dict[str, Any]:
    """Authoritative single-GPU BF16 + LoRA (q/k/v/o) VRAM estimator; mirrors frontend/adapter.js."""
    spec = get_model_spec(model_id)
    r = max(1, int(lora_rank))
    h = spec["hidden_size"]
    q_dim = spec["num_q_heads"] * spec["head_dim"]
    kv_dim = spec["num_kv_heads"] * spec["head_dim"]
    trainable = spec["num_layers"] * r * ((h + q_dim) + (h + kv_dim) + (h + kv_dim) + (q_dim + h))
    ratio_pct = round((trainable / (spec["params_b"] * 1e9)) * 100.0, 2)
    ckpt_mb = round((trainable * 4.0) / (1024.0 * 1024.0), 1)

    is_grpo = stage == "grpo"
    ref_gb = spec["weight_bf16_gb"] if (is_grpo and float(beta) > 0.0) else 0.0
    v_model = round(spec["weight_bf16_gb"] + ref_gb, 2)
    v_opt = round(((trainable * 16.0) + 96.0 * 1024.0 * 1024.0) / (1024.0**3), 2)
    ctx_mult = (max(256, int(context_tokens)) / 8192.0) ** 1.18
    ckpt_mult = 2.35 if no_ckpt_hypothetical else 1.0
    v_act = round(spec["act_8k_gb"] * ctx_mult * ckpt_mult * (1.42 if is_grpo else 0.92) * max(1, int(batch_size)), 2)
    v_sys = 1.45
    total = round(v_model + v_opt + v_act + v_sys, 2)
    limit = round(float(gpu_limit_gb), 2)

    status = "ok"
    verdict = f"在 {limit:g} GB 显存预算内余量充足"
    if total > limit - 0.6:
        status = "oom"
        verdict = f"预估峰值超出 {limit:g} GB 显存上限"
    elif total > limit - 3.0:
        status = "tight"
        verdict = f"预估峰值接近 {limit:g} GB 显存边界"

    return {
        "model_id": spec["id"],
        "model_label": spec["label"],
        "stage": stage,
        "model_gb": v_model,
        "opt_gb": v_opt,
        "act_gb": v_act,
        "sys_gb": v_sys,
        "total_gb": total,
        "limit_gb": limit,
        "status": status,
        "verdict": verdict,
        "lora": {
            "rank": r,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "trainable_params": trainable,
            "ratio_pct": ratio_pct,
            "ckpt_mb": ckpt_mb,
        },
    }


def _fmt_lr(lr: float) -> str:
    return f"{float(lr):.1e}"


def validate_and_build_cli(command: str, req: Any | None = None) -> list[str]:
    """Validate backend constraints and build argv after `python -X utf8 run.py`."""
    if command == "prepare-env":
        return ["prepare-env"]

    if req is None:
        raise ValueError(f"command `{command}` requires request parameters")

    if not req.model_path.strip():
        raise ValueError("必须填写本地 Qwen3 模型权重目录 (--model)")
    if req.observation_tokens < 64 or req.turn_tokens >= req.context_tokens:
        raise ValueError("约束不满足：observation_tokens >= 64 且 turn_tokens < context_tokens")

    argv: list[str] = ["--model", req.model_path.strip()]
    if req.tokenizer_backend != "fast":
        argv += ["--tokenizer-backend", req.tokenizer_backend]
    if req.trl_source.strip():
        argv += ["--trl-source", req.trl_source.strip()]

    argv.append(command)
    argv += [
        "--context-tokens", str(req.context_tokens),
        "--turn-tokens", str(req.turn_tokens),
        "--observation-tokens", str(req.observation_tokens),
        "--seed", str(req.seed),
    ]

    if command == "check":
        assert isinstance(req, CheckRequest)
        if req.audit_sft:
            argv.append("--audit-sft")
        if req.cuda_generate:
            argv.append("--cuda-generate")
        if req.simulator:
            argv.append("--simulator")
        return argv

    if command == "sft":
        assert isinstance(req, SftRequest)
        if not req.output.strip():
            raise ValueError("必须指定 SFT 输出目录 (--output)")
        argv += [
            "--output", req.output.strip(),
            "--batch-size", str(req.batch_size),
            "--gradient-accumulation-steps", str(req.gradient_accumulation_steps),
            "--learning-rate", _fmt_lr(req.learning_rate),
            "--epochs", str(req.epochs),
            "--warmup-ratio", str(req.warmup_ratio),
            "--weight-decay", str(req.weight_decay),
            "--max-grad-norm", str(req.max_grad_norm),
            "--lr-scheduler-type", req.lr_scheduler_type,
            "--save-steps", str(req.save_steps),
            "--lora-rank", str(req.lora_rank),
            "--lora-alpha", str(req.lora_alpha),
            "--swanlab-mode", req.swanlab_mode,
        ]
        if req.max_steps is not None:
            argv += ["--max-steps", str(req.max_steps)]
        if req.resume_from_checkpoint.strip():
            argv += ["--resume-from-checkpoint", req.resume_from_checkpoint.strip()]
        if req.validate_each_epoch:
            argv.append("--validate")
        if req.swanlab_mode != "disabled" and req.swanlab_project.strip():
            argv += ["--swanlab-project", req.swanlab_project.strip()]
        if req.run_name.strip():
            argv += ["--run-name", req.run_name.strip()]
        return argv

    if command == "grpo":
        assert isinstance(req, GrpoRequest)
        if not req.sft_adapter.strip():
            raise ValueError("GRPO 必须指定已训练完成的阶段一 SFT Adapter 路径 (--sft-adapter)")
        if not req.output.strip():
            raise ValueError("必须指定 GRPO 输出目录 (--output)")
        if req.num_generations < 2 or not (0.0 < req.temperature <= 2.0):
            raise ValueError("GRPO 要求 num_generations >= 2 且 0 < temperature <= 2")
        eff = req.batch_size * req.gradient_accumulation_steps
        if eff % req.num_generations != 0:
            raise ValueError(
                f"GRPO 约束冲突：batch_size × gradient_accumulation_steps ({eff}) 必须是 num_generations ({req.num_generations}) 的整数倍"
            )
        argv += [
            "--sft-adapter", req.sft_adapter.strip(),
            "--output", req.output.strip(),
            "--max-turns", str(req.max_turns),
            "--temperature", str(req.temperature),
            "--batch-size", str(req.batch_size),
            "--gradient-accumulation-steps", str(req.gradient_accumulation_steps),
            "--num-generations", str(req.num_generations),
            "--learning-rate", _fmt_lr(req.learning_rate),
            "--epochs", str(req.epochs),
            "--warmup-ratio", str(req.warmup_ratio),
            "--weight-decay", str(req.weight_decay),
            "--max-grad-norm", str(req.max_grad_norm),
            "--lr-scheduler-type", req.lr_scheduler_type,
            "--beta", str(req.beta),
            "--epsilon", str(req.epsilon),
            "--save-steps", str(req.save_steps),
            "--swanlab-mode", req.swanlab_mode,
        ]
        if req.max_steps is not None:
            argv += ["--max-steps", str(req.max_steps)]
        if req.resume_from_checkpoint.strip():
            argv += ["--resume-from-checkpoint", req.resume_from_checkpoint.strip()]
        if req.swanlab_mode != "disabled" and req.swanlab_project.strip():
            argv += ["--swanlab-project", req.swanlab_project.strip()]
        if req.run_name.strip():
            argv += ["--run-name", req.run_name.strip()]
        return argv

    if command == "evaluate":
        assert isinstance(req, EvaluateRequest)
        argv += [
            "--split", req.split,
            "--max-turns", str(req.max_turns),
            "--temperature", str(req.temperature),
        ]
        if req.do_sample:
            argv.append("--do-sample")
        if req.adapter.strip():
            argv += ["--adapter", req.adapter.strip()]
        if req.limit is not None:
            argv += ["--limit", str(req.limit)]
        if req.output.strip():
            argv += ["--output", req.output.strip()]
        return argv

    raise ValueError(f"unsupported command: {command}")


def format_cli_command(argv: list[str], shell: str = "ps1") -> str:
    """Format an argv list as a clean, copy-ready PowerShell or Bash command."""
    cont = " `" if shell == "ps1" else " \\"

    def _q(tok: str) -> str:
        if any(ch in tok for ch in (" ", "\t", "(", ")", "'")) or "/" in tok or "\\" in tok:
            return f'"{tok}"'
        return tok

    parts = ["python", "-X", "utf8", "run.py"] + [_q(a) for a in argv]
    if len(parts) <= 7:
        return " ".join(parts)

    lines: list[str] = []
    cur: list[str] = []
    for tok in parts:
        if tok.startswith("--") and len(" ".join(cur)) > 58:
            lines.append(" ".join(cur) + cont)
            cur = ["  " + tok]
        else:
            cur.append(tok)
    if cur:
        lines.append(" ".join(cur))
    return "\n".join(lines)


def discover_local_models(root: Path) -> list[dict[str, str]]:
    """Scan local `./models` and `../models` for directories containing config.json."""
    found: list[dict[str, str]] = []
    seen: set[Path] = set()
    for base in (root / "models", root.parent / "models"):
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir()):
            if child.is_dir() and (child / "config.json").is_file():
                resolved = child.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                try:
                    rel = "./" + child.relative_to(root).as_posix()
                except ValueError:
                    rel = child.as_posix()
                found.append({"name": child.name, "path": rel})
    return found


def discover_local_adapters(root: Path) -> list[dict[str, Any]]:
    """Scan `outputs/` for valid LoRA adapters containing adapter_config.json."""
    out_dir = root / "outputs"
    if not out_dir.is_dir():
        return []
    adapters: list[dict[str, Any]] = []
    for cfg_file in sorted(out_dir.rglob("adapter_config.json"), reverse=True):
        ad_dir = cfg_file.parent
        rel = ad_dir.relative_to(root).as_posix()
        profile_file = ad_dir / "shopping_run.json"
        profile: dict[str, Any] = {}
        if profile_file.is_file():
            try:
                profile = json.loads(profile_file.read_text(encoding="utf-8"))
            except Exception:
                profile = {}
        adapters.append({
            "path": rel,
            "name": ad_dir.parent.name + "/" + ad_dir.name if ad_dir.parent != out_dir else ad_dir.name,
            "command": profile.get("command", "adapter"),
            "model": profile.get("model", ""),
            "mtime": int(cfg_file.stat().st_mtime),
        })
    return adapters


def discover_runs(root: Path) -> list[dict[str, Any]]:
    """Collect real training/job records from outputs/*/final/shopping_run.json and workbench manifests."""
    out_dir = root / "outputs"
    if not out_dir.is_dir():
        return []
    runs: list[dict[str, Any]] = []
    for profile_file in sorted(out_dir.rglob("shopping_run.json"), reverse=True):
        try:
            data = json.loads(profile_file.read_text(encoding="utf-8"))
            ad_dir = profile_file.parent
            runs.append({
                "id": ad_dir.parent.name,
                "command": data.get("command", "train"),
                "adapter_path": ad_dir.relative_to(root).as_posix(),
                "model": data.get("model", ""),
                "learning_rate": data.get("learning_rate"),
                "max_steps": data.get("max_steps"),
                "epochs": data.get("epochs"),
                "lora_rank": data.get("lora_rank"),
                "num_generations": data.get("num_generations"),
                "mtime": int(profile_file.stat().st_mtime),
            })
        except Exception:
            continue
    return runs


def discover_evaluations(root: Path) -> list[dict[str, Any]]:
    """Discover real run.py evaluate JSON outputs stored under outputs/."""
    out_dir = root / "outputs"
    if not out_dir.is_dir():
        return []
    evals: list[dict[str, Any]] = []
    for jf in sorted(out_dir.rglob("*.json"), reverse=True):
        if jf.name in ("shopping_run.json", "adapter_config.json", "trainer_state.json", "config.json"):
            continue
        if "_workbench_jobs" in jf.parts:
            continue
        try:
            obj = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        summary = obj.get("summary") if isinstance(obj, dict) else None
        if not isinstance(summary, dict) or "strict_successes" not in summary or "tasks" not in summary:
            continue
        rel = jf.relative_to(root).as_posix()
        tasks = max(1, int(summary.get("tasks", 0)))
        strict = int(summary.get("strict_successes", 0))
        evals.append({
            "id": rel.replace("/", "__"),
            "path": rel,
            "filename": jf.name,
            "split": summary.get("split", "final"),
            "adapter": summary.get("adapter"),
            "tasks": tasks,
            "strict_successes": strict,
            "strict_rate": round(strict / tasks, 4),
            "mean_reward": round(float(summary.get("mean_reward", 0.0)), 4),
            "reasons": summary.get("reasons", {}),
            "mtime": int(jf.stat().st_mtime),
        })
    return evals


_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\r")
_DICT_LINE_RE = re.compile(r"^\{\s*'[A-Za-z0-9_/\-.]+'\s*:")


def clean_log_line(raw: str) -> str:
    return _ANSI_RE.sub("", raw).strip()


def parse_trainer_metric_line(cleaned: str) -> dict[str, Any] | None:
    """Parse HuggingFace / TRL SFT & GRPO dict log lines into structured metric points."""
    if not cleaned.startswith("{") or not cleaned.endswith("}") or not _DICT_LINE_RE.match(cleaned):
        return None
    try:
        parsed = ast.literal_eval(cleaned)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    numeric: dict[str, float] = {}
    for k, v in parsed.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            numeric[str(k)] = float(v)
    if not numeric:
        return None

    metric: dict[str, Any] = {"raw": numeric}
    if "loss" in numeric:
        metric["loss"] = numeric["loss"]
    if "eval_loss" in numeric:
        metric["eval_loss"] = numeric["eval_loss"]
    if "learning_rate" in numeric:
        metric["learning_rate"] = numeric["learning_rate"]
    if "grad_norm" in numeric:
        metric["grad_norm"] = numeric["grad_norm"]
    if "epoch" in numeric:
        metric["epoch"] = numeric["epoch"]
    if "entropy" in numeric:
        metric["entropy"] = numeric["entropy"]
    if "kl" in numeric:
        metric["kl"] = numeric["kl"]
    for rk in ("reward", "rewards/shop_reward/mean", "reward_mean"):
        if rk in numeric:
            metric["reward"] = numeric[rk]
            break
    for sk in ("reward_std", "rewards/shop_reward/std"):
        if sk in numeric:
            metric["reward_std"] = numeric[sk]
            break
    for lk in ("completions/mean_length", "completion_length"):
        if lk in numeric:
            metric["completion_length"] = numeric[lk]
            break
    return metric
