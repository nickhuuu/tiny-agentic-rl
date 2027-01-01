"""Persistent experiment run store & archived baseline catalog for horizontal run comparison."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


def format_auto_run_name(command: str, cfg: dict[str, Any], seq_num: int) -> str:
    """Build concise, engineering-grade display names: e.g. `1.7B GRPO · G8 · lr1e-5 · R01`."""
    raw_model = str(cfg.get("model_id") or cfg.get("model_path") or "1.7B")
    scale = "0.6B" if "0.6" in raw_model else ("1.7B" if "1.7" in raw_model else "Custom")
    cmd = (command or "run").lower()
    tag = f"R{seq_num:02d}"
    lr = cfg.get("learning_rate")
    lr_str = f"lr{float(lr):.0e}".replace("e-0", "e-") if lr else ""
    if cmd == "grpo":
        g = cfg.get("num_generations", 8)
        parts = [f"{scale} GRPO", f"G{g}", lr_str, tag]
    elif cmd == "sft":
        r = cfg.get("lora_rank", 8)
        parts = [f"{scale} SFT", f"r{r}", lr_str, tag]
    else:
        sp = cfg.get("split", "final")
        parts = [f"{scale} Eval", str(sp), tag]
    return " · ".join(p for p in parts if p)


def archived_baseline_experiments() -> list[dict[str, Any]]:
    """Canonical archived experiments from the frozen Final-200 2x2 factorial study."""
    return [
        {
            "run_id": "archive-17b-grpo",
            "name": "1.7B GRPO · G8 · β0",
            "source": "archived",
            "command": "grpo",
            "status": "completed",
            "created_at": 1767225600,
            "finished_at": 1767241800,
            "duration_sec": 16200,
            "model_id": "qwen3-1.7b",
            "model_path": "./models/Qwen3-1.7B",
            "output_dir": "outputs/grpo-17b",
            "adapter_path": "outputs/grpo-17b/final",
            "note": "主实验最优方案：1.7B SFT 热启动 + Online GRPO 250 步 (G=8, β=0)，Final-200 严格成功率 48.5% (+8.5 pp, McNemar p=0.0033)。",
            "config": {
                "model_id": "qwen3-1.7b", "context_tokens": 8192, "observation_tokens": 1024, "turn_tokens": 128, "max_turns": 36,
                "lora_rank": 8, "lora_alpha": 16, "learning_rate": 1e-5, "batch_size": 1, "gradient_accumulation_steps": 8,
                "num_generations": 8, "temperature": 0.9, "beta": 0.0, "epsilon": 0.2, "max_steps": 250, "lr_scheduler_type": "linear",
                "sft_adapter": "outputs/sft-17b/final", "seed": 42,
            },
            "summary": {
                "steps": 250, "final_loss": None, "final_reward": 0.2468, "best_reward": None,
                "final_entropy": 0.099, "mean_length": 169.0, "strict_rate": 0.485, "strict_successes": 97, "eval_tasks": 200,
            },
            "metrics": [],
        },
        {
            "run_id": "archive-17b-sft",
            "name": "1.7B SFT · r8 · 2ep",
            "source": "archived",
            "command": "sft",
            "status": "completed",
            "created_at": 1767218400,
            "finished_at": 1767222000,
            "duration_sec": 3600,
            "model_id": "qwen3-1.7b",
            "model_path": "./models/Qwen3-1.7B",
            "output_dir": "outputs/sft-17b",
            "adapter_path": "outputs/sft-17b/final",
            "note": "动作掩码滑窗 SFT (2 epochs, r=8, α=16)，工具格式完全收敛，Final-200 严格成功率 40.0%。",
            "config": {
                "model_id": "qwen3-1.7b", "context_tokens": 8192, "observation_tokens": 1024, "turn_tokens": 128, "max_turns": 36,
                "lora_rank": 8, "lora_alpha": 16, "learning_rate": 1e-4, "batch_size": 1, "gradient_accumulation_steps": 8,
                "epochs": 2, "lr_scheduler_type": "linear", "seed": 42,
            },
            "summary": {
                "steps": 204, "final_loss": 0.154, "final_reward": 0.104, "best_reward": None,
                "final_entropy": None, "mean_length": None, "strict_rate": 0.40, "strict_successes": 80, "eval_tasks": 200,
            },
            "metrics": [],
        },
        {
            "run_id": "archive-06b-grpo",
            "name": "0.6B GRPO · G8 · β0",
            "source": "archived",
            "command": "grpo",
            "status": "completed",
            "created_at": 1767210000,
            "finished_at": 1767217200,
            "duration_sec": 7200,
            "model_id": "qwen3-0.6b",
            "model_path": "./models/Qwen3-0.6B",
            "output_dir": "outputs/grpo-06b",
            "adapter_path": "outputs/grpo-06b/final",
            "note": "0.6B 轻量模型在线强化 250 步，Final-200 从 34.0% 提升至 39.0% (+5.0 pp)，接近 1.7B 纯 SFT 水平。",
            "config": {
                "model_id": "qwen3-0.6b", "context_tokens": 8192, "observation_tokens": 1024, "turn_tokens": 128, "max_turns": 36,
                "lora_rank": 8, "lora_alpha": 16, "learning_rate": 1e-5, "batch_size": 1, "gradient_accumulation_steps": 8,
                "num_generations": 8, "temperature": 0.9, "beta": 0.0, "epsilon": 0.2, "max_steps": 250, "lr_scheduler_type": "linear",
                "sft_adapter": "outputs/sft-06b/final", "seed": 42,
            },
            "summary": {
                "steps": 250, "final_loss": None, "final_reward": 0.1269, "best_reward": None,
                "final_entropy": 0.094, "mean_length": 174.0, "strict_rate": 0.39, "strict_successes": 78, "eval_tasks": 200,
            },
            "metrics": [],
        },
        {
            "run_id": "archive-06b-sft",
            "name": "0.6B SFT · r8 · 2ep",
            "source": "archived",
            "command": "sft",
            "status": "completed",
            "created_at": 1767205000,
            "finished_at": 1767207400,
            "duration_sec": 2400,
            "model_id": "qwen3-0.6b",
            "model_path": "./models/Qwen3-0.6B",
            "output_dir": "outputs/sft-06b",
            "adapter_path": "outputs/sft-06b/final",
            "note": "0.6B 阶段一 SFT 基准 (2 epochs)，Final-200 严格成功率 34.0%，均奖 +0.002。",
            "config": {
                "model_id": "qwen3-0.6b", "context_tokens": 8192, "observation_tokens": 1024, "turn_tokens": 128, "max_turns": 36,
                "lora_rank": 8, "lora_alpha": 16, "learning_rate": 1e-4, "batch_size": 1, "gradient_accumulation_steps": 8,
                "epochs": 2, "lr_scheduler_type": "linear", "seed": 42,
            },
            "summary": {
                "steps": 204, "final_loss": 0.218, "final_reward": 0.0021, "best_reward": None,
                "final_entropy": None, "mean_length": None, "strict_rate": 0.34, "strict_successes": 68, "eval_tasks": 200,
            },
            "metrics": [],
        },
    ]


def summarize_metrics(metrics: list[dict[str, Any]], prev: dict[str, Any] | None = None) -> dict[str, Any]:
    out = dict(prev or {})
    out["steps"] = len(metrics)
    losses = [m["loss"] for m in metrics if "loss" in m and isinstance(m["loss"], (int, float))]
    eval_losses = [m["eval_loss"] for m in metrics if "eval_loss" in m and isinstance(m["eval_loss"], (int, float))]
    rewards = [m["reward"] for m in metrics if "reward" in m and isinstance(m["reward"], (int, float))]
    entropies = [m["entropy"] for m in metrics if "entropy" in m and isinstance(m["entropy"], (int, float))]
    lengths = [m["completion_length"] for m in metrics if "completion_length" in m and isinstance(m["completion_length"], (int, float))]
    if losses:
        out["final_loss"] = round(losses[-1], 4)
        out["min_loss"] = round(min(losses), 4)
    if eval_losses:
        out["final_eval_loss"] = round(eval_losses[-1], 4)
    if rewards:
        out["final_reward"] = round(rewards[-1], 4)
        out["best_reward"] = round(max(rewards), 4)
    if entropies:
        out["final_entropy"] = round(entropies[-1], 4)
    if lengths:
        out["mean_length"] = round(sum(lengths) / len(lengths), 1)
    return out


class ExperimentStore:
    """Stores every live workbench run (config, curves, eval results, notes) under outputs/_workbench_runs."""

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = runs_dir

    def _safe_path(self, run_id: str) -> Path:
        if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id or run_id in (".", ".."):
            raise ValueError(f"非法的实验 ID：{run_id}")
        root = self.runs_dir.resolve()
        target = (self.runs_dir / f"{run_id}.json").resolve()
        if target.parent != root:
            raise ValueError(f"非法路径：{run_id}")
        return target

    def next_seq_num(self) -> int:
        if not self.runs_dir.is_dir():
            return 1
        return len(list(self.runs_dir.glob("*.json"))) + 1

    def save(self, record: dict[str, Any]) -> dict[str, Any]:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        path = self._safe_path(str(record["run_id"]))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
        return record

    def get(self, run_id: str) -> dict[str, Any] | None:
        for arch in archived_baseline_experiments():
            if arch["run_id"] == run_id:
                return arch
        try:
            path = self._safe_path(run_id)
        except ValueError:
            return None
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def list_all(self, include_metrics: bool = False) -> list[dict[str, Any]]:
        live_items: list[dict[str, Any]] = []
        if self.runs_dir.is_dir():
            for jf in sorted(self.runs_dir.glob("*.json"), reverse=True):
                try:
                    rec = json.loads(jf.read_text(encoding="utf-8"))
                    if not include_metrics:
                        rec = {**rec, "metrics_count": len(rec.get("metrics") or [])}
                    live_items.append(rec)
                except Exception:
                    continue
        archived = archived_baseline_experiments()
        if not include_metrics:
            archived = [{**a, "metrics_count": len(a.get("metrics") or [])} for a in archived]
        return live_items + archived

    def update_meta(self, run_id: str, name: str | None = None, note: str | None = None) -> dict[str, Any]:
        if run_id.startswith("archive-"):
            raise PermissionError("归档基线记录为只读，不能直接修改")
        rec = self.get(run_id)
        if rec is None:
            raise FileNotFoundError(f"未找到实验记录：{run_id}")
        if name is not None and name.strip():
            rec["name"] = name.strip()[:80]
        if note is not None:
            rec["note"] = note.strip()[:600]
        rec["updated_at"] = round(time.time(), 3)
        return self.save(rec)

    def attach_eval_result(self, adapter_path: str | None, eval_summary: dict[str, Any]) -> bool:
        """Attach completed evaluate metrics back onto the matching saved training run."""
        if not adapter_path or not self.runs_dir.is_dir():
            return False
        norm = adapter_path.replace("\\", "/").strip().rstrip("/")
        tasks = max(1, int(eval_summary.get("tasks", 0)))
        strict = int(eval_summary.get("strict_successes", 0))
        strict_rate = round(strict / tasks, 4)
        mean_r = round(float(eval_summary.get("mean_reward", 0.0)), 4)

        for jf in sorted(self.runs_dir.glob("*.json"), reverse=True):
            try:
                rec = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if rec.get("command") not in ("sft", "grpo"):
                continue
            cand = str(rec.get("adapter_path") or "").replace("\\", "/").strip().rstrip("/")
            if cand and (cand == norm or norm.endswith(cand) or cand.endswith(norm)):
                summary = dict(rec.get("summary") or {})
                summary["strict_rate"] = strict_rate
                summary["strict_successes"] = strict
                summary["eval_tasks"] = tasks
                summary["eval_mean_reward"] = mean_r
                if summary.get("final_reward") is None:
                    summary["final_reward"] = mean_r
                rec["summary"] = summary
                rec["eval_split"] = eval_summary.get("split", "final")
                self.save(rec)
                return True
        return False

    def delete(self, run_id: str) -> None:
        if run_id.startswith("archive-"):
            raise PermissionError("归档基线记录为只读，不能删除")
        path = self._safe_path(run_id)
        if not path.is_file():
            raise FileNotFoundError(f"未找到实验记录：{run_id}")
        path.unlink()
