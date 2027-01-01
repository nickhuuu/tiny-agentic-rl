"""Export real frozen repository data into frontend/static-data.js for zero-build GitHub Pages."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from shopping_grpo.data import audit_splits, rows, teacher_turns  # noqa: E402
from workbench.store import archived_baseline_experiments  # noqa: E402


def approx_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, int(round(cjk * 0.68 + other * 0.32)))


def build_payload() -> dict:
    split_counts = audit_splits(ROOT)
    seen_ids: set[int] = set()
    overlap_cnt = 0
    for sp_name in ("sft/train", "sft/validation", "grpo/train", "grpo/validation", "evaluation/tasks"):
        sp_ids = {r["task_id"] for r in rows(sp_name, ROOT)}
        overlap_cnt += len(seen_ids & sp_ids)
        seen_ids |= sp_ids
    sft_train_rows = list(rows("sft/train", ROOT))
    lengths: list[int] = []
    turn_counts: list[int] = []
    sample_ids = {1535, 16063, 5911}
    samples: list[dict] = []

    for r in sft_train_rows:
        instruction, turns = teacher_turns(r)
        turn_counts.append(len(turns))
        tot = 290 + approx_tokens(instruction)
        built_turns = []
        for idx, (name, arguments, obs) in enumerate(turns, start=1):
            act_tok = approx_tokens(json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)) + 16
            obs_tok = approx_tokens(obs)
            tot += act_tok + min(1024, obs_tok)
            if r["task_id"] in sample_ids:
                preview = obs if len(obs) <= 680 else (obs[:680] + "\n… [Observation v2 投影截断展示]")
                built_turns.append({
                    "turn": idx,
                    "name": name,
                    "arguments": arguments,
                    "action_tokens": act_tok,
                    "obs_tokens": obs_tok,
                    "obs_preview": preview,
                })
        lengths.append(tot)
        if r["task_id"] in sample_ids:
            samples.append({
                "task_id": r["task_id"],
                "trajectory_id": r.get("trajectory_id", ""),
                "instruction": instruction,
                "turns_count": len(turns),
                "approx_total_tokens": tot,
                "turns": built_turns,
            })

    bucket_step = 640
    buckets = [0] * 16
    for ln in lengths:
        buckets[min(15, ln // bucket_step)] += 1

    env_json = json.loads((ROOT / "environment.json").read_text(encoding="utf-8"))
    final200 = json.loads((ROOT / "docs" / "results" / "final200-summary.json").read_text(encoding="utf-8"))
    traj_2449 = {
        key: json.loads((ROOT / "docs" / "trajectories" / f"task-2449-{key}.json").read_text(encoding="utf-8"))
        for key in ("base", "sft", "grpo")
    }

    return {
        "splits": {
            "sft_train": split_counts["sft/train"],
            "sft_train_windows_8k": 814,
            "sft_val": split_counts["sft/validation"],
            "grpo_train": split_counts["grpo/train"],
            "grpo_val": split_counts["grpo/validation"],
            "eval_final200": split_counts["evaluation/tasks"],
            "total_disjoint": len(seen_ids),
            "overlap": overlap_cnt,
        },
        "sft_token_stats": {
            "min_tokens": min(lengths),
            "avg_tokens": int(round(sum(lengths) / len(lengths))),
            "max_tokens": max(lengths),
            "avg_turns": round(sum(turn_counts) / len(turn_counts), 2),
            "max_turns": max(turn_counts),
            "bucket_step": bucket_step,
            "buckets": buckets,
            "over_8192": sum(1 for x in lengths if x > 8192),
            "over_4096": sum(1 for x in lengths if x > 4096),
            "over_2048": sum(1 for x in lengths if x > 2048),
        },
        "sft_samples": samples,
        "environment": env_json,
        "final200": final200,
        "trajectories_2449": traj_2449,
        "archived_experiments": archived_baseline_experiments(),
    }


def main() -> int:
    payload = build_payload()
    out = ROOT / "frontend" / "static-data.js"
    out.parent.mkdir(parents=True, exist_ok=True)
    raw_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out.write_text(
        "// Generated from frozen repository data by scripts/export_static_data.py\n"
        f"window.__TINY_AGENTIC_RL_STATIC__ = {raw_json};\n",
        encoding="utf-8",
    )
    print(f"Exported {out} ({out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
