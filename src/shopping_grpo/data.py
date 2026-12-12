"""Load the frozen splits; supervise only teacher action tokens, including EOS."""

import json
from pathlib import Path

from .environment.actions import action_reject_reason
from .protocol import checked_call

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("sft/train", "sft/validation", "grpo/train", "grpo/validation", "evaluation/tasks")


def rows(name, root=ROOT):
    with (root / "data" / f"{name}.jsonl").open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
                if type(row["task_id"]) is not int or row["task_id"] < 0:
                    raise ValueError("task_id must be a nonnegative integer")
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"invalid row {name}:{line_no}") from exc
            yield row


def audit_splits(root=ROOT):
    seen = {}
    counts = {}
    for split in SPLITS:
        ids = set()
        for row in rows(split, root):
            task = row["task_id"]
            if task in seen and seen[task] != split:
                raise ValueError(f"task {task}: split overlap between {seen[task]} and {split}")
            seen[task] = split
            ids.add(task)
        if not ids:
            raise ValueError(f"empty split: {split}")
        counts[split] = len(ids)
    return counts


def teacher_turns(row):
    messages = row["messages"]
    users = [m["content"] for m in messages if m["role"] == "user"]
    if len(users) != 1 or not isinstance(users[0], str) or not users[0].strip():
        raise ValueError("expected exactly one teacher instruction")
    turns = []
    previous = ""
    history = [m for m in messages if m["role"] not in {"system", "user"}]
    for i in range(0, len(history), 2):
        assistant = history[i]
        calls = assistant.get("tool_calls", [])
        if assistant["role"] != "assistant" or len(calls) != 1:
            raise ValueError(f"expected exactly one teacher tool call at message {i}")
        call = calls[0]["function"]
        args = call["arguments"]
        name, args = checked_call(call["name"], json.loads(args) if isinstance(args, str) else args)
        if reason := action_reject_reason(name, args, previous):
            raise ValueError(f"invalid teacher action {name}: {reason}")
        tool = history[i + 1] if i + 1 < len(history) else None
        if tool is not None and (tool["role"] != "tool" or tool.get("name", name) != name):
            raise ValueError("teacher observation does not match action")
        previous = tool["content"] if tool else ""
        turns.append((name, args, previous))
    if not turns or turns[-1][0] != "buy_now":
        raise ValueError("expected a successful curated trajectory ending in buy_now")
    return users[0], turns


def window(ids, labels):
    end = len(labels)
    while end and labels[end - 1] == -100:
        end -= 1
    return {"input_ids": ids[:end], "labels": labels[:end]}


def sft_windows(row, codec, context_tokens, turn_tokens):
    instruction, turns = teacher_turns(row)
    prefix = codec.prompt(instruction)
    ids, labels = list(prefix), [-100] * len(prefix)
    previous_pair = []
    supervised = 0
    for i, (name, args, observation) in enumerate(turns):
        action = codec.action(name, args)
        if len(action) > turn_tokens:
            raise ValueError(f"teacher action uses {len(action)} tokens (turn cap {turn_tokens})")
        if len(ids) + len(action) > context_tokens:
            if supervised:
                yield window(ids, labels)
            ids = prefix + previous_pair
            labels = [-100] * len(ids)
            supervised = 0
        if len(ids) + len(action) > context_tokens:
            raise ValueError("previous observation plus next action exceeds context; raise --context-tokens")
        ids += action
        labels += action
        supervised += 1
        if i == len(turns) - 1:
            break  # reward/purchase outcome is not part of teacher supervision
        visible = codec.project(name, observation, args)
        reason = action_reject_reason(turns[i + 1][0], turns[i + 1][1], visible)
        if reason:
            raise ValueError(f"projection hid the next teacher action: {reason}")
        feedback = codec.feedback(visible)
        previous_pair = action + feedback
        if len(ids) + len(feedback) + turn_tokens <= context_tokens:
            ids += feedback
            labels += [-100] * len(feedback)
        else:
            yield window(ids, labels)
            ids = prefix + previous_pair
            labels = [-100] * len(ids)
            supervised = 0
    if supervised:
        yield window(ids, labels)


def prepare_sft(split, codec, context_tokens, turn_tokens):
    for row in rows(split):
        try:
            yield from sft_windows(row, codec, context_tokens, turn_tokens)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{split}, task {row['task_id']}: {exc}") from exc

