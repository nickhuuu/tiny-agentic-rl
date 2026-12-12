"""Windows entry points. Training only runs on explicit sft/grpo commands."""

import argparse
import importlib.metadata
import inspect
import json
from math import isfinite
import os
from collections import Counter
from pathlib import Path
import sys

from .data import ROOT, audit_splits, prepare_sft, rows

DEFAULT_MODEL = ROOT.parent / "models" / "Qwen3-0.6B"
SFT_DIR = ROOT / "outputs" / "sft"
GRPO_DIR = ROOT / "outputs" / "grpo"


def positive(value):
    i = int(value)
    if i < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return i


def positive_float(value):
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def nonnegative_float(value):
    number = float(value)
    if not isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return number


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--tokenizer-backend", choices=("fast", "slow"), default="fast")

    p.add_argument("--trl-source", type=Path, help="optional local trl-main checkout")
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare-env", help="unpack and index the included product catalog")
    for name in ("check", "sft", "grpo", "evaluate"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--context-tokens", type=positive, default=8192)
        cmd.add_argument("--turn-tokens", "--max-new-tokens", dest="turn_tokens", type=positive, default=128,
                         help="max generated tokens per tool call, not per episode (default: 128)")
        cmd.add_argument("--observation-tokens", type=positive, default=1024)
        cmd.add_argument("--seed", type=int, default=42)
        if name in {"grpo", "evaluate"}:
            cmd.add_argument("--max-turns", type=positive, default=36)
            cmd.add_argument("--temperature", type=positive_float, default=0.9)
        if name in {"sft", "grpo"}:
            cmd.add_argument("--output", type=Path, default=SFT_DIR if name == "sft" else GRPO_DIR)
            cmd.add_argument("--batch-size", type=positive, default=1,
                             help="per-device gradient micro-batch, not the rollout group size")
            cmd.add_argument("--gradient-accumulation-steps", type=positive,
                             help="default: SFT 8; GRPO num-generations / batch-size")
            cmd.add_argument("--learning-rate", type=positive_float,
                             default=1e-4 if name == "sft" else 1e-5)
            cmd.add_argument("--epochs", type=positive_float, default=1.0)
            cmd.add_argument("--warmup-ratio", type=nonnegative_float, default=0.03)
            cmd.add_argument("--weight-decay", type=nonnegative_float, default=0.0)
            cmd.add_argument("--max-grad-norm", type=positive_float, default=1.0)
            cmd.add_argument("--lr-scheduler-type", choices=("linear", "cosine", "constant"), default="linear")
            cmd.add_argument("--max-steps", type=positive)
            cmd.add_argument("--save-steps", type=positive, default=50)
            cmd.add_argument("--resume-from-checkpoint", type=Path)
            cmd.add_argument("--swanlab-mode", choices=("cloud", "local", "disabled"), default="cloud",
                             help="cloud sync by default; local or disabled if needed")
            cmd.add_argument("--run-name", help="custom SwanLab experiment name")
            cmd.add_argument("--swanlab-project", default="tiny-agentic-rl",
                             help="SwanLab project name for tracking SFT and GRPO runs")
        if name == "sft":
            cmd.add_argument("--lora-rank", type=positive, default=8)
            cmd.add_argument("--lora-alpha", type=positive, default=16)
            cmd.add_argument("--validate", action="store_true", help="evaluate SFT loss at each epoch end")
        if name == "grpo":
            cmd.add_argument("--sft-adapter", type=Path, default=SFT_DIR / "final")
            cmd.add_argument("--num-generations", type=positive, default=8)
            cmd.add_argument("--beta", type=nonnegative_float, default=0.0,
                             help="KL coefficient; zero avoids a reference-policy forward")
            cmd.add_argument("--epsilon", type=positive_float, default=0.2)
        if name == "check":
            cmd.add_argument("--audit-sft", action="store_true", help="tokenize and validate every SFT trajectory")
            cmd.add_argument("--cuda-generate", action="store_true", help="one short inference on the local model")
            cmd.add_argument("--simulator", action="store_true", help="replay one teacher trajectory without training")
        if name == "evaluate":
            cmd.add_argument("--do-sample", action="store_true", help="default is deterministic greedy generation")
            cmd.add_argument("--adapter", type=Path, help="omit for base-model evaluation")
            cmd.add_argument("--split", choices=("validation", "final"), default="validation")
            cmd.add_argument("--limit", type=positive)
            cmd.add_argument("--output", type=Path)
    return p


def dependencies():
    # These runs use only local weights and datasets.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    import torch
    import trl
    from trl import GRPOConfig, GRPOTrainer, SFTConfig

    if ("rollout_func" not in inspect.signature(GRPOTrainer).parameters
            or "env_mask" not in inspect.getsource(GRPOTrainer._generate)
            or "loss_type" not in SFTConfig.__dataclass_fields__
            or "steps_per_generation" not in GRPOConfig.__dataclass_fields__):
        raise RuntimeError("select a TRL with rollout_func + env_mask and chunked SFT (verified: 1.14.0)")
    return torch, trl


def tokenizer_codec(args):
    from transformers import AutoTokenizer
    from .protocol import Transcript

    if not (args.model / "config.json").is_file():
        raise ValueError(f"missing local Qwen3 model: {args.model}")
    backend = getattr(args, "tokenizer_backend", "fast")
    if backend == "slow":
        from transformers import Qwen2Tokenizer
        for filename in ("vocab.json", "merges.txt"):
            if not (args.model / filename).is_file():
                raise ValueError(f"Missing tokenizer file: {args.model / filename}")
        tokenizer = Qwen2Tokenizer.from_pretrained(
            str(args.model), local_files_only=True
        )
        if tokenizer.is_fast:
            raise RuntimeError(
                "Slow tokenizer unavailable. Keep the server's Transformers 4.57.3 environment."
            )
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            str(args.model), local_files_only=True, use_fast=True
        )
    print(f"Tokenizer: {type(tokenizer).__name__}; fast={tokenizer.is_fast}", flush=True)
    return Transcript(tokenizer, args.observation_tokens)


def load_model(args, adapter=None, trainable=False):
    import torch
    from transformers import AutoModelForCausalLM, GenerationConfig

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA PyTorch with BF16 support is required for the Windows RTX 5090 profile")
    if adapter is not None and not (adapter / "adapter_config.json").is_file():
        raise ValueError(f"missing LoRA adapter: {adapter}. Run SFT first for GRPO.")
    model = AutoModelForCausalLM.from_pretrained(str(args.model), local_files_only=True,
                                                dtype=torch.bfloat16, attn_implementation="sdpa")
    # Do not inherit hub sampling warpers or extra EOS tokens.
    model.generation_config = GenerationConfig()
    model.config.use_cache = False
    if model.config.model_type != "qwen3":
        raise ValueError("this transcript protocol requires the original Qwen3 model/tokenizer")
    if args.context_tokens > model.config.max_position_embeddings:
        raise ValueError("--context-tokens exceeds the model's native position limit")
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
    return model


def report_sft(split, codec, args):
    samples = list(prepare_sft(split, codec, args.context_tokens, args.turn_tokens))
    print(f"{split}: {len(samples)} windows, max {max(len(x['input_ids']) for x in samples)} tokens, "
          f"{sum(sum(label != -100 for label in x['labels']) for x in samples)} supervised tokens", flush=True)
    return samples


def check(args, codec, torch, trl):
    print(f"Torch {torch.__version__}; TRL {trl.__version__} ({trl.__file__})")
    print("Transformers", importlib.metadata.version("transformers"), "| CUDA:", torch.cuda.is_available())
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        print(f"GPU: {prop.name}, {prop.total_memory / 2**30:.2f} GiB; BF16: {torch.cuda.is_bf16_supported()}")
        print(f"CUDA build: {torch.version.cuda}; capability: {prop.major}.{prop.minor}; "
              f"compiled architectures: {torch.cuda.get_arch_list()}")
        print("Server defaults: context=", args.context_tokens, "turn=", args.turn_tokens,
              "observation=", args.observation_tokens)
    print("Disjoint tasks:", audit_splits())
    if args.audit_sft:
        for split in ("sft/train", "sft/validation"):
            report_sft(split, codec, args)
        print("Observation projection fallbacks:", codec.projection_fallbacks)
    if args.cuda_generate:
        from .rollout import model_generate
        model = load_model(args).to("cuda").eval()
        generate = model_generate(model, codec, do_sample=False, temperature=1.0)
        ids = generate(codec.prompt("帮我找一款不超过四十元的连衣裙。"), 12)
        print("CUDA model.generate() returned", len(ids), "tokens")
        del model
        torch.cuda.empty_cache()
    if args.simulator:
        from .data import teacher_turns
        from .rollout import play
        from .simulator import embedded_factory
        row = next(rows("sft/train"))
        _, turns = teacher_turns(row)
        actions = iter(codec.action(name, arguments) for name, arguments, _ in turns)
        episode = play(row["task_id"], embedded_factory(), codec, lambda ids, budget: next(actions),
                       context_tokens=args.context_tokens, turn_tokens=args.turn_tokens, max_turns=len(turns))
        if not episode.strict_success:
            raise RuntimeError(f"teacher replay did not finish with verified gold_purchase: {episode.reason}")
        print(f"ShopSimulator teacher replay: {episode.reason}, reward={episode.reward}, turns={episode.steps}, "
              f"transcript_tokens={len(episode.prompt_ids) + len(episode.completion_ids)}")


def collate_sft(examples, pad_token_id=0):
    import torch
    length = max(len(row["input_ids"]) for row in examples)
    batch = {"input_ids": [], "labels": [], "attention_mask": []}
    for row in examples:
        padding = length - len(row["input_ids"])
        batch["input_ids"].append(row["input_ids"] + [pad_token_id] * padding)
        batch["labels"].append(row["labels"] + [-100] * padding)
        batch["attention_mask"].append([1] * len(row["input_ids"]) + [0] * padding)
    batch = {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}
    return batch


def training_options(args):
    from transformers import TrainingArguments
    # Transformers 5 represents a warmup fraction as warmup_steps < 1;
    # older releases expose warmup_ratio separately.
    warmup = {"warmup_ratio": args.warmup_ratio} if "warmup_ratio" in TrainingArguments.__dataclass_fields__ else {
        "warmup_steps": args.warmup_ratio}
    return dict(output_dir=str(args.output), per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=1,
                bf16=True, tf32=True, gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False}, optim="adamw_torch",
                dataloader_num_workers=0, dataloader_pin_memory=False, logging_steps=1, report_to="none",
                save_steps=args.save_steps, save_total_limit=2, seed=args.seed,
                learning_rate=args.learning_rate, num_train_epochs=args.epochs,
                **warmup, weight_decay=args.weight_decay,
                max_grad_norm=args.max_grad_norm, lr_scheduler_type=args.lr_scheduler_type,
                max_steps=args.max_steps if args.max_steps is not None else -1)


def sft_trainer(args, codec):
    from functools import partial
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    train = Dataset.from_list(report_sft("sft/train", codec, args))
    validation = Dataset.from_list(report_sft("sft/validation", codec, args)) if args.validate else None
    cfg = SFTConfig(**training_options(args),
                    gradient_accumulation_steps=args.gradient_accumulation_steps or 8,
                    max_length=args.context_tokens, loss_type="chunked_nll",
                    eval_strategy="epoch" if args.validate else "no", prediction_loss_only=True,
                    dataset_kwargs={"skip_prepare_dataset": True}, packing=False)
    return SFTTrainer(model=load_model(args), args=cfg, processing_class=codec.tokenizer,
                      train_dataset=train, eval_dataset=validation,
                      data_collator=partial(collate_sft, pad_token_id=codec.tokenizer.pad_token_id),
                      peft_config=LoraConfig(task_type="CAUSAL_LM", r=args.lora_rank, lora_alpha=args.lora_alpha,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                             lora_dropout=0.0))


def grpo_trainer(args, codec):
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from .rollout import make_rollout, shop_reward
    from .simulator import embedded_factory

    if args.num_generations < 2 or not 0 < args.temperature <= 2:
        raise ValueError("GRPO needs --num-generations >= 2 and 0 < --temperature <= 2")
    accumulation = args.gradient_accumulation_steps
    if accumulation is None:
        if args.num_generations % args.batch_size:
            raise ValueError("default GRPO accumulation requires batch-size to divide num-generations")
        accumulation = args.num_generations // args.batch_size
    if (args.batch_size * accumulation) % args.num_generations:
        raise ValueError("GRPO batch-size * gradient-accumulation-steps must be a multiple of num-generations")
    # Keep the same policy for all G rollouts, then consume the whole group in
    # one optimizer step (or several complete groups when explicitly selected).
    cfg = GRPOConfig(**training_options(args), gradient_accumulation_steps=accumulation,
                     steps_per_generation=accumulation, num_generations=args.num_generations,
                     num_iterations=1, max_completion_length=args.context_tokens, temperature=args.temperature,
                     beta=args.beta, epsilon=args.epsilon, loss_type="grpo", scale_rewards="group",
                     use_vllm=False, use_liger_kernel=False, remove_unused_columns=False,
                     mask_truncated_completions=False, disable_dropout=True, shuffle_dataset=True)
    train = Dataset.from_list([{"prompt": str(r["task_id"])} for r in rows("grpo/train")])
    model = load_model(args, args.sft_adapter, trainable=True)
    return GRPOTrainer(model=model, args=cfg, processing_class=codec.tokenizer,
                       train_dataset=train, reward_funcs=shop_reward,
                       rollout_func=make_rollout(embedded_factory(), codec, args))


def train(args, codec):
    from transformers import set_seed
    from .tracking import track_training

    audit_splits()
    if args.resume_from_checkpoint and not (args.resume_from_checkpoint / "trainer_state.json").is_file():
        raise ValueError("--resume-from-checkpoint must point to a Trainer checkpoint directory")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume_from_checkpoint:
        raise ValueError(f"output directory is not empty: {args.output}. Use --output or resume.")
    set_seed(args.seed)
    trainer = sft_trainer(args, codec) if args.command == "sft" else grpo_trainer(args, codec)
    with track_training(args, trainer):
        trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
        final = args.output / "final"
        trainer.save_model(str(final))
        codec.tokenizer.save_pretrained(str(final))
        profile = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        (final / "shopping_run.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(f"Saved LoRA adapter to {final}")


def evaluate(args, codec):
    from itertools import islice
    from transformers import set_seed
    from .rollout import model_generate, play
    from .simulator import embedded_factory

    audit_splits()
    set_seed(args.seed)
    dataset = "evaluation/tasks" if args.split == "final" else "grpo/validation"
    iterator = rows(dataset)
    if args.limit is not None:
        iterator = islice(iterator, args.limit)
    model = load_model(args, args.adapter).to("cuda").eval()
    generate = model_generate(model, codec, do_sample=args.do_sample, temperature=args.temperature)
    factory = embedded_factory()
    records = []
    for row in iterator:
        e = play(row["task_id"], factory, codec, generate, context_tokens=args.context_tokens,
                 turn_tokens=args.turn_tokens, max_turns=args.max_turns)
        records.append({"task_id": row["task_id"], "reward": e.reward, "strict_success": e.strict_success,
                        "reason": e.reason, "turns": e.steps})
    result = {"split": dataset, "adapter": str(args.adapter) if args.adapter else None,
              "context_tokens": args.context_tokens, "observation_tokens": args.observation_tokens,
              "turn_tokens": args.turn_tokens, "max_turns": args.max_turns, "tasks": len(records),
              "do_sample": args.do_sample, "temperature": args.temperature, "seed": args.seed,
              "strict_successes": sum(x["strict_success"] for x in records),
              "mean_reward": sum(x["reward"] for x in records) / len(records),
              "reasons": dict(Counter(x["reason"] for x in records))}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump({"summary": result, "episodes": records}, output, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    p = parser()
    args = p.parse_args()
    vendor = ROOT / ".runtime" / "vendor"
    if vendor.is_dir():
        sys.path.insert(0, str(vendor))
    if args.command == "prepare-env":
        from .simulator import prepare_environment
        prepare_environment()
        return
    if args.observation_tokens < 64 or args.turn_tokens >= args.context_tokens:
        p.error("require observation-tokens >=64 and turn-tokens < context-tokens")
    if hasattr(args, "warmup_ratio") and args.warmup_ratio >= 1:
        p.error("--warmup-ratio must be >= 0 and < 1")
    if args.trl_source:
        if not (args.trl_source / "trl" / "__init__.py").is_file():
            p.error("--trl-source must point to a local TRL source tree")
        sys.path.insert(0, str(args.trl_source.resolve()))
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        p.error("run directly with python on one GPU, not torchrun/accelerate launch")
    torch, trl = dependencies()
    codec = tokenizer_codec(args)
    if args.command == "check":
        check(args, codec, torch, trl)
    elif args.command == "evaluate":
        evaluate(args, codec)
    else:
        train(args, codec)





