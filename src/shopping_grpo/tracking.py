"""Shared SwanLab project for the two TRL stages."""

from contextlib import contextmanager
from datetime import datetime
from numbers import Real

from .data import ROOT

PROJECT = "tiny-agentic-rl"
LOG_DIR = ROOT / "swanlog"


def run_name(args):
    return args.run_name or f"{args.command}-{args.model.name}-{datetime.now():%Y%m%d-%H%M%S}"


@contextmanager
def track_training(args, trainer):
    if args.swanlab_mode == "disabled" or not trainer.is_world_process_zero():
        yield
        return

    try:
        import swanlab
    except ImportError as exc:
        raise RuntimeError("SwanLab unavailable; install swanlab or use --swanlab-mode disabled") from exc
    from transformers import TrainerCallback

    name = run_name(args)
    import torch
    import importlib.metadata
    project = args.swanlab_project
    config = {
        "hardware_profile": "win-rtx5090-32gb",
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "trl": importlib.metadata.version("trl"),
        "transformers": importlib.metadata.version("transformers"),
        "stage": args.command,
        "model": args.model.name,
        "seed": args.seed,
        "context_tokens": args.context_tokens,
        "turn_tokens": args.turn_tokens,
        "observation_tokens": args.observation_tokens,
        "max_steps": args.max_steps,
        "learning_rate": trainer.args.learning_rate,
        "gradient_accumulation_steps": trainer.args.gradient_accumulation_steps,
        "batch_size": trainer.args.per_device_train_batch_size,
        "effective_batch_size": trainer.args.per_device_train_batch_size * trainer.args.gradient_accumulation_steps,
        "warmup_ratio": args.warmup_ratio,
        "lr_scheduler_type": args.lr_scheduler_type,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "epochs": args.epochs,
        "resumed_from_checkpoint": bool(args.resume_from_checkpoint),
    }
    if args.command == "sft":
        config.update(validate=args.validate, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha)
    else:
        config.update(num_generations=args.num_generations, temperature=args.temperature,
                      max_turns=args.max_turns, sft_run=args.sft_adapter.parent.name,
                      beta=args.beta, epsilon=args.epsilon)

    class LogMetrics(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            metrics = {}
            for key, value in (logs or {}).items():
                if not isinstance(value, Real) or key == "epoch":
                    continue
                if key.startswith("eval_"):
                    key = "eval/" + key.removeprefix("eval_")
                elif not key.startswith("eval/"):
                    key = "train/" + key
                metrics[key] = value
            if metrics:
                run.log(metrics, step=state.global_step)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    print(f"SwanLab: {project}/{name} ({args.swanlab_mode})", flush=True)
    mode = "online" if args.swanlab_mode == "cloud" else "local"
    with swanlab.init(project=project, name=name, job_type=args.command, mode=mode,
                      log_dir=str(LOG_DIR), config=config, public=False,
                      on_online_error="raise") as run:
        callback = LogMetrics()
        trainer.add_callback(callback)
        try:
            yield
        finally:
            trainer.remove_callback(callback)
