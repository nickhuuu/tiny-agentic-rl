"""Typed Pydantic request schemas covering 100% of src/shopping_grpo/cli.py commands and flags."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class GlobalCliArgs(BaseModel):
    model_id: str = "qwen3-1.7b"
    model_path: str = "./models/Qwen3-1.7B"
    tokenizer_backend: Literal["fast", "slow"] = "fast"
    trl_source: str = ""


class ContextCliArgs(BaseModel):
    context_tokens: int = Field(default=8192, ge=256, le=32768)
    turn_tokens: int = Field(default=128, ge=16, le=2048)
    observation_tokens: int = Field(default=1024, ge=64, le=8192)
    seed: int = 42


class EstimateRequest(BaseModel):
    model_id: str = "qwen3-1.7b"
    context_tokens: int = Field(default=8192, ge=256, le=32768)
    lora_rank: int = Field(default=8, ge=1, le=256)
    batch_size: int = Field(default=1, ge=1, le=16)
    beta: float = Field(default=0.0, ge=0.0, le=2.0)
    stage: Literal["sft", "grpo"] = "grpo"
    gpu_limit_gb: float | None = Field(default=None, gt=0)


class PrepareEnvRequest(BaseModel):
    pass


class CheckRequest(GlobalCliArgs, ContextCliArgs):
    audit_sft: bool = True
    cuda_generate: bool = False
    simulator: bool = True


class SftRequest(GlobalCliArgs, ContextCliArgs):
    output: str = "outputs/sft-17b"
    batch_size: int = Field(default=1, ge=1, le=16)
    gradient_accumulation_steps: int = Field(default=8, ge=1, le=64)
    learning_rate: float = Field(default=1e-4, gt=0)
    epochs: float = Field(default=2.0, gt=0)
    warmup_ratio: float = Field(default=0.03, ge=0.0, lt=1.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0)
    lr_scheduler_type: Literal["linear", "cosine", "constant"] = "linear"
    max_steps: int | None = Field(default=None, ge=1)
    save_steps: int = Field(default=50, ge=1)
    resume_from_checkpoint: str = ""
    swanlab_mode: Literal["cloud", "local", "disabled"] = "disabled"
    run_name: str = ""
    swanlab_project: str = "tiny-agentic-rl"
    lora_rank: int = Field(default=8, ge=1, le=256)
    lora_alpha: int = Field(default=16, ge=1, le=512)
    validate_each_epoch: bool = True


class GrpoRequest(GlobalCliArgs, ContextCliArgs):
    max_turns: int = Field(default=36, ge=1, le=100)
    temperature: float = Field(default=0.9, gt=0.0, le=2.0)
    output: str = "outputs/grpo-17b"
    batch_size: int = Field(default=1, ge=1, le=16)
    gradient_accumulation_steps: int = Field(default=8, ge=1, le=64)
    learning_rate: float = Field(default=1e-5, gt=0)
    epochs: float = Field(default=1.0, gt=0)
    warmup_ratio: float = Field(default=0.03, ge=0.0, lt=1.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0)
    lr_scheduler_type: Literal["linear", "cosine", "constant"] = "linear"
    max_steps: int | None = Field(default=250, ge=1)
    save_steps: int = Field(default=10, ge=1)
    resume_from_checkpoint: str = ""
    swanlab_mode: Literal["cloud", "local", "disabled"] = "disabled"
    run_name: str = ""
    swanlab_project: str = "tiny-agentic-rl"
    sft_adapter: str = "outputs/sft-17b/final"
    num_generations: int = Field(default=8, ge=2, le=32)
    beta: float = Field(default=0.0, ge=0.0)
    epsilon: float = Field(default=0.2, gt=0.0)


class EvaluateRequest(GlobalCliArgs, ContextCliArgs):
    max_turns: int = Field(default=36, ge=1, le=100)
    temperature: float = Field(default=0.9, gt=0.0, le=2.0)
    do_sample: bool = False
    adapter: str = "outputs/grpo-17b/final"
    split: Literal["validation", "final"] = "final"
    limit: int | None = Field(default=None, ge=1)
    output: str = "outputs/eval/grpo-17b-final.json"


class CliPreviewRequest(BaseModel):
    shell: Literal["ps1", "bash"] = "ps1"
    check: CheckRequest = Field(default_factory=CheckRequest)
    sft: SftRequest = Field(default_factory=SftRequest)
    grpo: GrpoRequest = Field(default_factory=GrpoRequest)
    evaluate: EvaluateRequest = Field(default_factory=EvaluateRequest)


class ExperimentUpdateRequest(BaseModel):
    name: str | None = None
    note: str | None = None
