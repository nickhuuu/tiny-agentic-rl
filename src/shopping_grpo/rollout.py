"""On-policy, serial, multi-turn ShopSimulator sampling for TRL GRPO."""

from dataclasses import dataclass
from math import isfinite

from .environment.actions import action_guard_tool_message, action_reject_reason
from .environment.client import ShopProtocolError
from .environment.observation import render_structured_observation
from .environment.tools import tool_call_to_action
from .protocol import parse_call

ENV_VERSION = "shopsimulator-environment-v2.1"
REWARD_VERSION = "shopsimulator-reward-v3"


@dataclass
class Episode:
    prompt_ids: list[int]
    completion_ids: list[int]
    env_mask: list[int]
    reward: float
    reason: str
    strict_success: bool
    steps: int


def terminal_score(result):
    detail = result.get("reward_detail") or {}
    reason = detail.get("reward_type")
    valid = detail.get("reward_valid")
    if (detail.get("reward_version") != REWARD_VERSION or not isinstance(valid, bool)
            or not isinstance(reason, str) or detail.get("termination_reason") != reason
            or (reason == "reward_unverifiable") == valid or not result.get("over")):
        raise ShopProtocolError("missing or inconsistent terminal Reward v3 result")
    reward = float(result["reward"])
    if not isfinite(reward) or reward != float(detail["terminal_utility"]):
        raise ShopProtocolError("terminal reward differs from Reward v3 utility")
    strict = (reason == "gold_purchase" and valid and detail.get("purchase_success") is True)
    return reward, reason, strict


def play(task_id, factory, codec, generate, *, context_tokens, turn_tokens, max_turns):
    completion, mask = [], []
    reward, reason, strict = -0.5, "rollout_turn_limit", False
    with factory() as env:
        initial = env.reset(task_id)
        if initial.get("environment_version") != ENV_VERSION:
            raise ShopProtocolError("expected ShopSimulator Environment v2.1")
        prompt = codec.prompt(initial["instruction"])
        if len(prompt) + turn_tokens > context_tokens:
            raise ValueError(f"task {task_id}: context too short for the initial prompt")
        latest = render_structured_observation(initial["observation_state"])
        rejections = 0
        for steps in range(1, max_turns + 1):
            action_ids = generate(prompt + completion, turn_tokens)
            if not 0 < len(action_ids) <= turn_tokens:
                raise RuntimeError("generate() returned an invalid number of action tokens")
            completion.extend(action_ids)
            mask.extend([1] * len(action_ids))
            if action_ids[-1] != codec.eos:
                reward, reason = -0.65, "unterminated_tool_call"
                break
            text = codec.tokenizer.decode(action_ids[:-1], skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False)
            try:
                name, args = parse_call(text)
            except ValueError:
                reward, reason = -0.65, "invalid_tool_call"
                break
            rejected = action_reject_reason(name, args, latest)
            if rejected:
                rejections += 1
                if rejections >= 3:
                    reward, reason = -0.65, "action_guard_limit"
                    break
                call = {"function": {"name": name}}
                observation = action_guard_tool_message(call, rejected, latest)["content"]
            else:
                rejections = 0
                result = env.step(tool_call_to_action(name, args))
                if result.get("done") is True:
                    reward, reason, strict = terminal_score(result)
                    break
                raw = render_structured_observation(result["observation_state"])
                latest = observation = codec.project(name, raw, args)
            if steps == max_turns:
                break
            feedback = codec.feedback(observation)
            if len(prompt) + len(completion) + len(feedback) + turn_tokens > context_tokens:
                reward, reason = -0.5, "rollout_context_limit"
                break
            completion.extend(feedback)
            mask.extend([0] * len(feedback))
    return Episode(prompt, completion, mask, reward, reason, strict, steps)


def model_generate(model, codec, *, do_sample, temperature):
    import torch
    from transformers import GenerationConfig

    @torch.inference_mode()
    def generate(ids, budget):
        inputs = torch.tensor([ids], dtype=torch.long, device=model.device)
        sample = dict(top_k=0, top_p=1.0, temperature=temperature) if do_sample else {}
        config = GenerationConfig(do_sample=do_sample, eos_token_id=codec.eos,
                                  pad_token_id=codec.tokenizer.pad_token_id, max_new_tokens=budget,
                                  use_cache=True, **sample)
        result = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), generation_config=config)
        return result[0, inputs.shape[1]:].tolist()

    return generate


def make_rollout(factory, codec, options):
    def rollout(prompts, trainer):
        from trl.models import unwrap_model_for_generation
        episodes = []
        # TRL already expands each task into num_generations rows. Do not expand
        # again. Each row gets a new lease, even when task_id is the same.
        with unwrap_model_for_generation(trainer.model_wrapped, trainer.accelerator) as model:
            training = model.training
            model.eval()
            try:
                generate = model_generate(model, codec, do_sample=True, temperature=options.temperature)
                for prompt in prompts:
                    episodes.append(play(int(prompt), factory, codec, generate,
                                         context_tokens=options.context_tokens,
                                         turn_tokens=options.turn_tokens, max_turns=options.max_turns))
            finally:
                model.train(training)
        # Vanilla on-policy Transformers sampling, no vLLM correction/top-k/top-p
        # warpers. TRL obtains the required policy log-probs from prompt+completion.
        return {"prompt_ids": [e.prompt_ids for e in episodes],
                "completion_ids": [e.completion_ids for e in episodes],
                "env_mask": [e.env_mask for e in episodes], "logprobs": None,
                "episode_reward": [e.reward for e in episodes]}
    return rollout


def shop_reward(episode_reward, **kwargs):
    return episode_reward

