import json
from types import SimpleNamespace

import pytest

from shopping_grpo.data import SPLITS, audit_splits, sft_windows
from shopping_grpo.environment.client import ShopProtocolError
from shopping_grpo.protocol import parse_call
from shopping_grpo.rollout import ENV_VERSION, REWARD_VERSION, play, terminal_score


SEARCH_HOME = {"observation_version": "shopping-observation-v2", "page_type": "search_home",
               "actions": [], "search_available": True}
SEARCH_TEXT = '搜索功能是否可用: True\n可点击的按钮: []'
DETAIL_TEXT = '搜索功能是否可用: False\n可点击的按钮: ["Buy Now"]'


class Codec:
    eos = 99

    def __init__(self):
        self.tokenizer = SimpleNamespace(decode=lambda ids, **kw: {
            11: '<tool_call>{"name":"search_products","arguments":{"query":"dress"}}</tool_call>',
            12: '<tool_call>{"name":"buy_now","arguments":{}}</tool_call>',
            13: 'plain recommendation',
            14: '<tool_call>{"name":"finish_without_purchase","arguments":{"reason":"no_suitable_product"}}</tool_call>',
        }[ids[0]])

    def prompt(self, instruction):
        assert instruction == "input"
        return [5, 6, 7]

    def action(self, name, args):
        return [{"search_products": 11, "buy_now": 12, "finish_without_purchase": 14}[name], self.eos]

    def project(self, name, raw, args):
        return raw

    def feedback(self, observation):
        return [90, 91, 92, 93]


def gold(**fields):
    result = {"done": True, "over": True, "reward": 1.0, "reward_detail": {
        "reward_version": REWARD_VERSION, "reward_type": "gold_purchase", "reward_valid": True,
        "termination_reason": "gold_purchase", "purchase_success": True, "terminal_utility": 1.0,
    }}
    result["reward_detail"].update(fields)
    return result


class FakeEnv:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.actions = []
        self.released = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.released = True

    def reset(self, task_id):
        assert task_id == 7
        return {"environment_version": ENV_VERSION, "instruction": "input", "observation_state": SEARCH_HOME}

    def step(self, action):
        self.actions.append(action)
        result = next(self.outcomes)
        if isinstance(result, Exception):
            raise result
        return result


def test_parser_rejects_batch_repeated_and_extra_keys():
    raw = '<tool_call>\n{"name": "buy_now", "arguments": {}}\n</tool_call>'
    assert parse_call(raw) == ("buy_now", {})
    for bad in (raw + raw, '推荐' + raw, raw.replace('{}', '{"n":2}'),
                raw.replace('{}', '{} , "name":"buy_now"'), raw.replace('buy_now', 'think')):
        with pytest.raises(ValueError):
            parse_call(bad)


def test_sft_window_masks_context_and_supervises_action_once():
    def teacher(name, args, obs, prose="discarded reasoning"):
        return [{"role": "assistant", "content": prose,
                 "tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}}]},
                {"role": "tool", "name": name, "content": obs}]

    row = {"messages": [{"role": "user", "content": "input"},
                        *teacher("search_products", {"query": "dress"}, SEARCH_TEXT),
                        *teacher("search_products", {"query": "dress2"}, DETAIL_TEXT),
                        *teacher("buy_now", {}, "terminal evidence")]}
    windows = list(sft_windows(row, Codec(), context_tokens=11, turn_tokens=2))
    assert len(windows) == 2
    assert all(len(w["input_ids"]) <= 11 for w in windows)
    assert [x for w in windows for x in w["labels"] if x != -100] == [11, 99, 11, 99, 12, 99]
    assert windows[1]["labels"][:-2] == [-100] * 9  # carry previous pair, not its loss


def test_rollout_retains_exact_sampled_prefix_and_masks_observation():
    feedback = {"done": False, "observation_state": dict(SEARCH_HOME, page_type="product_detail",
                                                         actions=["Buy Now"], search_available=False, product={"asin": "943173271890"})}
    env = FakeEnv([feedback, gold()])
    calls = iter([[11, 99], [12, 99]])
    contexts = []

    def generate(ids, budget):
        contexts.append(ids)
        assert budget == 2
        return next(calls)

    e = play(7, lambda: env, Codec(), generate, context_tokens=11, turn_tokens=2, max_turns=2)
    assert contexts[1] == e.prompt_ids + [11, 99, 90, 91, 92, 93]
    assert e.completion_ids == [11, 99, 90, 91, 92, 93, 12, 99]
    assert e.env_mask == [1, 1, 0, 0, 0, 0, 1, 1]
    assert env.actions == ["search[dress]", "click[Buy Now]"] and env.released
    assert e.strict_success and e.reward == 1.0


def test_rollout_penalizes_only_policy_failures_and_releases_environment():
    env = FakeEnv([])
    e = play(7, lambda: env, Codec(), lambda ids, n: [13, 99],
             context_tokens=11, turn_tokens=2, max_turns=2)
    assert e.reason == "invalid_tool_call" and e.reward < 0 and env.released
    assert e.env_mask == [1, 1] and not env.actions
    env = FakeEnv([ShopProtocolError("infrastructure")])
    with pytest.raises(ShopProtocolError):
        play(7, lambda: env, Codec(), lambda ids, n: [11, 99],
             context_tokens=11, turn_tokens=2, max_turns=2)
    assert env.released


def test_truncation_keeps_sampled_action_but_not_unconsumed_feedback():
    env = FakeEnv([{"done": False, "observation_state": SEARCH_HOME}])
    e = play(7, lambda: env, Codec(), lambda ids, n: [11, 99],
             context_tokens=10, turn_tokens=2, max_turns=2)
    assert e.reason == "rollout_context_limit" and e.completion_ids == [11, 99]
    assert e.env_mask == [1, 1] and env.released


def test_unverifiable_reward_is_not_gold():
    u = gold(reward_valid=False, reward_type="reward_unverifiable",
             termination_reason="reward_unverifiable", terminal_utility=0.0)
    u["reward"] = 0.0
    assert terminal_score(u) == (0.0, "reward_unverifiable", False)
    assert not terminal_score(gold(purchase_success=False))[2]


def test_prevents_train_evaluation_overlap(tmp_path):
    for i, split in enumerate(SPLITS):
        path = tmp_path / "data" / f"{split}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"task_id": i}) + "\n", encoding="utf-8")
    assert len(audit_splits(tmp_path)) == 5
    (tmp_path / "data/evaluation/tasks.jsonl").write_text('{"task_id": 0}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="split overlap"):
        audit_splits(tmp_path)



