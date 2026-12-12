"""Shared Qwen3 tool transcript: never re-encode previously sampled tokens."""

from collections import Counter
import json
import re

from .environment.projection import ObservationProjectionError, project_observation
from .environment.tools import SHOP_TOOL_SCHEMAS

SYSTEM = """你是购物助手。根据用户需求在模拟商店里找商品。只能用最新页面上的商品和按钮；先核验品类、预算、品牌、功能和规格，选齐规格后才购买，不重复动作。每轮只输出一个工具调用，不输出解释：
<tool_call>
{"name": "search_products", "arguments": {"query": "关键词"}}
</tool_call>
工具：search_products(query)，open_product(asin)，select_option(value)，view_description()，view_features()，view_reviews()，view_attributes()，next_page()，prev_page()，back_to_search()，buy_now()，finish_without_purchase(reason="no_suitable_product")。无参用 {}。信息子页要先返回。"""
TOOL_PARAMETERS = {
    tool["function"]["name"]: tool["function"]["parameters"]
    for tool in SHOP_TOOL_SCHEMAS if tool["function"]["name"] != "think"
}
SPECIAL = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<tool_call>",
           "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>")


def literal(text):
    """Keep catalog/user text from being mistaken for protocol delimiters."""
    for marker in SPECIAL:
        text = text.replace(marker, "＜" + marker[1:])
    return text


def checked_call(name, arguments):
    if not isinstance(name, str) or name not in TOOL_PARAMETERS or not isinstance(arguments, dict):
        raise ValueError("unknown tool or non-object arguments")
    schema = TOOL_PARAMETERS[name]
    # All current Tool v2 properties are required strings (or there are no properties).
    if set(arguments) != set(schema["required"]):
        raise ValueError("wrong argument keys")
    for key, value in arguments.items():
        if not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value or "\\n" in value:
            raise ValueError("invalid tool argument")
        if name == "search_products" and ("[" in value or "]" in value):
            raise ValueError("search query contains action delimiters")
        enum = schema["properties"][key].get("enum")
        if enum and value not in enum:
            raise ValueError("invalid enum value")
    return name, arguments


def strict_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def parse_call(text):
    match = re.fullmatch(r"\s*<tool_call>\s*(.*?)\s*</tool_call>\s*", text, re.DOTALL)
    if not match:
        raise ValueError("expected exactly one tool call and no prose")
    obj = json.loads(match[1], object_pairs_hook=strict_object)
    if not isinstance(obj, dict) or set(obj) != {"name", "arguments"}:
        raise ValueError("wrong tool call keys")
    return checked_call(obj["name"], obj["arguments"])


class Transcript:
    def __init__(self, tokenizer, observation_tokens=1024):
        self.tokenizer = tokenizer
        self.observation_tokens = observation_tokens
        self.eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if self.eos != tokenizer.eos_token_id or self.eos == tokenizer.unk_token_id:
            raise ValueError("expected the original Qwen3 tokenizer and <|im_end|> EOS")
        probe = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "test"}]
        template = tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
        plain = tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=False)
        self.assistant_prefix = template.removeprefix(plain)
        if self.assistant_prefix != "<|im_start|>assistant\n<think>\n\n</think>\n\n":
            raise ValueError("unexpected Qwen3 non-thinking chat template")
        self.projection_fallbacks = Counter()

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def prompt(self, instruction):
        text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": literal(instruction)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        return self.encode(text)

    def action(self, name, arguments):
        checked_call(name, arguments)
        body = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
        # JSON-escape '<' inside string values rather than changing their meaning.
        body = body.replace("<", "\\u003c")
        return self.encode(f"<tool_call>\n{body}\n</tool_call>") + [self.eos]

    def project(self, name, observation, arguments):
        # Previously compacted teacher observations used a single newline before
        # the footer; the frozen projector expects a blank line there.
        body, sep, footer = observation.rpartition("\n搜索功能是否可用:")
        if sep:
            observation = body.rstrip("\n") + "\n" + sep + footer
        try:
            visible, _ = project_observation(
                name, observation, parameters=arguments, count_tokens=lambda text: len(self.encode(text)),
                token_budget=self.observation_tokens, detail_token_budget=min(512, self.observation_tokens),
                generic_token_budget=min(384, self.observation_tokens),
            )
            return visible
        except ObservationProjectionError as exc:
            # Preserve legal targets rather than cutting an unfit action footer. The
            # episode's overall context cap is still enforced before generating again.
            self.projection_fallbacks[str(exc)] += 1
            return observation

    def feedback(self, observation):
        return self.encode("\n<|im_start|>user\n<tool_response>\n" + literal(observation)
                           + "\n</tool_response><|im_end|>\n" + self.assistant_prefix)





