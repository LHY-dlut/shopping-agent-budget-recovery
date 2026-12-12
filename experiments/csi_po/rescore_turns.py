"""首个聊天或原生 EOS 结束本轮，再验证工具调用个数、参数和角色。"""

import json
import re
from typing import Any

from jsonschema import Draft202012Validator

from eval_csi_metrics import _classify_predicted_tool

EOS = {"<|endoftext|>": 248044, "<|im_end|>": 248046}
END_TURN = re.compile("|".join(map(re.escape, EOS)))

# 冻结模板允许调用前的自然语言说明，生成末尾只可有一次 EOS。
_FN_RE = re.compile(r"<tool_call>\s*<function=([A-Za-z_]\w*)>(.*?)</function>\s*</tool_call>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([A-Za-z_]\w*)>(.*?)</parameter>", re.DOTALL)
_RESERVED_TAG_RE = re.compile(r"</?(?:tool_call|function|parameter)(?:[=>])")


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON field")
        obj[key] = value
    return obj


def parse_generated_tool_call(text: str) -> tuple[str | None, dict[str, Any]]:
    """接受一个完整调用；格式、数量或参数载体错误均记为非法动作。"""
    raw = re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>)$", "", text.strip()).strip()
    if raw.startswith("{"):
        try:
            obj = json.loads(raw, object_pairs_hook=_unique_object)
            if set(obj) != {"name", "arguments"} or not isinstance(obj["name"], str):
                return None, {}
            args = obj["arguments"]
            if isinstance(args, str):
                args = json.loads(args, object_pairs_hook=_unique_object)
            if isinstance(args, dict):
                return obj["name"], args
        except (TypeError, ValueError):
            pass
        return None, {}

    prefix, tag, rest = raw.partition("<tool_call>")
    if not tag or _RESERVED_TAG_RE.search(prefix) or raw.count("<tool_call>") != 1:
        return None, {}
    match = _FN_RE.fullmatch(tag + rest)
    if match is None:
        return None, {}
    name, body = match.groups()
    args = {}
    body = body.strip()
    while body:
        param = _PARAM_RE.match(body)
        if param is None:
            return None, {}
        key, value = param.groups()
        if key in args or _RESERVED_TAG_RE.search(value):
            return None, {}
        args[key] = value.strip()
        body = body[param.end():].lstrip()
    return name, args


def tool_schemas(task):
    return {tool["function"]["name"]: tool["function"]["parameters"] for tool in task["tools"]}


def parse_first_turn(raw, candidates, schemas):
    match = END_TURN.search(raw)
    first = raw[:match.start()] if match else raw
    tool, args = parse_generated_tool_call(first)
    if tool not in schemas:
        role = "invalid"
    elif not Draft202012Validator(schemas[tool]).is_valid(args):
        role = "invalid_args"
    else:
        role = _classify_predicted_tool(tool, args, candidates)
    return first, match.group() if match else None, role, tool, args
