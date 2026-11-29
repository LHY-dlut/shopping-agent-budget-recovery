"""Freeze separate home/checkout panels and reuse the audited native tasks/graders."""
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys

from model_receipts import sha, fingerprint, read

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
SOURCE_DATA = [
    "experiments/base_rule_pairs/data/manifest.json", "experiments/base_rule_pairs/data/public.jsonl",
    "experiments/base_rule_pairs/data/witnesses.private.jsonl", "experiments/recovery_mix/data/fresh.public.jsonl",
    "experiments/recovery_mix/data/fresh.private.jsonl", "experiments/recovery_mix/native/cases.private.jsonl",
    "experiments/grpo_recovery/data/manifest.json", "experiments/grpo_recovery/data/tools.json",
    "upstream/data/sft_curriculum/manifest.json", "upstream/data/evaluation/tasks.jsonl",
]
SUPPORT_DIRS = ("ask_or_act_cpu", "base_rule_pairs", "budget_recovery", "buy_switch_abstain_cpu")
RUNTIME_FILES = ("configs/environment.json", "web_agent_site/envs/web_agent_text_env.py",
                 "web_agent_site/engine/reward.py", "web_agent_site/engine/reward_features.py",
                 "web_agent_site/engine/variant_price.py", "web_agent_site/engine/observation.py",
                 "web_agent_site/engine/search.py", "web_agent_site/engine/comparators.py")


def lines(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]


def task_panels(workspace):
    workspace = Path(workspace)
    old = read(workspace / SOURCE_DATA[0])
    public_rows, private_rows = lines(workspace / SOURCE_DATA[1]), lines(workspace / SOURCE_DATA[2])
    if len(public_rows) != 24 or len(private_rows) != 24:
        raise ValueError("duplicate/missing old24 task")
    public = {r["id"]: r for r in public_rows}
    private = {r["id"]: r for r in private_rows}
    if len(old["order"]) != 24 or len(set(old["order"])) != 24 or set(public) != set(private) or set(public) != set(old["order"]):
        raise ValueError("old24 public/private/frozen denominator mismatch")
    ordinary = [{"task_id": i, "source_group": "old-source-" + str(private[i]["source"]),
                 "sources": [private[i]["source"]], "cell": private[i]["cell"], "route": "native",
                 "text": public[i]["text"]} for i in old["order"]]
    pub, priv = lines(workspace / SOURCE_DATA[3]), lines(workspace / SOURCE_DATA[4])
    cases = {c["id"]: c for c in lines(workspace / SOURCE_DATA[5]) if c["split"] == "fresh_holdout"}
    if len(pub) != 36 or len(priv) != 36 or len(cases) != 12 or [r["id"] for r in pub] != [r["id"] for r in priv] or len({r["id"] for r in pub}) != 36:
        raise ValueError("recovery36 public/private/frozen denominator mismatch")
    recovery = [{"task_id": p["id"], "source_group": t["pair"], "sources": t["sources"],
                 "cell": t["cell"], "route": t["route"], "text": p["text"]} for p, t in zip(pub, priv)]
    if {r["source_group"] for r in recovery} != set(cases):
        raise ValueError("recovery source groups differ")
    spec = importlib.util.spec_from_file_location('frozen_shopping_brief', workspace / 'experiments/budget_recovery/shopping_brief.py')
    brief = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(brief)
    seen = set()
    for p, t in zip(pub, priv):
        c = cases[t['pair']]
        pair = (t['pair'], t['cell'])
        if pair in seen or t['cell'] not in {'within', 'switch', 'neither'} or sorted(t['sources']) != sorted(c['sources']) or t['route'] != c['route'] or p['text'] != brief.brief(c, t['cell']):
            raise ValueError('recovery cells, sources or public brief changed')
        seen.add(pair)
    return {"old24-home": {"start": "home", "family": "ordinary", "tasks": ordinary},
            "recovery36-home": {"start": "home", "family": "recovery", "tasks": recovery},
            "recovery36-checkout": {"start": "checkout", "family": "recovery", "tasks": recovery}}


def build(workspace=WORKSPACE):
    workspace = Path(workspace)
    files = list(SOURCE_DATA)
    for name in SUPPORT_DIRS:
        files.extend(p.relative_to(workspace).as_posix() for p in sorted((workspace / "experiments" / name).glob("*.py")))
    for name in ("eval_protocol.py", "evaluate_pilot.py", "eval_aggregate.py", "model_receipts.py", "hf_eval_service.py"):
        files.append("experiments/grpo_recovery/" + name)
    files.extend("upstream/environments/ShopSimulator/shop_env/" + name for name in RUNTIME_FILES)
    for name in ("environment/tools.py", "environment/actions.py", "environment/observation.py", "evaluation/rollout.py"):
        files.append("upstream/src/shopping_grpo/" + name)
    files.append('upstream/src/shopping_grpo/training/sft/dataset.py')
    manifest = read(workspace / "experiments/grpo_recovery/data/manifest.json")
    common = {"backend": "hf-peft", "context_window": 12288, "generation_reserve": 256, "safety_margin": 512,
              "system_prompt": manifest["system_prompt"],
              "tools": [r["tool_schema"] for r in read(workspace / "experiments/grpo_recovery/data/tools.json")["tools"]],
              "decode": {"temperature": 0.0, "top_p": 1.0, "seed": 42, "max_tokens": 256, "tool_choice": "auto",
                         "parallel_tool_calls": False, "chat_template_kwargs": {"enable_thinking": False}, "stream": False},
              "max_decisions": 35, "max_environment_actions_including_prefix": 35,
              "request_timeout": 240, "episode_timeout": 360, "extra_budget_guard": False, "attempts_per_task": 1,
              "judge_scope": "deterministic_only", "parser": "verl==0.8.0:qwen3_coder",
              "primary": "frozen task-contract correctness; native strict gold with reward_valid is separate",
              "generation_eos_policy": "union of native model EOS and pinned chat-tokenizer EOS; max_tokens remains 256",
              "chat_template_message_policy": "existing SFT normalize_messages_for_chat_template; wire messages unchanged",
              "source_files": {name: sha(workspace / name) for name in sorted(set(files))},
              "catalog_gzip_sha256": sha(workspace / "upstream/environments/ShopSimulator/shop_env/data/fine_items_eval_train_all.json.gz")}
    panels = task_panels(workspace)
    for name, panel in panels.items():
        panel["name"] = name
        panel["denominator"] = len(panel["tasks"])
        panel["protocol_id"] = fingerprint({"common": common, "panel": panel})
    return {"schema": "paired-shopping-grpo-evaluation-v1", "common": common, "panels": panels,
            "model_load_gpu": "NOT_RUN", "note": "checkout and home are distinct protocols; never pool their numerators"}


def load(path, workspace=WORKSPACE):
    document = read(path)
    if document != build(workspace):
        raise ValueError("frozen evaluation protocol/source changed; do not overwrite the old protocol")
    return document


def native_runtime(workspace, assets):
    """Configure the existing embedded runtime, not a second environment implementation."""
    workspace, assets = Path(workspace), Path(assets)
    if not (assets / "products.json").is_file() or not (assets / "products.sqlite3").is_file():
        raise ValueError("prepared native CPU assets missing")
    index_manifest = read(assets / "products.manifest.json")
    if index_manifest["product_data_sha256"] != sha(assets / "products.json") or index_manifest["product_count"] != 23421:
        raise ValueError("native product/index fingerprint mismatch")
    sys.path[:0] = [str(workspace / 'upstream/src'), str(workspace / 'upstream/environments/ShopSimulator/shop_env')]
    for name in ("budget_recovery", "base_rule_pairs", "buy_switch_abstain_cpu"):
        sys.path.insert(0, str(workspace / "experiments" / name))
    protocol = importlib.import_module("recovery_protocol")
    original = importlib.import_module("run_pairs")
    runtime = importlib.import_module("runtime")
    # These module globals are the old runtime's asset injection points. No
    # historical file, index, protocol lock or task is modified.
    runtime.PRODUCTS, runtime.INDEX = assets / "products.json", assets / "products.sqlite3"
    runtime.prepare = lambda: dict(index_manifest)
    server, _ = runtime.start_server()
    environment_id = fingerprint({"products": sha(assets / "products.json"), "index": sha(assets / "products.sqlite3"),
                                  "environment_config": sha(workspace / "upstream/environments/ShopSimulator/shop_env/configs/environment.json")})
    return runtime, protocol, original, server, environment_id
