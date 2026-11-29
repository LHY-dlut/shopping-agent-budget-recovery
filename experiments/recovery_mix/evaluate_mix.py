"""Reuse the native budget runner for fresh tasks, observed tasks and the old 24-task regression."""
import argparse
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "budget_recovery"
sys.path.insert(0, str(OLD))
import evaluate_recovery as reference
import agents
from recovery_protocol import brief
from launch import read, sha, shared


def module_from(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fresh_panel():
    m = read(HERE / "data/manifest.json")
    for n, h in m["files"].items():
        if sha(HERE / "data" / n) != h:
            raise ValueError("frozen mixture/holdout changed: " + n)
    native = read(HERE / "native/manifest.json")
    if sha(HERE / "native/manifest.json") != m["native_manifest_sha256"]:
        raise ValueError("native manifest changed")
    for n, h in native["files"].items():
        if sha(HERE / "native" / n) != h:
            raise ValueError("native witness changed")
    public = reference.read_jsonl(HERE / "data/fresh.public.jsonl")
    private = reference.read_jsonl(HERE / "data/fresh.private.jsonl")
    cases = {r["id"]: r for r in reference.read_jsonl(HERE / "native/cases.private.jsonl") if r["split"] == "fresh_holdout"}
    if (set(cases) != set(m["fresh_pairs"]) or [r["id"] for r in public] != m["fresh_order"]
            or [r["id"] for r in private] != m["fresh_order"] or len(set(m["fresh_order"])) != 36):
        raise ValueError("fresh task denominator changed")
    cells = set()
    for p, t in zip(public, private):
        pair = t["pair"], t["cell"]
        if pair in cells or t["cell"] not in ("within", "switch", "neither") or set(p) != {"id", "text"}:
            raise ValueError("duplicate or foreign public condition")
        if p["text"] != brief(cases[t["pair"]], t["cell"]):
            raise ValueError("public/private task mismatch")
        cells.add(pair)
    m = dict(m, dev_order=m["fresh_order"], pilot_dev=m["fresh_pairs"])
    return m, public, {r["id"]: r for r in private}, cases


def endpoint(arm, port, receipt_path):
    plan_file = HERE / "ready/training-plan.json"
    plan = read(plan_file)
    core = shared(plan_file.parent, plan)
    m = read(HERE / "data/manifest.json")
    r = read(receipt_path)
    core.check_receipt(r, arm, m, sha(HERE / "data/manifest.json"))
    policy = module_from(Path(agents.__file__), "mixture_actor")
    policy.ALIAS = r["alias"]
    policy.MODEL_ROOT = r["model_path"]
    transport = policy.LocalVllm(port)
    return policy, transport, transport.identify(), reference.signature(r)


def kernel(panel):
    k = module_from(OLD / "evaluate_recovery.py", "mixture_budget_kernel")
    mix = read(HERE / "data/manifest.json")
    evidence = fresh_panel() if panel == "fresh" else reference.panel()
    dependency_contract = reference.protocol(reference.panel()[0])
    files = [Path(__file__), HERE / "launch.py", OLD / "evaluate_recovery.py", OLD / "summarize.py", OLD / "regress24.py"]
    contract = {"schema": "recovery-mix-eval-v1", "panel": panel,
                "mixture_manifest": sha(HERE / "data/manifest.json"),
                "task_order": evidence[0]["dev_order"], "rule_and_actor_contract": dependency_contract,
                "code": {str(p.relative_to(HERE.parents[1]).as_posix()): sha(p) for p in files}}
    k.LOCK = HERE / "data" / (panel + ".eval.lock.json")
    k.panel = fresh_panel if panel == "fresh" else reference.panel
    k.protocol = lambda m: deepcopy(contract)
    k.model_endpoint = endpoint
    return k, evidence


def summary(output, actors, panel):
    k, _ = kernel(panel)
    summarizer = module_from(OLD / "summarize.py", "mixture_summary")
    summarizer.ev = k
    return summarizer.main(output, actors)


def run_fixture(output, limit=3):
    k, evidence = kernel("fresh")
    m, public, private, cases = evidence
    turn = None
    policy = module_from(Path(agents.__file__), "mixture_fixture_actor")
    count = 0

    def transport(payload, timeout):
        nonlocal turn, count
        count += 1
        text = payload["messages"][1]["content"].rsplit("\n", 1)[0]
        tid = next(p["id"] for p in public if p["text"] == text)
        if turn is None or turn[0] != tid:
            witness = private[tid]["witness"]
            turn = tid, iter(witness["actions"][witness["fork_after"]:])
        name, args = next(turn[1])
        tc = {"id": f"fixture_{count}", "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
        return {"model": policy.ALIAS, "choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None, "tool_calls": [tc]}}]}

    server, idx = k.start_server()
    try:
        k.collect("paired", "checkout", False, server, evidence, output, limit, time.monotonic() + 120,
                  (policy, transport, {"id": policy.ALIAS, "root": "fixture", "synthetic": True}, "synthetic-mixture-fixture"))
    finally:
        server.search_engine.close()
    summary(output, ["paired"], "fresh")
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("plan", "seal", "rules", "run", "summary", "fixture", "regression24"))
    p.add_argument("--panel", choices=("fresh", "observed66"), default="fresh")
    p.add_argument("--arm", choices=("parent", "control", "paired"), default="parent")
    p.add_argument("--actors", nargs="+", default=["parent", "control", "paired"])
    p.add_argument("--receipt", type=Path)
    p.add_argument("--start", choices=("home", "checkout"), default="checkout")
    p.add_argument("--guard", action="store_true")
    p.add_argument("--port", type=int, default=18122)
    p.add_argument("--minutes", type=float, default=12)
    p.add_argument("--limit", type=int)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    output = a.output or HERE / "outputs" / ("fixtures" if a.op == "fixture" else a.panel)
    if any(output.resolve().is_relative_to(p.resolve()) for p in (OLD, HERE.parent / "base_rule_pairs", HERE.parent / "continuous_sft")):
        p.error("outputs must stay separate from historical experiments")
    if not 0 < a.minutes <= 60 or a.limit is not None and a.limit < 1:
        p.error("invalid time/task bound")
    if a.op == "regression24":
        if not a.receipt:
            p.error("--receipt required")
        reg = module_from(OLD / "regress24.py", "mixture_old24")
        reg.ev = module_from(OLD / "evaluate_recovery.py", "mixture_old24_kernel")
        reg.ev.model_endpoint = endpoint
        return reg.run(a.arm, a.receipt, a.port, a.minutes, output)
    k, evidence = kernel(a.panel)
    contract = k.protocol(evidence[0])
    if a.op == "seal":
        with k.LOCK.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(contract, f, ensure_ascii=False, indent=2)
    if read(k.LOCK) != contract:
        raise ValueError("evaluation protocol changed")
    if a.op in ("plan", "seal"):
        print("PLANNED", a.panel, len(evidence[1]), "tasks", reference.signature(contract))
        return
    if a.op == "fixture":
        return run_fixture(output, a.limit or 3)
    if a.op == "summary":
        return summary(output, a.actors, a.panel)
    if a.op == "run" and (not a.receipt or a.output is None):
        p.error("real model runs require --receipt and an explicit run output")
    model = endpoint(a.arm, a.port, a.receipt) if a.op == "run" else None
    server, idx = k.start_server()
    try:
        if idx["index_sha256"] != evidence[0]["native_index_sha256"]:
            raise ValueError("native search index changed")
        for name in (k.RULES if a.op == "rules" else (a.arm,)):
            k.collect(name, a.start, a.guard, server, evidence, output, a.limit, time.monotonic() + a.minutes * 60, model)
    finally:
        server.search_engine.close()


if __name__ == "__main__":
    main()
