"""Evaluate an identified merged checkpoint on the original 24-task panel."""
import argparse
from collections import Counter
from copy import deepcopy
import csv
import gzip
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "base_rule_pairs"
sys.path.insert(0, str(ORIGINAL))
import run_pairs as base
from compare import read_arm, stats

TRAINED = ("standard", "focused")
ARMS = (*TRAINED, "prompted_base")
PROMPT_GUIDE = (
    "\n工具操作速查（仅根据本轮页面选择下一步）：\n"
    "search_home 且 search_available 为 true 时，用 search_products 发起搜索。"
    "在结果页从 products 复制要打开的 asin。\n"
    "在 product_detail 检查用户明确要求的规格，并从 available_options 复制选项值。"
    "在 information_subpage 看完要回到刚才的商品时，用 prev_page；back_to_search 会离开该商品。\n"
    "所需规格已选，selected_price 符合预算，且现有证据满足用户要求时，直接调用 buy_now。"
    "不符时继续寻找候选。每轮只发出一个工具调用，省略解释；无参数动作用空对象。"
)


def identity(session, arm):
    if not re.fullmatch("[a-zA-Z0-9_-]+", session) or arm not in ARMS:
        raise ValueError("invalid session or arm")
    if arm == "prompted_base":
        return base.ALIAS, base.MODEL_ROOT
    root = f"/root/autodl-tmp/shopping-agent/outputs/pilots/{session}/{arm}"
    return f"qwen35-2b-{session}-{arm}", root


def actor(session, arm):
    # Execute the sealed policy bytes independently. Only the wire model ID and
    # expected /v1/models root differ. The historical Base module stays immutable.
    spec = importlib.util.spec_from_file_location("paired_sft_actor", ORIGINAL / "agents.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    alias, root = identity(session, arm)
    module.ALIAS, module.MODEL_ROOT = alias, root if arm=="prompted_base" else root + "/merged"
    if arm == "prompted_base":
        module.PROMPT += PROMPT_GUIDE
    return module


def receipt(session, arm):
    path = HERE / "checks" / session / arm
    config = base.read_json(HERE / "data/manifest.json")
    alias, remote = identity(session, arm)
    if arm == "prompted_base":
        expected = "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"
        values = (path / "base-weights.sha256").read_text().split()
        if values != [expected,remote+"/model.safetensors-00001-of-00001.safetensors"]:
            raise ValueError("wrong Base weights for the prompt control")
        return {"alias":alias,"root":remote,"base_weight_sha256":expected,"base_revision":base.REV,
                "prompt_sha256":base.fingerprint(base.PROMPT+PROMPT_GUIDE)}
    s = base.read_json(path / "train_summary.json")
    merge = base.read_json(path / "merge_manifest.json")
    expected_base = base.MODEL_ROOT
    if (s["trainer_global_step"], s["train_examples"], s["arguments"]["revision"],
        s["arguments"]["model"], s["arguments"]["output"], s["arguments"]["train"]) != (
        48, 96, base.REV, expected_base, remote + "/adapter",
        remote.rsplit("/", 1)[0] + "/data/" + arm + ".jsonl"):
        raise ValueError("training receipt does not identify this model")
    if merge["source"]["adapter"] != remote + "/adapter" or merge["source"]["base_model"] != expected_base or merge["source"]["base_revision"] != base.REV or merge["output"] != remote + "/merged":
        raise ValueError("mismatched merge lineage")
    shas = {}
    for line in (path / "weights.sha256").read_text().splitlines():
        h, f = line.split(None, 1)
        if not re.fullmatch("[0-9a-f]{64}", h) or not f.startswith(remote + "/") or f in shas:
            raise ValueError("invalid weight receipt")
        shas[f] = h
    if remote + "/adapter/adapter_model.safetensors" not in shas or not any(f.startswith(remote+"/merged/") for f in shas):
        raise ValueError("missing merged or adapter weight checksum")
    data_sha = base.file_hash(HERE / "data" / (arm + ".jsonl"))
    if data_sha != config["arms"][arm]["sha256"]:
        raise ValueError("training data changed")
    return {"alias": alias, "root": remote+"/merged", "weights": shas, "base_revision": base.REV,
            "training_data_sha256": data_sha, "train_summary_sha256": base.file_hash(path/"train_summary.json")}


def protocol_for_arm(reference, arm):
    if arm == "prompted_base":
        return base.fingerprint({"reference":reference,"prompt_sha256":base.fingerprint(base.PROMPT+PROMPT_GUIDE)})
    return reference


def collect(session, arm, port, cutoff, scope):
    manifest, public, truth = base.panel()
    reference = base.locked(manifest)
    protocol = protocol_for_arm(reference, arm)
    ids = manifest["canary"] if scope == "canary" else manifest["order"]
    root = HERE / "outputs" / session
    directory = root / arm
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = receipt(session, arm)
    actor_id = base.fingerprint(checkpoint)
    old = read_arm(root, arm, manifest, truth, protocol)
    if any(row.get("actor_id") != actor_id for row in old.values()):
        raise ValueError("previous attempts used a different model")
    policy = actor(session, arm)
    transport = policy.LocalVllm(port)
    card = transport.identify()
    clock_limit = time.monotonic() + cutoff - time.time()
    server, index = base.start_server()
    try:
        if index["index_sha256"] != manifest["index_sha256"]:
            raise ValueError("changed native product index")
        for i in ids:
            if i in old:
                continue
            if time.monotonic() >= clock_limit:
                break
            t = truth[i]
            goal = deepcopy(server.goals[t["source"]])
            goal.update(deepcopy(t["goal_patch"]))
            result = {"id": i, "source": t["source"], "cell": t["cell"], "arm": arm, "synthetic": False,
                      "actor_id": actor_id, "checkpoint": checkpoint, "protocol_id": protocol, "reference_protocol_id":reference,
                      "run_id": uuid4().hex, "started": base.stamp(), "status": "running", "served_model": card}
            path = directory / (i + ".json")
            with path.open("x", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False)
            start = time.monotonic()
            records, trace, terminal, error = [], [], None, None
            try:
                with base.episode(server, goal) as episode:
                    trace = episode.trace
                    policy.play_chat(public[i], episode, transport, records, min(clock_limit, start + 360))
                    terminal = episode.terminal
                    status = "completed" if terminal else "missing_terminal"
            except policy.ProbeError as exc:
                status, error = exc.status, str(exc)
            except KeyboardInterrupt:
                status, error = "cancelled", "session interrupted"
            except Exception as exc:
                status, error = "infrastructure", f"{type(exc).__name__}: {exc}"
            transcript = directory / (i + ".trace.json.gz")
            with gzip.open(transcript, "wt", encoding="utf-8") as f:
                json.dump({"run_id": result["run_id"], "steps": trace, "model_turns": records, "terminal": terminal}, f, ensure_ascii=False)
            grade = base.score(server, t, goal, terminal, trace, status)
            usages = [r.get("usage") or {} for r in records]
            tokens = {k: sum(u[k] for u in usages) if usages and all(isinstance(u.get(k), int) for u in usages) else None
                      for k in ("prompt_tokens", "completion_tokens")}
            result.update(status=status, error=error, ended=base.stamp(), seconds=time.monotonic()-start,
                          env_calls=len(trace), model_requests=len(records), rejected=sum("rejected" in r for r in records),
                          tokens=tokens, trace_sha256=base.file_hash(transcript), grade=grade)
            base.atomic(path, result)
            print(arm, i, status, grade["reason"], "actions", len(trace), flush=True)
            if status in {"infrastructure", "timeout", "cancelled"}:
                raise SystemExit(2)
    finally:
        server.search_engine.close()


def report(session):
    manifest, _, truth = base.panel()
    pid = base.locked(manifest)
    root = HERE / "outputs" / session
    rows = {a: read_arm(base.REAL if a not in ARMS else root, a, manifest, truth, protocol_for_arm(pid,a))
            for a in ("base", *base.RULES, *ARMS)}
    for a in ARMS:
        if rows[a] and any(r.get("actor_id") != base.fingerprint(receipt(session, a)) for r in rows[a].values()):
            raise ValueError("checkpoint attribution changed")
    ids = manifest["order"]
    metrics = {a: dict(stats(rs,ids), requests=sum(r.get("model_requests",0) for r in rs.values()),
                       rejected=sum(r.get("rejected",0) for r in rs.values())) for a, rs in rows.items()}
    paired = {}
    for a,b in [("standard","base"), ("standard",base.RULES[0]), ("focused","standard"), ("prompted_base","base")]:
        cells = Counter()
        for i in ids:
            left, right = (rows[n].get(i,{}).get("grade",{}) for n in (a,b))
            if "verified" not in left or "verified" not in right:
                cells["missing"] += 1
            else:
                cells["both" if left["verified"] and right["verified"] else "left_only" if left["verified"] else "right_only" if right["verified"] else "neither_verified"] += 1
        paired[a+"_vs_"+b] = dict(cells)
    root.mkdir(parents=True, exist_ok=True)
    base.atomic(root/"comparison.json", {"protocol_id":pid, "frozen_tasks":len(ids), "sources":len(manifest["sources"]),
                                       "arms":metrics, "paired_verified_purchase":paired})
    with (root/"by_task.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w=csv.writer(f); w.writerow(["id","source","cell","arm","status","verified","outcome","actions","requests","rejected"])
        for i in ids:
            for a,rr in rows.items():
                r=rr.get(i,{}); g=r.get("grade",{})
                w.writerow([i,truth[i]["source"],truth[i]["cell"],a,r.get("status","missing"),g.get("verified"),g.get("reason"),
                            r.get("env_calls"),r.get("model_requests"),r.get("rejected")])
    print(json.dumps(metrics,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=["run","report"])
    parser.add_argument("--session",required=True)
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--port",type=int,default=18122)
    parser.add_argument("--cutoff",type=int)
    parser.add_argument("--scope",choices=["canary","all"],default="all")
    args=parser.parse_args()
    if args.operation=="report":
        report(args.session)
    elif args.arm and args.cutoff:
        collect(args.session,args.arm,args.port,args.cutoff,args.scope)
    else:
        parser.error("--arm and --cutoff required for run")
