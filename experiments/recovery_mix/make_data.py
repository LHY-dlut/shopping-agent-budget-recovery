"""Freeze equal-input replay mixtures with full-assistant and decision-only labels."""
from collections import Counter
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "continuous_sft"))
from freeze import TextProcessor, inspect_supervised_example

LIMIT = 8192
SEED = 20261122


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stable(value):
    return hashlib.sha256(f"{SEED}/{value}".encode()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def jsonl(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def build():
    final = HERE / "data"
    if final.exists():
        raise FileExistsError(final)
    native = read(HERE / "native/manifest.json")
    for f, h in native["files"].items():
        if sha(HERE / "native" / f) != h:
            raise ValueError("native data changed")
    cases = {c["id"]: c for c in lines(HERE / "native/cases.private.jsonl")}
    train = {k for k, c in cases.items() if c["split"] == "pilot_train"}
    fresh = set(cases) - train
    processor = TextProcessor()
    samples = {}
    audit = []
    demonstrations = []
    with gzip.open(HERE / "native/demonstrations.jsonl.gz", "rt", encoding="utf-8") as f:
        for r in map(json.loads, f):
            demonstrations.append(r)
            if r["pair"] not in train:
                continue
            first = r["witness"]["fork_after"]
            count = len(r["witness"]["actions"])
            for action_index in range(first, count):
                message_index = 2 + 2 * action_index
                messages = r["messages"][:message_index + 1]
                if messages[-1]["role"] != "assistant":
                    raise ValueError("action/message alignment changed")
                call = messages[-1]["tool_calls"][0]["function"]["name"]
                if call != r["witness"]["actions"][action_index][0]:
                    raise ValueError("next action does not have its native witness")
                full = inspect_supervised_example(messages, r["tools"], processor, LIMIT, processor)
                audit.append({"pair": r["pair"], "cell": r["cell"], "route": r["route"],
                              "action_index": action_index, "tool": call, "status": full["status"],
                              "reason": full["reason"], "input_tokens": full["total_tokens"]})
                if full["status"] != "KEPT":
                    if full["reason"] != "over_length":
                        raise ValueError(f"unexpected mask/template error: {audit[-1]}")
                    continue
                focused = inspect_supervised_example(
                    messages, r["tools"], processor, LIMIT, processor,
                    supervised_message_indices=[message_index],
                )
                if focused["status"] != "KEPT" or full["example"]["input_ids"] != focused["example"]["input_ids"]:
                    raise ValueError("decision supervision changed the input")
                if not all(b == -100 or b == a for a, b in zip(full["example"]["labels"], focused["example"]["labels"])):
                    raise ValueError("decision labels widened the assistant mask")
                ident = r["pair"], r["cell"], action_index
                samples[ident] = {"row": {"task_id": r["source"], "source_task_ids": r["sources"],
                                          "trajectory_id": f"mix-{r['pair']}-{r['cell']}-{action_index}",
                                          "messages": messages, "tools": r["tools"], "target_message_index": message_index},
                                  "full": full, "focused": focused, "tool": call}
    by_case = {r["pair"]: r for r in demonstrations if r["pair"] in train and r["cell"] == "within"}
    cross = sorted((k for k in train if cases[k]["route"] == "cross_product"), key=stable)
    same = sorted(train - set(cross), key=stable)
    if (len(cross), len(same)) != (13, 31):
        raise ValueError("training case coverage changed")

    def fork(k, cell):
        return by_case[k]["witness"]["fork_after"]

    def target(k, cell, offset=0):
        ident = k, cell, fork(k, cell) + offset
        if ident not in samples:
            raise ValueError(f"required decision does not fit: {ident}")
        return ident

    def ending(k):
        choices = [ident for ident, s in samples.items()
                   if ident[:2] == (k, "neither") and s["tool"] == "finish_without_purchase"]
        return choices[0] if len(choices) == 1 else None

    # Balance 24 buy, 24 navigate/select, 24 stop samples. Every training source
    # is represented, including the eight formerly excluded cross-product cases.
    buys = [target(k, "within") for k in [*cross, *same[:11]]]
    open_targets = [target(k, "switch", 1) for k in cross
                    if (k, "switch", fork(k, "switch") + 1) in samples]
    open_targets = [i for i in open_targets if samples[i]["tool"] == "open_product"]
    if len(open_targets) < 5:
        raise ValueError("too few reachable cross-product open decisions")
    navigate = [target(k, "switch") for k in cross] + open_targets[:5]
    navigate += [target(k, "switch") for k in [*same[30:], *same[:5]]]
    cross_stops = [ending(k) for k in cross if ending(k) is not None]
    if len(cross_stops) < 5:
        raise ValueError("too few full-evidence cross-product stops")
    stops = cross_stops[:5] + [ending(k) for k in same[11:30]]
    if any(i is None for i in stops) or any(len(group) != 24 for group in (buys, navigate, stops)):
        raise ValueError("balanced action coverage not achieved")
    chosen = buys + navigate + stops
    if len(set(chosen)) != 72 or {i[0] for i in chosen} != train:
        raise ValueError("duplicate decision or lost training source")
    category = {i: name for name, group in (("buy", buys), ("navigate", navigate), ("stop", stops)) for i in group}
    previous = read(EXP / "continuous_sft/data/manifest.json")
    replay_path = EXP / "continuous_sft/data/standard.jsonl"
    if sha(replay_path) != previous["arms"]["standard"]["sha256"]:
        raise ValueError("ordinary replay source changed")
    unique = {r["task_id"]: r for r in lines(replay_path)}
    if set(unique) != set(previous["common_sources"]):
        raise ValueError("ordinary replay source coverage changed")
    replay_ids = sorted(unique, key=stable)
    replay_ids += random.Random(SEED).sample(replay_ids, 8)
    replay = []
    for n, tid in enumerate(replay_ids):
        row = deepcopy(unique[tid])
        row.update(trajectory_id=f"mix-replay-{tid}-{n}", training_category="replay", source_task_ids=[tid])
        report = inspect_supervised_example(row["messages"], row["tools"], processor, LIMIT, processor)
        if report["status"] != "KEPT":
            raise ValueError("ordinary replay failed token/mask inspection")
        replay.append((row, report))
    selected = []
    for ident in chosen:
        s = samples[ident]
        row = dict(s["row"], training_category=category[ident])
        selected.append((row, s["full"], s["focused"]))
    order = list(range(144))
    random.Random(SEED).shuffle(order)
    arms = {}
    statistics = {}
    profile = []
    for arm in ("control", "paired"):
        rows = []
        reports = []
        for row, normal in replay:
            rows.append(deepcopy(row))
            reports.append(normal)
        for row, full, focused in selected:
            r = deepcopy(row)
            if arm == "paired":
                r["supervised_message_indices"] = [r["target_message_index"]]
            rows.append(r)
            reports.append(focused if arm == "paired" else full)
        arms[arm] = [rows[i] for i in order]
        statistics[arm] = {
            "rows": len(rows), "input_tokens": sum(r["total_tokens"] for r in reports),
            "labeled_tokens": sum(r["supervised_tokens"] for r in reports),
            "causal_target_tokens": sum(v != -100 for r in reports for v in r["example"]["labels"][1:]),
            "explicit_message_mask_examples": sum("supervised_message_indices" in r for r in rows),
            "max_tokens": max(r["total_tokens"] for r in reports),
            "training_categories": Counter(r["training_category"] for r in rows),
            "loss_normalization": "unchanged Transformers Trainer and model causal-LM loss",
        }
        profile.extend({"arm": arm, "trajectory_id": rows[i]["trajectory_id"], "category": rows[i]["training_category"],
                        "total_tokens": r["total_tokens"], "labeled_tokens": r["supervised_tokens"]}
                       for i, r in enumerate(reports))
    if statistics["control"]["input_tokens"] != statistics["paired"]["input_tokens"]:
        raise ValueError("unequal input token budgets")
    for a, b in zip(arms["control"], arms["paired"]):
        without_mask = {k: v for k, v in b.items() if k != "supervised_message_indices"}
        if a != without_mask:
            raise ValueError("the two arms differ outside the supervision indices")
    train_sources = {s for arm in arms.values() for row in arm for s in row["source_task_ids"]}
    fresh_sources = {s for k in fresh for s in cases[k]["sources"]}
    old_dev = read(EXP / "budget_recovery/data/manifest.json")["dev_sources"]
    old24 = read(EXP / "base_rule_pairs/data/manifest.json")["sources"]
    if train_sources & (fresh_sources | set(old_dev) | set(old24)):
        raise ValueError("source leakage into evaluation")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        dest = Path(tmp) / "data"
        dest.mkdir()
        for arm, rows in arms.items():
            jsonl(dest / (arm + ".jsonl"), rows)
            # Smoke covers long recovery/stop and ordinary replay in each mask condition.
            long = sorted(rows, key=lambda r: len(json.dumps(r["messages"], ensure_ascii=False)), reverse=True)
            smoke = [next(r for r in long if r["training_category"] == name) for name in ("replay", "buy", "navigate", "stop")]
            jsonl(dest / ("smoke-" + arm + ".jsonl"), smoke)
        public = []
        private = []
        for r in demonstrations:
            if r["pair"] not in fresh:
                continue
            text = r["messages"][1]["content"].rsplit("\n", 1)[0]
            oid = stable("holdout/" + text)[:18]
            public.append({"id": oid, "text": text})
            private.append({"id": oid, "pair": r["pair"], "cell": r["cell"], "route": r["route"], "sources": r["sources"],
                            "witness": r["witness"]})
        if len(public) != 36 or len({r["id"] for r in public}) != 36:
            raise ValueError("fresh denominator incomplete")
        jsonl(dest / "fresh.public.jsonl", public)
        jsonl(dest / "fresh.private.jsonl", private)
        jsonl(dest / "token-profile.jsonl", profile)
        jsonl(dest / "all-decision-candidates.jsonl", audit)
        old_manifest = read(EXP / "budget_recovery/data/manifest.json")
        manifest = {
            "schema": "recovery-mix-v1", "seed": SEED, "limit": LIMIT,
            "parent_merged": old_manifest["parent_merged"], "parent_weight_sha256": old_manifest["parent_weight_sha256"],
            "parent_revision": old_manifest["parent_revision"], "train_pairs": sorted(train),
            "fresh_pairs": sorted(fresh), "train_sources": sorted(train_sources), "fresh_sources": sorted(fresh_sources),
            "old_dev_sources": old_dev, "old24_sources": old24,
            "ordinary_unique_sources": len(unique), "replay_rows": len(replay), "recovery_rows": len(chosen),
            "recovered_overlength_cases": read(EXP / "budget_recovery/data/manifest.json")["both_arms_excluded_overlength"],
            "selected_recovery": [{"pair": i[0], "cell": i[1], "action_index": i[2], "category": category[i],
                                   "tool": samples[i]["tool"], "route": cases[i[0]]["route"]} for i in chosen],
            "decision_candidate_rejections": Counter(r["reason"] for r in audit if r["reason"]),
            "fresh_order": [r["id"] for r in public], "native_index_sha256": native["index_sha256"],
            "optimizer_steps": 72, "gradient_accumulation": 2, "batch_size": 1,
            "arms": statistics, "normalization": "input tokens, order, optimizer steps and initial model match; label-token counts differ",
            "native_manifest_sha256": sha(HERE / "native/manifest.json"),
            "replay_source_sha256": sha(replay_path),
            "files": {p.name: sha(p) for p in dest.iterdir()},
        }
        write(dest / "manifest.json", manifest)
        dest.rename(final)
    print("frozen", statistics, flush=True)


if __name__ == "__main__":
    build()
