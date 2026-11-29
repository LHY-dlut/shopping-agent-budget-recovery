"""Freeze source-disjoint native/recovery GRPO inputs without changing source data."""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
REPO = WORKSPACE / "upstream"
MIX = HERE.parent / "recovery_mix"
sys.path[:0] = [str(REPO / "src"), str(HERE.parent / "budget_recovery")]
from shopping_brief import brief
from shopping_grpo.environment.approved_tasks import digest
from shopping_grpo.training.grpo.data_contract import SCHEMA, canonical_prompt, validate_data


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def lines(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


def save(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    final = HERE / "data"
    if final.exists():
        validate_data(final / "train.parquet", REPO, final / "task-registry.json")
        print("Already frozen and verified", final)
        return
    final.mkdir(parents=True)
    cases = lines(MIX / "native/cases.private.jsonl")
    native_manifest = read(MIX / "native/manifest.json")
    for name, expected in native_manifest["files"].items():
        if digest(MIX / "native" / name) != expected:
            raise ValueError("recovery source changed")
    with gzip.open(MIX / "native/demonstrations.jsonl.gz", "rt", encoding="utf-8") as f:
        demonstrations = [json.loads(s) for s in f]
    examples = {(r["pair"], r["cell"]): r for r in demonstrations}
    first = demonstrations[0]
    system = first["messages"][0]["content"]
    initial = json.loads(first["messages"][1]["content"].split("\n")[-1])
    tools = read(REPO / "configs/tools.json")
    tools["tools"] = [t for t in tools["tools"] if t["tool_schema"]["function"]["name"] != "think"]
    schemas = {s["function"]["name"]: s for s in first["tools"]}
    for tool in tools["tools"]:
        tool["tool_schema"] = schemas[tool["tool_schema"]["function"]["name"]]
    save(final / "tools.json", tools)
    exclusions = {
        "recovery_fresh36": sorted({i for c in cases if c["split"] != "pilot_train" for i in c["sources"]}),
        "recovery_observed66": sorted({i for c in lines(HERE.parent / "budget_recovery/native/cases.private.jsonl")
                                        if c["split"] != "pilot_train" for i in c["sources"]}),
        "old24": read(HERE.parent / "base_rule_pairs/data/manifest.json")["sources"],
    }
    save(final / "excluded-sources.json", {"schema": "evaluation-source-closure-v1", "groups": exclusions,
        "input_sha256": {"mix_cases": digest(MIX / "native/cases.private.jsonl"),
                         "observed_cases": digest(HERE.parent / "budget_recovery/native/cases.private.jsonl"),
                         "old24": digest(HERE.parent / "base_rule_pairs/data/manifest.json")}})
    split = read(REPO / "data/sft_curriculum/manifest.json")
    protected = {i for b in split["buckets"].values() for i in b["validation_task_ids"]}
    protected.update(r["task_id"] for r in lines(REPO / "data/evaluation/tasks.jsonl"))
    protected.update(i for group in exclusions.values() for i in group)
    raw_path = REPO / "data/grpo/train.parquet"
    raw = pq.read_table(raw_path)
    raw_rows = raw.to_pylist()
    native_rows = [r for r in raw_rows if r["extra_info"]["task_id"] not in protected]
    removed = sorted(set(r["extra_info"]["task_id"] for r in raw_rows) - {r["extra_info"]["task_id"] for r in native_rows})
    if removed != [7682, 14953, 17219] or len(native_rows) != 997:
        raise ValueError(f"unexpected source exclusion {removed}")
    pq.write_table(pa.Table.from_pylist(native_rows, schema=raw.schema), final / "ordinary-clean.parquet")
    save(final / "ordinary-instructions.json", [{"task_id": r["extra_info"]["task_id"],
         "instruction": r["prompt"][-1]["content"].removeprefix("Instruction: ").strip()} for r in native_rows])
    tasks, replays = [], []
    for c in cases:
        for cell in ("within", "switch", "neither"):
            task = {"task_id": 23421 + len(tasks), "case_id": c["id"] + "/" + cell,
                    "source_task_ids": c["sources"], "split": "train" if c["split"] == "pilot_train" else "validation",
                    "route": c["route"], "cell": cell, "instruction": brief(c, cell), "budget": c["caps"][cell],
                    "approved_offers": [{"source_task_id": o["source"], "asin": o["asin"],
                                         "options": o["options"], "price": o["price"], "title_snippet": o["snippet"]}
                                        for o in c["display"]]}
            if task["split"] == "train" and set(c["sources"]) & protected:
                raise ValueError("recovery training source is held out")
            tasks.append(task)
            d = examples[c["id"], cell]
            replays.append({"task_id": task["task_id"], "case_id": task["case_id"],
                            "actions": d["witness"]["actions"], "fork_after": d["witness"]["fork_after"],
                            "messages": d["messages"], "tools": d["tools"]})
    catalog = HERE.parent / "buy_switch_abstain_cpu/.cache/products.json"
    registry = {"schema": "approved-recovery-registry-v1", "native_task_count": 23421,
                "catalog_json_sha256": digest(catalog), "tasks": tasks}
    save(final / "task-registry.json", registry)
    registry_sha = digest(final / "task-registry.json")
    def row(tid, instruction, sources, case=None):
        return {"data_source": "shopsimulator", "prompt": canonical_prompt(system, instruction, initial),
                "ability": "shopping", "reward_model": {"style": "rule", "ground_truth": None},
                "extra_info": {"task_id": tid, "index": tid, "split": "train" if case is None else case["split"],
                               "task_family": "native" if case is None else "approved_recovery_v1",
                               "case_id": None if case is None else case["case_id"],
                               "source_task_ids": sources, "registry_sha256": registry_sha}}
    ordinary = [row(r["extra_info"]["task_id"], r["prompt"][-1]["content"].removeprefix("Instruction: ").strip(),
                    [r["extra_info"]["task_id"]]) for r in native_rows]
    train = ordinary + [row(t["task_id"], t["instruction"], t["source_task_ids"], t) for t in tasks if t["split"] == "train"]
    val = [row(t["task_id"], t["instruction"], t["source_task_ids"], t) for t in tasks if t["split"] == "validation"]
    lengths = {r["task_id"]: len(r["actions"]) for r in replays}
    smoke_pairs = []
    for route in ("cross_product", "within_product"):
        choices = [c for c in cases if c["split"] == "pilot_train" and c["route"] == route]
        chosen = min(choices, key=lambda c: (max(lengths[t["task_id"]] for t in tasks if t["case_id"].split("/")[0] == c["id"]), c["id"]))
        smoke_pairs.append(chosen["id"])
    smoke = [r for r in train if r["extra_info"]["case_id"] and r["extra_info"]["case_id"].split("/")[0] in smoke_pairs]
    if len(smoke) != 6 or max(lengths[r["extra_info"]["task_id"]] for r in smoke) > 16:
        raise ValueError("short smoke lacks complete paths")
    datasets = {}
    for name, rows, kind in (("train.parquet", train, "train"), ("validation.parquet", val, "validation"),
                             ("smoke.parquet", smoke, "train")):
        pq.write_table(pa.Table.from_pylist(rows), final / name)
        datasets[name] = {"rows": len(rows), "split": kind, "sha256": digest(final / name),
                          "task_ids": sorted(r["extra_info"]["task_id"] for r in rows)}
    save(final / "replay-witnesses.private.json", {"schema": "offline-script-witness-v1", "replays": replays})
    smoke_ids = {r["extra_info"]["task_id"] for r in smoke}
    save(final / "smoke-witnesses.private.json", [{k: r[k] for k in ("task_id", "case_id", "actions")}
         for r in replays if r["task_id"] in smoke_ids])
    receipt = read(MIX / "outputs/mix-20261125-1856/receipts/control.json")
    manifest = {"schema": SCHEMA, "registry_file": "task-registry.json", "registry_sha256": registry_sha,
                "ordinary_file": "ordinary-clean.parquet", "ordinary_sha256": digest(final / "ordinary-clean.parquet"),
                "exclusion_file": "excluded-sources.json", "exclusion_sha256": digest(final / "excluded-sources.json"),
                "source_grpo_sha256": digest(raw_path), "sft_split_sha256": digest(REPO / "data/sft_curriculum/manifest.json"),
                "datasets": datasets, "validation_file": "validation.parquet", "excluded_sources": sorted(protected),
                "removed_original_task_ids": removed, "ordinary_rows": 997, "recovery_train_rows": 132,
                "system_prompt": system, "initial_observation": initial, "smoke_pairs": smoke_pairs,
                "tool_config_file": "tools.json", "tool_config_sha256": digest(final / "tools.json"),
                "model_source": {k: receipt[k] for k in ("run_id", "arm", "base_revision", "weight_sha256", "adapter_sha256", "model_path")},
                "source_receipt_sha256": digest(MIX / "outputs/mix-20261125-1856/receipts/control.json"),
                "semantics": "1129 unique tasks, native 997 plus recovery 132; no oversampling. Starts at home, not an injected checkout fork.",
                "gpu_training": "NOT_RUN"}
    save(final / "manifest.json", manifest)
    validate_data(final / "train.parquet", REPO, final / "task-registry.json")
    print(json.dumps({"status": "FROZEN", "ordinary": 997, "recovery_train": 132, "validation": len(val),
                      "smoke": len(smoke), "removed": removed, "smoke_pairs": smoke_pairs}, ensure_ascii=False))


if __name__ == "__main__":
    main()
