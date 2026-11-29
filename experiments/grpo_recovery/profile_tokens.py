"""Use the existing hash-checked Qwen tokenizer/template on frozen GRPO inputs/replays."""
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / "upstream"
sys.path[:0] = [str(HERE.parent / "continuous_sft"), str(REPO / "src")]
from freeze import TextProcessor
from shopping_grpo.training.sft.dataset import normalize_messages_for_chat_template
from shopping_grpo.environment.approved_tasks import digest


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def summarize(values):
    values = sorted(values)
    return {"count": len(values), **{f"p{q}": values[round((len(values) - 1) * q / 100)] for q in (50, 90, 95, 99)}, "max": max(values)}


def main():
    import pyarrow.parquet as pq
    proc = TextProcessor()
    manifest = read(HERE / "data/manifest.json")
    latest = read(HERE / "latest-offline.json")
    source = HERE / latest["run"] / "scripted-trajectories.jsonl.gz"
    with gzip.open(source, "rt", encoding="utf-8") as f:
        trajectories = [json.loads(s) for s in f]
    tools = read(HERE / "data/replay-witnesses.private.json")["replays"][0]["tools"]
    configured = [t["tool_schema"] for t in read(HERE / "data/tools.json")["tools"]]
    if tools != configured:
        raise ValueError("SFT and GRPO tool schemas differ")
    def count(messages, generation=True):
        text = proc.apply_chat_template(normalize_messages_for_chat_template(messages), tools=tools,
                                       tokenize=False, add_generation_prompt=generation, enable_thinking=False)
        return len(proc(text)["input_ids"])
    inputs = {}
    for name in ("train.parquet", "validation.parquet", "smoke.parquet"):
        rows = pq.read_table(HERE / "data" / name).to_pylist()
        lengths = [count(r["prompt"]) for r in rows]
        inputs[name] = {**summarize(lengths), "over_4096": sum(n > 4096 for n in lengths)}
        if any(n > 4096 for n in lengths):
            raise ValueError("frozen initial prompt exceeds 4096")
    lengths = []
    smoke_ids = set(manifest["datasets"]["smoke.parquet"]["task_ids"])
    for r in trajectories:
        messages = r["messages"]
        prompt_length = count(messages[:2])
        # Every pre-assistant context is checked; the final terminal tool is never regenerated on.
        pre_inputs = [count(messages[:i]) for i, m in enumerate(messages) if m["role"] == "assistant"]
        total = count(messages, generation=False)
        lengths.append({"task_id": r["task_id"], "case_id": r["case_id"], "actions": r["actions"],
                        "prompt": prompt_length, "response_including_observations": total - prompt_length,
                        "total": total, "max_pre_generation": max(pre_inputs), "smoke": r["task_id"] in smoke_ids})
    smoke = [r for r in lengths if r["smoke"]]
    if len(smoke) != 6 or any(r["max_pre_generation"] > 11264 or r["response_including_observations"] > 8192
                              or r["total"] > 12288 or r["actions"] > 16 for r in smoke):
        raise ValueError("complete smoke witnesses exceed configured bounds: " + json.dumps(smoke))
    metadata = read(REPO / "outputs/handoff/stage-b/download-metadata.json")
    result = {"status": "PINNED_TOKENIZER_PROFILED", "model_revision": manifest["model_source"]["base_revision"],
              "tokenizer_files": {r["path"]: r["sha256"] for r in metadata["files"] if r["path"] in {"tokenizer.json", "chat_template.jinja"}},
              "input_datasets": inputs, "trajectory_total": summarize([r["total"] for r in lengths]),
              "response_including_observations": summarize([r["response_including_observations"] for r in lengths]),
              "over_short_total_budget": sum(r["total"] > 12288 for r in lengths),
              "over_short_generation_input": sum(r["max_pre_generation"] > 11264 for r in lengths),
              "over_short_response_budget": sum(r["response_including_observations"] > 8192 for r in lengths),
              "smoke": smoke, "trajectories": lengths, "source_sha256": digest(source), "gpu": "NOT_RUN",
              "limitation": "Scripted complete paths only. Sampled model rollouts can be longer and must obey runtime context bounds."}
    destination = HERE / "token-profile.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: result[k] for k in ("status", "input_datasets", "trajectory_total", "over_short_response_budget", "smoke")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
