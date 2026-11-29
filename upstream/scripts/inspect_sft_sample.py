#!/usr/bin/env python3
"""Inspect real-model token spans and assistant-only labels for one SFT task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from shopping_grpo.training.sft.dataset import IGNORE_INDEX, build_supervised_example

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--model", required=True, help="pinned Qwen tokenizer/processor path or model ID")
    parser.add_argument("--max-length", type=int, default=24576)
    args = parser.parse_args()

    manifest = json.loads((ROOT / "data/sft_curriculum/manifest.json").read_text(encoding="utf-8"))
    train_ids = set().union(*(set(bucket["train_task_ids"]) for bucket in manifest["buckets"].values()))
    if args.task_id not in train_ids:
        raise SystemExit("task ID is not in SFT training; development/Final inspection is disallowed")
    source = ROOT / manifest["source"]["path"]
    row = next((json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()
                if json.loads(line)["task_id"] == args.task_id), None)
    if row is None:
        raise SystemExit("training task ID missing from source")

    from transformers import AutoConfig, AutoProcessor, AutoTokenizer
    from shopping_grpo.training.sft.preprocessing import load_preprocessing_components

    tokenizer, processor, _ = load_preprocessing_components(
        args.model, AutoConfig, AutoTokenizer, AutoProcessor,
        local_files_only=Path(args.model).is_dir())
    supervision = {}
    if "supervised_message_indices" in row:
        supervision["supervised_message_indices"] = row["supervised_message_indices"]
    sample = build_supervised_example(row["messages"], row.get("tools") or [], tokenizer,
                                      max_length=args.max_length, chat_template=processor, **supervision)
    if sample is None:
        raise SystemExit("sample rejected by actual chat template or max length")
    spans = []
    labels = sample["labels"]
    start = None
    for index, label in enumerate(labels + [IGNORE_INDEX]):
        if label != IGNORE_INDEX and start is None:
            start = index
        elif label == IGNORE_INDEX and start is not None:
            token_ids = sample["input_ids"][start:index]
            spans.append({"start": start, "end_exclusive": index, "tokens": len(token_ids),
                          "decoded": tokenizer.decode(token_ids)[:1000]})
            start = None
    print(json.dumps({"task_id": args.task_id, "trajectory_id": row.get("trajectory_id"),
                      "chat_template_kwargs": {"enable_thinking": False},
                      "mask_validation_scope": "one actual-tokenizer train sample; not exhaustive",
                      "messages": [{"role": m.get("role"), "tool_names":
                                    [c.get("function", {}).get("name") for c in m.get("tool_calls") or []]}
                                   for m in row["messages"]],
                      "total_tokens": len(labels), "train_tokens": sum(v != IGNORE_INDEX for v in labels),
                      "assistant_spans": spans}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
