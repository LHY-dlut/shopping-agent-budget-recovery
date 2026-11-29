#!/usr/bin/env python3
"""在固定 ShopSimulator benchmark 上评测 OpenAI-compatible 本地或远端模型。"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
try:
    from scripts.run_control import RunRecord, sha256
except ModuleNotFoundError:
    from run_control import RunRecord, sha256

from shopping_grpo.evaluation.summary import summarize_trajectories
from shopping_grpo.evaluation.rollout import OpenAIChatClient, collect_tasks, load_tasks


def parse_args():
    parser = argparse.ArgumentParser(description="评测 Base、SFT 或 GRPO Shopping Agent")
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="原始评测轨迹 JSONL")
    parser.add_argument("--summary", type=Path, required=True, help="汇总指标 JSON")
    parser.add_argument("--base-url", default="http://127.0.0.1:5700")
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", required=True, help="actual pinned 40-hex base revision from the model/service lineage")
    parser.add_argument("--llm-base-url", required=True)
    parser.add_argument("--api-key", required=True, help="本地 vLLM 可传 EMPTY")
    parser.add_argument("--max-steps", type=int, default=35)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="单次模型生成上限；防止未调用工具时耗尽完整上下文。",
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=24576,
        help="上下文窗口；传 0 禁用 vLLM /tokenize 依赖。",
    )
    parser.add_argument("--context-safety-margin", type=int, default=512)
    parser.add_argument(
        "--context-compaction",
        action="store_true",
        help="上下文接近上限时压缩较早的交互；默认关闭。",
    )
    parser.add_argument(
        "--observation-token-budget",
        type=int,
        default=1536,
        help="Observation token 预算；传 0 禁用 vLLM /tokenize 依赖。",
    )
    parser.add_argument("--observation-detail-token-budget", type=int, default=4096)
    parser.add_argument("--observation-generic-token-budget", type=int, default=768)
    parser.add_argument("--observation-search-top-k", type=int, default=20)
    return parser.parse_args()


def _read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def execute_evaluation(args, tasks, client, *, run_root=None):
    """Track an in-process collection, with secrets excluded from the run config."""
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key != "api_key"}
    config["task_manifest_sha256"] = sha256(args.benchmark)
    config["model_source_verification"] = "declared base revision; independently verify server/service lineage"
    config["seed"] = "UNRESOLVED: no explicit server generation seed configured"
    record = RunRecord(stage="evaluation", output_root=run_root or ROOT / "outputs/runs", config=config)
    record.transition("RUNNING")
    try:
        collect_tasks(tasks, client=client, output_path=args.output, base_url=args.base_url, max_steps=args.max_steps)
        summary = summarize_trajectories([task["task_id"] for task in tasks], _read_jsonl(args.output))
        summary["run_id"] = record.run_id
        summary["protocol"] = {key: config[key] for key in config if key not in {"output", "summary"}}
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        record.artifact("task_manifest", args.benchmark)
        record.artifact("trajectories", args.output)
        record.artifact("summary", args.summary)
        record.transition("SUCCEEDED")
        return summary
    except KeyboardInterrupt:
        record.transition("CANCELLED", failure="evaluation cancelled; collection releases its environment")
        raise
    except Exception as exc:
        record.transition("FAILED", failure=f"{type(exc).__name__}: {exc}")
        raise


def main():
    args = parse_args()
    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.model_revision):
        raise SystemExit("--model-revision must be an actual pinned 40-hex commit")
    if args.max_steps < 1:
        raise SystemExit("--max-steps 必须为正数")
    if args.max_tokens < 1:
        raise SystemExit("--max-tokens 必须为正数")
    if args.context_window < 0:
        raise SystemExit("--context-window 不能为负数")
    if args.context_window and args.context_window <= args.max_tokens + args.context_safety_margin:
        raise SystemExit("--context-window 必须大于 --max-tokens 与安全余量之和")
    if args.observation_token_budget < 0:
        raise SystemExit("--observation-token-budget 不能为负数")
    tasks = load_tasks(args.benchmark)
    expected = [task["task_id"] for task in tasks]
    if not expected or len(expected) != len(set(expected)):
        raise SystemExit("benchmark must contain nonempty unique task IDs")
    for path, metadata_name, hash_key in ((ROOT / "data/development/tasks.jsonl", "manifest.json", "task_manifest_sha256"),
                                           (ROOT / "data/evaluation/tasks.jsonl", "metadata.json", "sha256")):
        if args.benchmark.resolve() == path.resolve():
            metadata = json.loads((path.parent / metadata_name).read_text(encoding="utf-8"))
            if len(tasks) != metadata["tasks"] or sha256(path) != metadata[hash_key]:
                raise SystemExit("frozen benchmark count/hash mismatch")
    client = OpenAIChatClient(
        model=args.model,
        base_url=args.llm_base_url,
        api_key=args.api_key,
        temperature=args.temperature,
        top_p=args.top_p,
        timeout=args.timeout,
        max_tokens=args.max_tokens,
        context_window=args.context_window,
        context_safety_margin=args.context_safety_margin,
        context_compaction_enable=args.context_compaction,
        observation_token_budget=args.observation_token_budget,
        observation_detail_token_budget=args.observation_detail_token_budget,
        observation_generic_token_budget=args.observation_generic_token_budget,
        observation_search_top_k=args.observation_search_top_k,
        chat_template_kwargs={"enable_thinking": False},
    )
    args.chat_template_kwargs = {"enable_thinking": False}
    args.reward_contract = "shopsimulator-reward-v3"
    summary = execute_evaluation(args, tasks, client)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
