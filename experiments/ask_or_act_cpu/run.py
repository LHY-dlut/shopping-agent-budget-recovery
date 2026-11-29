"""Build, validate and run the offline Ask-or-Act protocol. No model imports."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from pathlib import Path
import platform
import statistics
import sys
import time
import traceback

from common import (HERE, UPSTREAM, SCHEMA, EVIDENCE, canonical_json, digest_json, file_hash,
                    read_json, read_jsonl, write_json, write_jsonl, offline_only,
                    build_index, MultiFieldBM25Searcher, satisfies, offer_key)
from build import build_dataset, offers_for, project_product, PRODUCT_PATH
from protocol import Episode
from policies import POLICIES, run_policy


def validate_dataset(dataset, *, upstream=UPSTREAM):
    dataset, upstream = Path(dataset), Path(upstream)
    if (dataset / "quarantine.json").exists():
        raise ValueError("dataset quarantined after semantic review; use prototype_v3")
    manifest = read_json(dataset / "manifest.json")
    if manifest["schema"] != SCHEMA or manifest["evidence_kind"] != EVIDENCE:
        raise ValueError("wrong dataset protocol/evidence kind")
    if manifest.get("selection_review_sha256") != file_hash(HERE / "selection_review.json"):
        raise ValueError("selection review missing or changed")
    for name, expected in manifest["files_sha256"].items():
        if file_hash(dataset / name) != expected:
            raise ValueError(f"dataset changed: {name}")
    for name, expected in {**manifest["input_sha256"], **manifest["binding_sha256"]}.items():
        if file_hash(upstream / name) != expected:
            raise ValueError(f"upstream source changed: {name}")
    tasks, products = read_jsonl(dataset / "tasks.private.jsonl"), read_json(dataset / "products.json")
    ids = [t["task_id"] for t in tasks]
    if len(ids) != len(set(ids)) or ids != manifest["task_ids"]:
        raise ValueError("duplicate/missing/unknown task IDs")
    source_split = read_json(upstream / "data/sft_curriculum/manifest.json")
    train = {i for b in source_split["buckets"].values() for i in b["train_task_ids"]}
    held = {i for b in source_split["buckets"].values() for i in b["validation_task_ids"]}
    held |= {int(r["task_id"]) for r in read_jsonl(upstream / "data/evaluation/tasks.jsonl")}
    if any(s["source_task_id"] not in train or s["source_task_id"] in held for s in manifest["source_products"].values()):
        raise ValueError("prototype source split leakage")
    # Check copied facts against the actual catalog, not only a self-generated hash.
    import gzip, json
    with gzip.open(upstream / PRODUCT_PATH, "rt", encoding="utf-8") as handle:
        original = json.load(handle)
    for asin, source in manifest["source_products"].items():
        item = original[source["source_task_id"]]
        if item["tag"] != "train" or str(item["asin"]) != asin:
            raise ValueError("catalog source ID/tag mismatch")
        if digest_json(item) != source["source_product_sha256"] or project_product(item) != products[asin]:
            raise ValueError("product facts/price changed from original")
    grouped = defaultdict(dict)
    review = read_json(HERE / "selection_review.json")
    for task in tasks:
        if task["schema"] != SCHEMA or task["evidence_kind"] != EVIDENCE:
            raise ValueError("mixed task evidence")
        fingerprint = digest_json([task["public_request"], task["catalog_asins"]])
        if fingerprint != task["public_fingerprint"]:
            raise ValueError("public fingerprint differs")
        offers = [o for asin in task["catalog_asins"] for o in offers_for(products[asin])]
        actual = {offer_key(o) for o in offers if satisfies(o, task["private_constraints"])}
        if actual != set(task["acceptable_variant_keys"]):
            raise ValueError("incorrect acceptable variant set")
        request = task["public_request"]
        source_ids = [manifest["source_products"][asin]["source_task_id"] for asin in task["catalog_asins"]]
        if any(review["intent_by_task"][str(i)] != request["product_intent"] for i in source_ids):
            raise ValueError("mixed functional intents in one candidate store")
        if len(source_ids) > 1 and not any(set(source_ids) <= set(g) for g in review["comparison_groups"]):
            raise ValueError("unreviewed cross-product alternatives")
        for slot, value in request["known_preferences"].items():
            if task["private_constraints"]["preferences"].get(slot) != value:
                raise ValueError("public/private constraints disagree")
        grouped[task["base_id"]][task["condition"]] = task
    for conditions in grouped.values():
        for left, right in (("hidden_a", "hidden_b"), ("limited_a", "limited_b")):
            if conditions[left]["public_fingerprint"] != conditions[right]["public_fingerprint"]:
                raise ValueError("counterfactual pair has visible answer leakage")
        if set(conditions["hidden_a"]["acceptable_variant_keys"]) & set(conditions["hidden_b"]["acceptable_variant_keys"]):
            raise ValueError("hidden preference pair is not decision-discriminating")
    scopes = [tuple(sorted(rows["complete"]["catalog_asins"])) for rows in grouped.values()]
    if len(scopes) != len(set(scopes)):
        raise ValueError("duplicate base catalog scope")
    return manifest, tasks, products


def aggregate(tasks, results):
    """Frozen manifest denominators; missing/error episodes stay in every rate."""
    expected = {t["task_id"]: t for t in tasks}
    indexed = {}
    for row in results:
        key = row["policy"], row["task_id"]
        if row["policy"] not in POLICIES or row["task_id"] not in expected:
            raise ValueError("unknown result policy/task")
        if key in indexed:
            raise ValueError("duplicate result")
        if row["evidence_kind"] != EVIDENCE or row["schema"] != SCHEMA:
            raise ValueError("mixed synthetic/real evidence")
        task = expected[row["task_id"]]
        if row["base_id"] != task["base_id"] or row["condition"] != task["condition"]:
            raise ValueError("result task identity mismatch")
        indexed[key] = row
    summaries = []
    for policy in POLICIES:
        for condition in ["ALL"] + sorted({t["condition"] for t in tasks}):
            subset = [t for t in tasks if condition == "ALL" or t["condition"] == condition]
            rows = [indexed[(policy, t["task_id"])] for t in subset if (policy, t["task_id"]) in indexed]
            feasible_n = sum(bool(t["acceptable_variant_keys"]) for t in subset)
            infeasible_n = len(subset) - feasible_n
            good = [r for r in rows if r["status"] == "COMPLETED"]
            satisfied = sum(r["satisfied"] for r in good)
            stopped = sum(r["correct_stop"] for r in good)
            summaries.append({"policy": policy, "condition": condition, "episodes": len(subset),
                              "base_count": len({t["base_id"] for t in subset}),
                              "missing": len(subset) - len(rows), "errors": len(rows) - len(good),
                              "feasible": feasible_n, "infeasible": infeasible_n,
                              "satisfied": satisfied, "correct_stop": stopped,
                              "decision_success": sum(r["decision_success"] for r in good),
                              "decision_success_rate": sum(r["decision_success"] for r in good) / len(subset),
                              "satisfaction_rate_feasible": satisfied / feasible_n if feasible_n else None,
                              "correct_stop_rate_infeasible": stopped / infeasible_n if infeasible_n else None,
                              "false_stops": sum(r["false_stop"] for r in rows),
                              "constraint_violating_purchases": sum(r["constraint_violating_purchase"] for r in rows),
                              "questions": sum(r["question_count"] for r in rows),
                              "redundant_questions": sum(r["redundant_questions"] for r in rows),
                              "unassessed_questions": sum(r["unassessed_questions"] for r in rows),
                              "tool_calls": sum(r["tool_calls"] for r in rows),
                              # Cost means are observed-only with explicit coverage, never imputed zero for missing.
                              "cost_coverage": len(rows) / len(subset),
                              "mean_questions_observed": statistics.mean(r["question_count"] for r in rows) if rows else None,
                              "mean_calls_observed": statistics.mean(r["tool_calls"] for r in rows) if rows else None})
    return summaries


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_casebook(dataset, tasks, products, output):
    bases = read_json(Path(dataset) / "bases.json")
    lines = ["# Ask-or-Act CPU 任务审阅册", "", "合成需求 + 原商品事实。答案只供审计，不进入规则输入。不是原任务复现或模型评测。", ""]
    by_base = defaultdict(list)
    for task in tasks:
        by_base[task["base_id"]].append(task)
    for base in bases:
        lines += [f"## 基础任务 {base['base_id']}", "", f"来源训练 task_id：{base['source_task_ids']}；类别：{base['category']}",
                  f"原始需求（仅用于溯源）：{base['original_request']}",
                  f"新需求对比轴：{base['focus_axis']}；偏好 A：{base['answer_a']}；偏好 B：{base['answer_b']}", ""]
        for asin in by_base[base["base_id"]][0]["catalog_asins"]:
            p = products[asin]
            lines += [f"- 商品 {asin}：{p['title']}", f"  原始规格：{canonical_json(p['customization_options'])}"]
        lines += ["", "| 条件 | 硬预算 | 可接受完整变体数 | 可接受商品数 |", "|---|---:|---:|---:|"]
        for t in by_base[base["base_id"]]:
            import json
            asins = {json.loads(v)[0] for v in t["acceptable_variant_keys"]}
            lines.append(f"| {t['condition']} | {t['public_request']['budget']} | {len(t['acceptable_variant_keys'])} | {len(asins)} |")
        lines += ["", "配对公开请求：", "", "```json", canonical_json(by_base[base["base_id"]][2]["public_request"]), "```", ""]
    (output / "cases.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(output, manifest, summaries, records, elapsed):
    overall = [s for s in summaries if s["condition"] == "ALL"]
    lines = ["# Ask-or-Act：本地 CPU 可行性结果", "",
             "状态：CPU_PROTOCOL_EXECUTED。全部为合成需求的规则运行；真实模型、SFT、GRPO、GPU、Final-200 均 NOT_RUN。", "",
             f"基础 task_id {manifest['base_count']} 个，派生 episode {manifest['episode_count']} 个，四条规则共 {len(records)} 次运行。",
             f"商品事实来自 {len(manifest['source_products'])} 个原训练商品。七个条件共享基础商品；episode 不能当作独立样本。",
             f"本地规则运行与产物写出前耗时 {elapsed:.3f} 秒，不能外推模型吞吐或 AutoDL 费用。", "",
             "| 规则 | 有解满足 | 无解正确终止 | 总决策正确 | 违规购买 | 提问数 | 平均总调用 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in overall:
        lines.append(f"| {r['policy']} | {r['satisfied']}/{r['feasible']} | {r['correct_stop']}/{r['infeasible']} | "
                     f"{r['decision_success']}/{r['episodes']} | {r['constraint_violating_purchases']} | {r['questions']} | {r['mean_calls_observed']:.2f} |")
    lines += ["", "## 分条件结果", "", "| 条件 | Never | Always | Slot | Context |", "|---|---:|---:|---:|---:|"]
    for condition in sorted({s["condition"] for s in summaries} - {"ALL"}):
        rs = [next(s for s in summaries if s["condition"] == condition and s["policy"] == p) for p in POLICIES]
        lines.append("| " + condition + " | " + " | ".join(f"{s['decision_success']}/{s['episodes']}" for s in rs) + " |")
    context = next(r for r in overall if r["policy"] == "Rule-Context")
    lines += ["", "## 判读", "",
              ("上下文规则在这批任务上已经全对，当前没有显示出需要 SFT/GRPO 才能弥补的决策缺口。"
               if context["decision_success"] == context["episodes"] else
               "上下文规则存在失败；必须先逐条排除实现、信息与任务设计问题，不能据此直接安排训练。"),
              "该原型检验的是有限候选和结构化偏好菜单下的决策语义；自然语言理解、用户噪声、全量检索及跨场景泛化不在本次结论内。",
              "这些结果不支持立即开 GPU 做训练，也不证明真实开放场景只靠规则就足够。", "",
              "## 公平性与边界", "",
              "- 四条规则共享同一搜索、完整规格核验、价格筛选、最低价选择、工具预算128与提问预算4。Never 也会完整核验，不是随便买第一项。",
              "- Always 逐槽复核，包括已知偏好；Slot 只询问未说明的槽位；Context 先收集候选与价格，仅在没有对所有可能回答都正确的终态动作时询问。",
              "- Policy 只接收公开结构化请求和工具返回。隐藏偏好只用于脚本用户回答及运行后的判分。结构化约束可用，不是自然语言解析基准。",
              "- search/price/observation/tool映射复用原实现；新增的是隔离的封闭候选店会话与 ask_user 协议，不声称已经集成原HTTP服务或AgentLoop。",
              "- 使用完整预设需求判分，允许多个商品/规格；已知无解与提问后无解分别报告。有解误终止、违规购买也计入。",
              "- 无效提问只判已知/重复或当前观测足以稳妥决策的情形。尚未看全候选时不使用隐藏信息强行判无效，另记unassessed。",
              "- 全部源task来自SFT train，额外排除原商品tag=eval；不读取Final内容做选题，只用ID隔离及文件哈希。",
              "- v1自动筛选曾纳入须知/押金/配件混合选项；v2暴露宽泛类目不能保证跨商品功能相同，均已隔离。接受的是v3：审阅24个基础来源，只在明确的胶带/袖套功能组内跨商品比较。不是随机代表性样本，修订前后分数不作为方法提升。",
              "- 新需求与预算为显式合成；不宣称继承原始需求全部功能约束。商品属性、完整规格与可核验价格保持原数据值。",
              "- 正确终止只在本协议声明的封闭候选店内成立，不宣称整个电商库存无解。",
              "- 未运行Judge；未形成新算法效果或简历中的训练提升。", "",
              "## 产物", "", "- summary.json / summary.csv：固定分母与分条件统计。",
              "- per_task.jsonl / per_task.csv：每个策略、每个episode的结果。",
              "- traces/*.jsonl：每步工具参数与可见返回；不含私有判分答案。",
              "- cases.md：源商品、原需求、改写规则、私有合格集合数量，供人工复核。",
              "- run.json：源码/数据/配置哈希、运行状态及真实模型验证边界。"]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def execute(dataset, output):
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"refuse to overwrite run: {output}")
    manifest, tasks, products = validate_dataset(dataset)
    output.mkdir(parents=True)
    (output / "traces").mkdir()
    record = {"schema": SCHEMA, "evidence_kind": EVIDENCE, "status": "RUNNING", "run_id": output.name,
              "dataset_sha256": file_hash(dataset / "manifest.json"), "dataset": str(dataset),
              "command": sys.argv, "python": sys.version, "platform": platform.platform(),
              "code_sha256": {p.name: file_hash(p) for p in sorted(HERE.glob("*.py"))},
              "seed": manifest["seed"], "policy_names": list(POLICIES), "max_calls": 128, "max_questions": 4,
              "actual_model": "NOT_RUN", "GPU": "NOT_RUN", "SFT": "NOT_RUN", "GRPO": "NOT_RUN", "Final-200": "NOT_RUN"}
    write_json(output / "run.json", record)
    results = []
    started = time.perf_counter()
    searcher = None
    try:
        index = output / "catalog.sqlite3"
        build_index(products.values(), index, product_data_sha256=file_hash(dataset / "products.json"))
        searcher = MultiFieldBM25Searcher(index, expected_product_sha256=file_hash(dataset / "products.json"))
        for policy in POLICIES:
            with (output / "traces" / f"{policy}.jsonl").open("w", encoding="utf-8") as trace_file:
                for task in tasks:
                    episode = Episode(task, products, searcher)
                    error = None
                    try:
                        run_policy(policy, episode.public_request(), episode.call)
                        if episode.terminal is None:
                            raise RuntimeError("policy did not terminate")
                    except Exception:
                        error = traceback.format_exc()
                    row = episode.evaluate(policy, error=error)
                    results.append(row)
                    trace_file.write(canonical_json({"task_id": task["task_id"], "policy": policy,
                                                     "evidence_kind": EVIDENCE, "trace": episode.trace}) + "\n")
        summaries = aggregate(tasks, results)
        write_jsonl(output / "per_task.jsonl", results)
        flat = [{k: v for k, v in r.items() if k not in {"terminal", "question_assessments", "error"}} for r in results]
        write_csv(output / "per_task.csv", flat)
        write_json(output / "summary.json", {"schema": SCHEMA, "evidence_kind": EVIDENCE, "summaries": summaries,
                                             "judge": None, "independent_unit_warning": "24 base IDs with shared catalog products; 168 episodes are not independent"})
        write_csv(output / "summary.csv", summaries)
        make_casebook(dataset, tasks, products, output)
        elapsed = time.perf_counter() - started
        write_report(output, manifest, summaries, results, elapsed)
        # Verify source artifacts once more after all execution; no runtime modified the input.
        for name, expected in {**manifest["input_sha256"], **manifest["binding_sha256"]}.items():
            if file_hash(UPSTREAM / name) != expected:
                raise ValueError(f"source changed during run: {name}")
        record.update(status="FAILED" if any(r["status"] == "ERROR" for r in results) else "SUCCEEDED",
                      elapsed_seconds=elapsed, episodes=len(results), errors=sum(r["status"] == "ERROR" for r in results),
                      input_hashes_unchanged=True)
    except BaseException:
        record.update(status="CANCELLED" if isinstance(sys.exc_info()[1], KeyboardInterrupt) else "FAILED", error=traceback.format_exc())
        raise
    finally:
        if searcher is not None:
            searcher.close()
        record["artifact_sha256"] = {str(p.relative_to(output)): file_hash(p) for p in output.rglob("*") if p.is_file() and p.name != "run.json"}
        write_json(output / "run.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--count", type=int, default=24)
    build.add_argument("--seed", type=int, default=20261028)
    check = sub.add_parser("validate")
    check.add_argument("--dataset", type=Path, default=HERE / "data/prototype_v3")
    run = sub.add_parser("run")
    run.add_argument("--dataset", type=Path, default=HERE / "data/prototype_v3")
    run.add_argument("--output", type=Path)
    args = parser.parse_args()
    with offline_only():
        if args.command == "build":
            m = build_dataset(args.output, count=args.count, seed=args.seed)
            print(canonical_json({"base_count": m["base_count"], "episodes": m["episode_count"], "status": m["status"]}))
        elif args.command == "validate":
            m, tasks, products = validate_dataset(args.dataset)
            print(canonical_json({"status": "CPU_DATA_VALIDATED", "base_count": m["base_count"], "episodes": len(tasks), "products": len(products)}))
        else:
            output = args.output or HERE / "outputs" / ("cpu-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
            result = execute(args.dataset, output)
            print(canonical_json({"status": result["status"], "episodes": result["episodes"], "errors": result["errors"], "output": str(output)}))
            return 0 if result["status"] == "SUCCEEDED" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
