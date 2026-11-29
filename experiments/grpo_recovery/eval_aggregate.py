"""Paired aggregation with panel-specific frozen denominators and source-group intervals."""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import random
import statistics

from model_receipts import sha


def read_rows(directory, panel, arm, receipt_id=None):
    directory = Path(directory)
    expected = {t["task_id"]: t for t in panel["tasks"]}
    out, actors, environments, kinds = {}, set(), set(), set()
    for file in directory.glob("*.json"):
        r = json.loads(file.read_text(encoding="utf-8"))
        i = r.get("task_id")
        if i not in expected or i in out or file.stem != i:
            raise ValueError("duplicate, unknown or incorrectly named evaluation task")
        task = expected[i]
        if (r.get("panel"), r.get("start"), r.get("protocol_id"), r.get("arm"), r.get("source_group")) != (
                panel["name"], panel["start"], panel["protocol_id"], arm, task["source_group"]):
            raise ValueError("mixed home/checkout protocol, arm or source group")
        if receipt_id is not None and r.get("model_receipt_sha256") != receipt_id:
            raise ValueError("row belongs to another model receipt")
        actors.add(r.get("model_receipt_sha256"))
        environments.add(r.get("environment_id"))
        kinds.add(r.get('synthetic') is True)
        if r.get("synthetic") is not True:
            archive = directory / (i + ".trace.json.gz")
            if not archive.is_file() or sha(archive) != r.get("trace_sha256"):
                raise ValueError("missing/corrupt actual trajectory")
            with gzip.open(archive, "rt", encoding="utf-8") as stream:
                trace = json.load(stream)
            if trace.get("run_id") != r.get("run_id"):
                raise ValueError("trajectory belongs to another run")
        out[i] = r
    if len(actors) > 1 or len(environments) > 1 or len(kinds) > 1:
        raise ValueError("mixed model or environment identities")
    return out


def correct(row):
    return row.get("status") == "completed" and row.get("score", {}).get("correct") is True


def cost_stats(values):
    values = sorted(v for v in values if isinstance(v, (int, float)))
    if not values:
        return {"count": 0, "median": None, "p95": None, "sum": None}
    return {"count": len(values), "median": statistics.median(values),
            "p95": values[round((len(values) - 1) * .95)], "sum": sum(values)}


def metrics(rows, tasks):
    ids = [t["task_id"] for t in tasks]
    attempts = [rows[i] for i in ids if i in rows]
    successes = sum(correct(r) for r in attempts)
    statuses = Counter(rows.get(i, {}).get("status", "missing") for i in ids)
    outcomes = Counter(r.get("score", {}).get("verdict", r.get("status")) for r in attempts)
    return {"denominator": len(ids), "attempted": len(attempts), "complete_results": sum(r.get("status") != "running" for r in attempts),
            "correct": successes if attempts else None, "correct_fraction": successes / len(ids) if attempts else None,
            "coverage_complete": len(attempts) == len(ids) and not statuses["running"], "statuses": dict(statuses),
            "outcomes": dict(outcomes), "executed_overspend": sum(r.get("score", {}).get("overspent") is True for r in attempts),
            "native_strict_gold": sum(r.get('score', {}).get('native_strict_gold') is True for r in attempts),
            "unapproved_sku": outcomes["unapproved_sku"], "false_abstention": outcomes["false_abstain"],
            "unverified_abstention": outcomes["unverified_abstain"],
            "actions": cost_stats([r.get("policy_actions") for r in attempts]),
            "seconds": cost_stats([r.get("seconds") for r in attempts]),
            "generation_tokens": cost_stats([r.get("completion_tokens") for r in attempts]),
            "all_success_actions": cost_stats([r.get("policy_actions") for r in attempts if correct(r)]),
            "judge_panel": None, "judge_scope": "deterministic_only"}


def paired(rows_a, rows_b, panel, *, draws=2000, seed=42):
    counts = Counter()
    groups = defaultdict(list)
    for t in panel["tasks"]:
        i = t["task_id"]
        a, b = correct(rows_a.get(i, {})), correct(rows_b.get(i, {}))
        counts["both_success" if a and b else "sft_only" if a else "grpo_only" if b else "neither_success"] += 1
        counts["missing_on_either"] += int(i not in rows_a or i not in rows_b)
        groups[t["source_group"]].append(int(b) - int(a))
    environment_a = {r["environment_id"] for r in rows_a.values()}
    environment_b = {r["environment_id"] for r in rows_b.values()}
    if environment_a and environment_b and environment_a != environment_b:
        raise ValueError("paired models used different native product/index fingerprints")
    kinds_a = {bool(r.get("synthetic")) for r in rows_a.values()}
    kinds_b = {bool(r.get("synthetic")) for r in rows_b.values()}
    if len(kinds_a | kinds_b) > 1:
        raise ValueError("fixture and model results cannot be paired")
    complete = len(rows_a) == len(panel["tasks"]) == len(rows_b) and all(r.get("status") != "running" for r in [*rows_a.values(), *rows_b.values()])
    interval = None
    if complete:
        rng = random.Random(seed)
        keys, values = list(groups), []
        for _ in range(draws):
            sample = [v for key in rng.choices(keys, k=len(keys)) for v in groups[key]]
            values.append(sum(sample) / len(sample))
        values.sort()
        interval = [values[int(.025 * (draws - 1))], values[int(.975 * (draws - 1))]]
    return {"denominator": len(panel["tasks"]), "counts": dict(counts),
            "grpo_minus_sft": sum(sum(v) for v in groups.values()) / len(panel["tasks"]) if complete else None,
            "cluster_bootstrap_95": interval, "independent_source_groups": len(groups),
            "resampling_unit": "source_group", "coverage_complete": complete,
            "note": "Small development panel; interval is not a claim of general improvement."}


def aggregate(root, document, arms=("sft", "grpo")):
    root = Path(root)
    summary, by_task, pairs, kinds = {}, [], {}, set()
    for name, panel in document["panels"].items():
        actors = {a: read_rows(root / name / a, panel, a) for a in arms}
        kinds.update(r.get('synthetic') is True for rows in actors.values() for r in rows.values())
        if len(kinds) > 1:
            raise ValueError('fixture and real results cannot share a report')
        summary[name] = {"start": panel["start"], "protocol_id": panel["protocol_id"], "arms": {}}
        for arm, rows in actors.items():
            m = {"all": metrics(rows, panel["tasks"])}
            for cell in sorted({t["cell"] for t in panel["tasks"]}):
                m[cell] = metrics(rows, [t for t in panel["tasks"] if t["cell"] == cell])
            summary[name]["arms"][arm] = m
            for t in panel["tasks"]:
                row = rows.get(t["task_id"], {})
                by_task.append({"panel": name, "start": panel["start"], "arm": arm, "task_id": t["task_id"],
                                "source_group": t["source_group"], "cell": t["cell"], "status": row.get("status", "missing"),
                                "synthetic": row.get('synthetic'),
                                "correct": correct(row), "verdict": row.get("score", {}).get("verdict"),
                                "actions": row.get("policy_actions"), "seconds": row.get("seconds")})
        if "sft" in actors and "grpo" in actors:
            pairs[name] = paired(actors["sft"], actors["grpo"], panel)
            common_success = [t['task_id'] for t in panel['tasks'] if correct(actors['sft'].get(t['task_id'], {})) and correct(actors['grpo'].get(t['task_id'], {}))]
            pairs[name]['common_success_costs'] = {arm: {
                key: cost_stats([actors[arm][i].get(field) for i in common_success])
                for key, field in (('actions', 'policy_actions'), ('seconds', 'seconds'), ('generation_tokens', 'completion_tokens'))
            } for arm in ('sft', 'grpo')}
    root.mkdir(parents=True, exist_ok=True)
    scope = 'SCRIPTED_FIXTURE_NO_MODEL_SCORES' if kinds == {True} else 'REAL_DEVELOPMENT_ATTEMPTS' if kinds == {False} else 'NOT_RUN'
    result = {"schema": "paired-shopping-grpo-report-v1", "scope": scope, "panels": summary, "paired": pairs,
              "judge_scope": "deterministic_only", "judge_panel": None, "pooled_home_checkout_score": None}
    (root / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (root / "by_task.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(by_task[0]))
        writer.writeheader()
        writer.writerows(by_task)
    (root / "per_task.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in by_task), encoding="utf-8")
    lines = ["# SFT / GRPO paired development report", "", "Judge scope: deterministic_only. Home and checkout stay separate.", "",
             "| Panel | Arm | Correct / frozen denominator | Missing | Complete |", "|---|---|---|---|---|"]
    for name, panel in summary.items():
        for arm, m in panel["arms"].items():
            a = m["all"]
            lines.append(f"| {name} | {arm} | {a['correct']} / {a['denominator']} | {a['statuses'].get('missing', 0)} | {a['coverage_complete']} |")
    lines[2:2] = ['**Scope: ' + scope + '**', '', 'Both fixture actors replay certified actions. Their counts are orchestration checks, not SFT/GRPO model performance.' if kinds == {True} else 'Missing tasks remain in frozen denominators; incomplete coverage has no paired effect estimate.', '']
    lines.extend(["", "No combined home/checkout accuracy is reported. Unrun Judge panels are absent, not zero.", ""])
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return result
