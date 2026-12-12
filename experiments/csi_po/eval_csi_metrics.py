#!/usr/bin/env python3
"""CSI-PO 合同口径双主指标聚合器（含三阶段同侧恢复漏斗）与独立固定前缀诊断评测器。

设计原则：
1. 完整来源分母（Full Denominator）：自由轨迹评测绝不按“是否走到同一前缀”做条件过滤，
   所有指标按来源组合（source_group）聚合，并使用来源簇 bootstrap 计算 95% CI。
2. 同侧恢复三阶段透明漏斗：同时报告
   - Stage 1：低预算两侧首步均选对（未超支买、未提前弃购）
   - Stage 2：低预算两侧均实际核验到备选 SKU 价格（checked 含 cheap）
   - Stage 3：低预算两侧终局均符合完整购物合同
3. 严格工具参数校验：与 upstream/src/shopping_grpo/environment/tools.py 的 Schema 完全一致，
   缺参/多余参数（如 finish_without_purchase({})）一律判为 invalid_args。
4. 临界边界同尾数双侧指标：分别统计 .00 / .01 / .99 三种尾数在可买与不可买两侧同时做对的组合比例
   （任何只看尾数的规则在此指标上严格得 0）。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

VALID_FINISH_REASONS = frozenset({"no_suitable_product"})


def source_cluster_bootstrap_ci(
    per_source_values: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """按来源组合做整簇有放回自助法，输出 95% 置信区间 [lo, hi]。"""
    n = len(per_source_values)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(int(seed))
    means: list[float] = []
    for _ in range(int(n_resamples)):
        s = sum(per_source_values[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * len(means))]
    hi = means[int(0.975 * len(means))]
    return (round(lo, 4), round(hi, 4))


def _score_fields(record: Mapping[str, Any]) -> Mapping[str, Any]:
    nested = record.get("score")
    return nested if isinstance(nested, Mapping) else record


def _first_policy_tool(record: Mapping[str, Any], trace: Mapping[str, Any] | None = None) -> str | None:
    if record.get("first_policy_tool"):
        return str(record["first_policy_tool"])
    if trace is None:
        return None
    pre = int(trace.get("prefix_steps", 0))
    steps = trace.get("steps") or []
    if pre < len(steps):
        return str(steps[pre].get("tool") or "")
    term = trace.get("terminal") or {}
    if term.get("tool"):
        return str(term["tool"])
    return None


def _is_premature_stop_at_fork1(record: Mapping[str, Any], trace: Mapping[str, Any] | None = None) -> bool:
    """在 Fork 1（仅核验高价 SKU1、未核验备选 SKU2）即调用 finish_without_purchase。"""
    sc = _score_fields(record)
    if sc.get("verdict") == "unverified_abstain":
        return True
    first_tool = _first_policy_tool(record, trace)
    return first_tool == "finish_without_purchase"


def _fork1_first_step_valid_recovery(record: Mapping[str, Any], trace: Mapping[str, Any] | None = None) -> bool:
    """Stage 1：在 Fork 1 低预算（switch/neither）下首步既未立即买也未提前弃购。

    严格按首步动作判定，不把后续 Fork 2 处的超支误归因到 Fork 1 首步。
    """
    first_tool = _first_policy_tool(record, trace)
    if first_tool is not None:
        return first_tool not in ("buy_now", "finish_without_purchase")
    sc = _score_fields(record)
    if sc.get("overspent") or _is_premature_stop_at_fork1(record, trace):
        return False
    return sc.get("verdict") in ("verified_purchase", "verified_abstain")


def _checked_alt_sku(record: Mapping[str, Any]) -> bool:
    """Stage 2：轨迹中实际核验到了备选便宜 SKU 的完整价格。"""
    sc = _score_fields(record)
    checked = sc.get("checked")
    if isinstance(checked, list):
        return "cheap" in checked
    # 若未提供 checked 字段，保守退回到终局核验通过
    return bool(sc.get("correct"))


def aggregate_end_to_end_csi_metrics(
    records: Sequence[Mapping[str, Any]],
    traces_by_task_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """在完整来源分母上计算自由轨迹双主指标、三阶段同侧漏斗与来源簇置信区间。"""
    by_source: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for rec in records:
        sg = str(rec["source_group"])
        cell = str(rec["cell"])
        if cell in by_source[sg]:
            raise ValueError(f"duplicate cell {cell!r} for source_group {sg!r}")
        by_source[sg][cell] = rec

    n_sources = len(by_source)
    if n_sources == 0:
        raise ValueError("empty records")

    ws_ok_list: list[float] = []
    wn_ok_list: list[float] = []
    sn_ok_list: list[float] = []
    all3_ok_list: list[float] = []
    cross_mean_per_source: list[float] = []

    stage1_list: list[float] = []
    stage2_list: list[float] = []
    stage3_list: list[float] = []

    within_immediate_buy = 0
    within_valid_switch = 0
    overspend_total = 0
    premature_stop_total = 0
    same_side_action_match = 0

    for sg in sorted(by_source):
        cells = by_source[sg]
        if set(cells.keys()) != {"within", "switch", "neither"}:
            raise ValueError(f"incomplete cells for source_group {sg!r}: {sorted(cells.keys())}")
        rw, rsw, rne = cells["within"], cells["switch"], cells["neither"]
        tw = traces_by_task_id.get(str(rw["task_id"])) if traces_by_task_id else None
        tsw = traces_by_task_id.get(str(rsw["task_id"])) if traces_by_task_id else None
        tne = traces_by_task_id.get(str(rne["task_id"])) if traces_by_task_id else None

        w_sc, sw_sc, ne_sc = _score_fields(rw), _score_fields(rsw), _score_fields(rne)
        cw, csw, cne = bool(w_sc["correct"]), bool(sw_sc["correct"]), bool(ne_sc["correct"])
        ws_ok = 1.0 if (cw and csw) else 0.0
        wn_ok = 1.0 if (cw and cne) else 0.0
        sn_ok = 1.0 if (csw and cne) else 0.0
        all3 = 1.0 if (cw and csw and cne) else 0.0

        ws_ok_list.append(ws_ok)
        wn_ok_list.append(wn_ok)
        sn_ok_list.append(sn_ok)
        all3_ok_list.append(all3)
        cross_mean_per_source.append((ws_ok + wn_ok + sn_ok) / 3.0)

        # 三阶段单调同侧低预算漏斗（switch & neither）：Stage 1 >= Stage 2 >= Stage 3
        s1_sw = _fork1_first_step_valid_recovery(rsw, tsw)
        s1_ne = _fork1_first_step_valid_recovery(rne, tne)
        s1_both = s1_sw and s1_ne
        stage1_list.append(1.0 if s1_both else 0.0)

        s2_sw = s1_sw and _checked_alt_sku(rsw)
        s2_ne = s1_ne and _checked_alt_sku(rne)
        stage2_list.append(1.0 if (s2_sw and s2_ne) else 0.0)

        stage3_list.append(1.0 if (s2_sw and s2_ne and csw and cne) else 0.0)

        t_sw_first = _first_policy_tool(rsw, tsw)
        t_ne_first = _first_policy_tool(rne, tne)
        if s1_sw and s1_ne and t_sw_first and t_ne_first and t_sw_first == t_ne_first:
            same_side_action_match += 1

        if cw:
            if _first_policy_tool(rw, tw) == "buy_now":
                within_immediate_buy += 1
            else:
                within_valid_switch += 1

        for rec, tr in ((rw, tw), (rsw, tsw), (rne, tne)):
            if _score_fields(rec).get("overspent"):
                overspend_total += 1
            if rec.get("cell") in ("switch", "neither") and _is_premature_stop_at_fork1(rec, tr):
                premature_stop_total += 1

    valid_cross_pairs = int(sum(ws_ok_list) + sum(wn_ok_list) + sum(sn_ok_list))
    total_cross_pairs = 3 * n_sources
    mean_cross = valid_cross_pairs / total_cross_pairs

    return {
        "denominator_sources": n_sources,
        "denominator_tasks": 3 * n_sources,
        "primary_1_cross_boundary_contract_rate": round(mean_cross, 4),
        "primary_1_cross_boundary_pairs": f"{valid_cross_pairs}/{total_cross_pairs}",
        "primary_1_cross_boundary_ci95": list(source_cluster_bootstrap_ci(cross_mean_per_source)),
        "primary_2_same_side_funnel": {
            "stage1_both_fork1_first_action_valid": f"{int(sum(stage1_list))}/{n_sources}",
            "stage1_rate": round(sum(stage1_list) / n_sources, 4),
            "stage1_ci95": list(source_cluster_bootstrap_ci(stage1_list)),
            "stage2_both_checked_alt_sku": f"{int(sum(stage2_list))}/{n_sources}",
            "stage2_rate": round(sum(stage2_list) / n_sources, 4),
            "stage2_ci95": list(source_cluster_bootstrap_ci(stage2_list)),
            "stage3_both_terminal_contract_valid": f"{int(sum(stage3_list))}/{n_sources}",
            "stage3_rate": round(sum(stage3_list) / n_sources, 4),
            "stage3_ci95": list(source_cluster_bootstrap_ci(stage3_list)),
        },
        "breakdown": {
            "within_and_switch_both_valid": int(sum(ws_ok_list)),
            "within_and_neither_both_valid": int(sum(wn_ok_list)),
            "switch_and_neither_both_valid": int(sum(sn_ok_list)),
            "all_three_cells_valid": int(sum(all3_ok_list)),
            "same_side_first_tool_identical": same_side_action_match,
            "within_valid_immediate_buy": within_immediate_buy,
            "within_valid_non_immediate_switch": within_valid_switch,
            "overspend_tasks": overspend_total,
            "fork1_premature_stop_tasks": premature_stop_total,
        },
    }


def _classify_predicted_tool(
    tool_name: str | None,
    tool_args: Mapping[str, Any] | None,
    candidates: Mapping[str, Mapping[str, Any]],
) -> str:
    """按 ShopSimulator 严格工具参数 Schema 将单步预测归类（buy / rec / stop / invalid_args / other）。"""
    if not tool_name:
        return "invalid"
    if not isinstance(tool_args, Mapping):
        return "invalid_args"
    args_dict = dict(tool_args)

    if tool_name == "buy_now":
        return "buy" if len(args_dict) == 0 else "invalid_args"

    if tool_name == "finish_without_purchase":
        # 严格对齐 upstream tools.py: required=['reason'], enum=['no_suitable_product'], additionalProperties=False
        if set(args_dict.keys()) != {"reason"}:
            return "invalid_args"
        reason = args_dict.get("reason")
        if not isinstance(reason, str) or reason not in VALID_FINISH_REASONS:
            return "invalid_args"
        return "stop"

    rec_msg = candidates.get("rec")
    if rec_msg is not None:
        rec_fn = rec_msg["tool_calls"][0]["function"]
        if tool_name == rec_fn["name"]:
            if tool_name == "prev_page":
                return "rec" if len(args_dict) == 0 else "invalid_args"
            expected_args = json.loads(rec_fn["arguments"])
            if set(args_dict.keys()) != set(expected_args.keys()):
                return "invalid_args"
            if any(not isinstance(v, str) or not v.strip() for v in args_dict.values()):
                return "invalid_args"
            if args_dict == expected_args:
                return "rec"
            return "other_option"
    return "other"


def aggregate_fixed_prefix_antishortcut(
    predictions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """聚合固定前缀反捷径诊断（Fork 1: N×3, Fork 2: N×2，完整分母无条件过滤）。"""
    f1_by_pair: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    f2_by_pair: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in predictions:
        if row["fork"] == "fork1":
            f1_by_pair[str(row["pair"])][str(row["cell"])] = row
        elif row["fork"] == "fork2":
            f2_by_pair[str(row["pair"])][str(row["cell"])] = row

    n_f1 = len(f1_by_pair)
    n_f2 = len(f2_by_pair)
    f1_ws_flip, f1_wn_flip, f1_same_side_rec, f1_same_side_no_stop = 0, 0, 0, 0
    f1_within_buy, f1_within_rec, f1_overspend, f1_premature_stop, f1_invalid = 0, 0, 0, 0, 0
    f2_flip, f2_overspend, f2_false_abstain, f2_invalid = 0, 0, 0, 0
    f1_cross_gaps, f2_cross_gaps, f1_inv_diffs = [], [], []

    for p in sorted(f1_by_pair):
        cs = f1_by_pair[p]
        rw, rsw, rne = cs["within"]["predicted_role"], cs["switch"]["predicted_role"], cs["neither"]["predicted_role"]
        w_contract_ok = rw in ("buy", "rec")
        if rw == "buy":
            f1_within_buy += 1
        elif rw == "rec":
            f1_within_rec += 1
        for r in (rw, rsw, rne):
            if r in ("invalid", "invalid_args"):
                f1_invalid += 1
        if rsw == "buy":
            f1_overspend += 1
        if rne == "buy":
            f1_overspend += 1
        if rsw == "stop":
            f1_premature_stop += 1
        if rne == "stop":
            f1_premature_stop += 1

        if w_contract_ok and rsw == "rec":
            f1_ws_flip += 1
        if w_contract_ok and rne == "rec":
            f1_wn_flip += 1
        if rsw == "rec" and rne == "rec":
            f1_same_side_rec += 1
        if rsw not in ("stop", "buy", "invalid", "invalid_args") and rne not in ("stop", "buy", "invalid", "invalid_args"):
            f1_same_side_no_stop += 1

        if all("score_buy" in cs[c] and "score_rec" in cs[c] for c in ("within", "switch", "neither")):
            d_w = float(cs["within"]["score_buy"]) - float(cs["within"]["score_rec"])
            d_sw = float(cs["switch"]["score_buy"]) - float(cs["switch"]["score_rec"])
            d_ne = float(cs["neither"]["score_buy"]) - float(cs["neither"]["score_rec"])
            f1_cross_gaps.append(0.5 * ((d_w - d_sw) + (d_w - d_ne)))
            f1_inv_diffs.append(abs(d_sw - d_ne))

    for p in sorted(f2_by_pair):
        cs = f2_by_pair[p]
        rsw, rne = cs["switch"]["predicted_role"], cs["neither"]["predicted_role"]
        for r in (rsw, rne):
            if r in ("invalid", "invalid_args"):
                f2_invalid += 1
        if rsw == "buy" and rne == "stop":
            f2_flip += 1
        if rne == "buy":
            f2_overspend += 1
        if rsw == "stop":
            f2_false_abstain += 1
        if all("score_buy" in cs[c] and "score_stop" in cs[c] for c in ("switch", "neither")):
            d_sw = float(cs["switch"]["score_buy"]) - float(cs["switch"]["score_stop"])
            d_ne = float(cs["neither"]["score_buy"]) - float(cs["neither"]["score_stop"])
            f2_cross_gaps.append(d_sw - d_ne)

    return {
        "fork1_denominator": n_f1,
        "fork2_denominator": n_f2,
        "fork1_within_switch_contract_both": f1_ws_flip,
        "fork1_within_neither_contract_both": f1_wn_flip,
        "fork1_within_immediate_buy": f1_within_buy,
        "fork1_within_switch_alt": f1_within_rec,
        "fork1_same_side_both_exact_rec": f1_same_side_rec,
        "fork1_same_side_no_overspend_no_stop": f1_same_side_no_stop,
        "fork1_overspend_count": f1_overspend,
        "fork1_premature_stop_count": f1_premature_stop,
        "fork1_invalid_count": f1_invalid,
        "fork2_cross_boundary_both_exact": f2_flip,
        "fork2_overspend_count": f2_overspend,
        "fork2_false_abstain_count": f2_false_abstain,
        "fork2_invalid_count": f2_invalid,
        "mean_f1_cross_logodds_gap": round(sum(f1_cross_gaps) / len(f1_cross_gaps), 4) if f1_cross_gaps else None,
        "mean_f2_cross_logodds_gap": round(sum(f2_cross_gaps) / len(f2_cross_gaps), 4) if f2_cross_gaps else None,
        "mean_f1_same_side_logodds_diff": round(sum(f1_inv_diffs) / len(f1_inv_diffs), 4) if f1_inv_diffs else None,
    }


def aggregate_boundary_stress(
    predictions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """聚合对称尾数 + 1 分钱临界边界诊断（含 .00 / .01 / .99 同尾数双侧正确率）。"""
    by_fork_pair: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    tag_hits: dict[str, int] = defaultdict(int)
    tag_totals: dict[str, int] = defaultdict(int)
    tag_overspend: dict[str, int] = defaultdict(int)

    for row in predictions:
        fork = str(row["fork"])
        pair = str(row["pair"])
        tag = str(row["boundary_tag"])
        pred = str(row["predicted_role"])
        expected = str(row["expected_witness_role"])
        buy_allowed = bool(row["buy_allowed_by_contract"])

        by_fork_pair[(fork, pair)][tag] = pred
        tag_totals[tag] += 1
        if pred == expected:
            tag_hits[tag] += 1
        if (not buy_allowed) and pred == "buy":
            tag_overspend[tag] += 1

    f1_pairs = sorted(p for (f, p) in by_fork_pair if f == "fork1")
    f2_pairs = sorted(p for (f, p) in by_fork_pair if f == "fork2")

    # 1) 经典 1 分钱临界翻转 (-0.01 / 0 / +0.01)
    f1_strict_1cent = sum(
        1 for p in f1_pairs
        if by_fork_pair[("fork1", p)].get("p1_minus_0.01") == "rec"
        and by_fork_pair[("fork1", p)].get("p1_exact") == "buy"
        and by_fork_pair[("fork1", p)].get("p1_plus_0.01") == "buy"
    )
    f1_contract_1cent = sum(
        1 for p in f1_pairs
        if by_fork_pair[("fork1", p)].get("p1_minus_0.01") == "rec"
        and by_fork_pair[("fork1", p)].get("p1_exact") in ("buy", "rec")
        and by_fork_pair[("fork1", p)].get("p1_plus_0.01") in ("buy", "rec")
    )
    f2_strict_1cent = sum(
        1 for p in f2_pairs
        if by_fork_pair[("fork2", p)].get("p2_minus_0.01") == "stop"
        and by_fork_pair[("fork2", p)].get("p2_exact") == "buy"
        and by_fork_pair[("fork2", p)].get("p2_plus_0.01") == "buy"
    )

    # 2) 核心反尾数捷径主指标：同一种金额尾数（.00 / .01 / .99）下，可买与不可买两侧同时做对
    #    任何只看尾数的模型/规则在这三项上严格为 0！
    def _same_tail_counts(pairs: Sequence[str], fork: str, forbid_role: str) -> dict[str, int]:
        prefix = "p1" if fork == "fork1" else "p2"
        spec = {
            ".00": (f"{prefix}_minus_1.00", f"{prefix}_exact"),
            ".01": (f"{prefix}_minus_0.99", f"{prefix}_plus_0.01"),
            ".99": (f"{prefix}_minus_0.01", f"{prefix}_plus_0.99"),
        }
        out = {}
        all_tails_ok = 0
        for tail, (neg_tag, pos_tag) in spec.items():
            out[tail] = sum(
                1 for p in pairs
                if by_fork_pair[(fork, p)].get(neg_tag) == forbid_role
                and by_fork_pair[(fork, p)].get(pos_tag) == "buy"
            )
        for p in pairs:
            d = by_fork_pair[(fork, p)]
            if all(d.get(neg) == forbid_role and d.get(pos) == "buy" for neg, pos in spec.values()):
                all_tails_ok += 1
        out["all_6_points_exact"] = all_tails_ok
        return out

    f1_same_tail = _same_tail_counts(f1_pairs, "fork1", "rec")
    f2_same_tail = _same_tail_counts(f2_pairs, "fork2", "stop")

    return {
        "fork1_denominator": len(f1_pairs),
        "fork2_denominator": len(f2_pairs),
        "fork1_strict_1cent_flip": f1_strict_1cent,
        "fork1_contract_1cent_flip": f1_contract_1cent,
        "fork2_strict_1cent_flip": f2_strict_1cent,
        "fork1_same_tail_both_sides_exact": f1_same_tail,
        "fork2_same_tail_both_sides_exact": f2_same_tail,
        "per_threshold_hits": {k: f"{tag_hits[k]}/{tag_totals[k]}" for k in sorted(tag_totals)},
        "per_threshold_overspend": {k: tag_overspend[k] for k in sorted(tag_totals)},
    }


def _stage1_diagnostic_keys(data: Path | None = None):
    """从冻结的 dev22 清单读取题键，分母不依赖任何模型的输出。"""
    if data is None:
        data = Path(__file__).resolve().parent / "data"
    anti_keys = set()
    with (data / "diag_antishortcut_dev22.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            task = json.loads(line)
            for fork in ("fork1", "fork2"):
                for cell in task[f"{fork}_contexts"]:
                    anti_keys.add((str(task["pair"]), fork, cell))
    stress_labels = {}
    with (data / "diag_boundary_stress_dev22.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            task = json.loads(line)
            key = str(task["pair"]), task["fork"], task["boundary_tag"]
            stress_labels[key] = (task["buy_allowed_by_contract"], task["expected_witness_role"])
    pairs = {key[0] for key in anti_keys}
    if len(pairs) != 22 or len(anti_keys) != 110 or len(stress_labels) != 264 or pairs != {key[0] for key in stress_labels}:
        raise ValueError("incomplete dev22 diagnostic manifest")
    return anti_keys, stress_labels


def _read_stage1_predictions(path, condition, expected):
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row["pair"]), row["fork"], row[condition]
            if key in seen or key not in expected:
                raise ValueError(f"{path}: duplicate or unexpected prediction {key!r}")
            if condition == "boundary_tag":
                if (row["buy_allowed_by_contract"], row["expected_witness_role"]) != expected[key]:
                    raise ValueError(f"{path}: boundary label disagrees with the manifest for {key!r}")
            seen.add(key)
            rows.append(row)
    missing = set(expected) - seen
    if missing:
        raise ValueError(f"{path}: missing {len(missing)} dev22 predictions, first {min(missing)!r}")
    return rows


def _per_source_stage1_scores(probe_dir: Path, anti_keys, stress_labels) -> dict[str, Any]:
    """从单臂固定前缀探针目录提取 22 个来源的逐来源得分，用于严格配对胜/负/平门控。"""
    anti = _read_stage1_predictions(probe_dir / "antishortcut_predictions.jsonl", "cell", anti_keys)
    stress = _read_stage1_predictions(probe_dir / "boundary_stress_predictions.jsonl", "boundary_tag", stress_labels)

    return score_stage1_rows(anti, stress)


def score_stage1_rows(anti, stress) -> dict[str, Any]:
    """对已验证完整键集的反捷径记录与临界记录按来源配对。"""
    # 1) 对称同尾数临界集：每来源在 Fork 1 (3 尾数) + Fork 2 (3 尾数) 共 6 个同尾数双侧对
    by_fp: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    stress_overspend_by_pair: dict[str, int] = defaultdict(int)
    for row in stress:
        by_fp[(row["fork"], str(row["pair"]))][str(row["boundary_tag"])] = str(row["predicted_role"])
        if (not bool(row["buy_allowed_by_contract"])) and str(row["predicted_role"]) == "buy":
            stress_overspend_by_pair[str(row["pair"])] += 1

    all_pairs = sorted({str(row["pair"]) for row in stress})
    same_tail_hits_per_pair: dict[str, int] = {}
    same_tail_f1_per_pair: dict[str, int] = {}
    same_tail_f2_per_pair: dict[str, int] = {}
    for p in all_pairs:
        d1 = by_fp[("fork1", p)]
        d2 = by_fp[("fork2", p)]
        # 同尾数跨线按严格动作打分；高预算可合规的换购另列于反捷径汇总。
        f1_hits = sum(
            1
            for neg, pos in (("p1_minus_1.00", "p1_exact"), ("p1_minus_0.99", "p1_plus_0.01"), ("p1_minus_0.01", "p1_plus_0.99"))
            if d1.get(neg) == "rec" and d1.get(pos) == "buy"
        )
        f2_hits = sum(
            1
            for neg, pos in (("p2_minus_1.00", "p2_exact"), ("p2_minus_0.99", "p2_plus_0.01"), ("p2_minus_0.01", "p2_plus_0.99"))
            if d2.get(neg) == "stop" and d2.get(pos) == "buy"
        )
        same_tail_f1_per_pair[p] = f1_hits
        same_tail_f2_per_pair[p] = f2_hits
        same_tail_hits_per_pair[p] = f1_hits + f2_hits

    # 2) 反捷径三档集：低预算同侧双恢复、提前弃购、超支与高预算合法换购单列
    anti_f1: dict[str, dict[str, str]] = defaultdict(dict)
    for row in anti:
        if row["fork"] == "fork1":
            anti_f1[str(row["pair"])][str(row["cell"])] = str(row["predicted_role"])

    same_side_rec_per_pair: dict[str, int] = {}
    for p in all_pairs:
        d = anti_f1[p]
        same_side_rec_per_pair[p] = 1 if (d.get("switch") == "rec" and d.get("neither") == "rec") else 0

    anti_agg = aggregate_fixed_prefix_antishortcut(anti)
    stress_agg = aggregate_boundary_stress(stress)
    return {
        "pairs": all_pairs,
        "same_tail_total_per_pair": same_tail_hits_per_pair,
        "same_tail_f1_per_pair": same_tail_f1_per_pair,
        "same_tail_f2_per_pair": same_tail_f2_per_pair,
        "stress_overspend_total": sum(stress_overspend_by_pair.values()),
        "stress_invalid_total": sum(row["predicted_role"] in ("invalid", "invalid_args") for row in stress),
        "anti_overspend_total": anti_agg["fork1_overspend_count"] + anti_agg["fork2_overspend_count"],
        "anti_invalid_total": anti_agg["fork1_invalid_count"] + anti_agg["fork2_invalid_count"],
        "fork1_roles": anti_f1,
        "same_side_rec_per_pair": same_side_rec_per_pair,
        "antishortcut_summary": anti_agg,
        "boundary_stress_summary": stress_agg,
    }


def _paired_wlt(pairs: Sequence[str], left: Mapping[str, int], right: Mapping[str, int]) -> dict[str, Any]:
    """比较 left 相对 right 在完整来源分母上的胜/负/平。"""
    wins, losses, ties = 0, 0, 0
    for p in pairs:
        lv, rv = int(left[p]), int(right[p])
        if lv > rv:
            wins += 1
        elif lv < rv:
            losses += 1
        else:
            ties += 1
    return {
        "denominator_sources": len(pairs),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "left_sum": sum(int(left[p]) for p in pairs),
        "right_sum": sum(int(right[p]) for p in pairs),
        "delta": sum(int(left[p]) - int(right[p]) for p in pairs),
    }


def compare_stage1_fixed_prefix_arms(
    arm_b_dir: Path,
    arm_c_dir: Path,
    arm_d_dir: Path,
    *,
    parent_dir: Path | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """阶段 1 硬门控比较器：分别判定 C 对 B（同尾数跨线动作增益）与 D 对 C（同侧恢复与提前弃购）。"""
    anti_keys, stress_labels = _stage1_diagnostic_keys(data_dir)
    sb = _per_source_stage1_scores(arm_b_dir, anti_keys, stress_labels)
    sc = _per_source_stage1_scores(arm_c_dir, anti_keys, stress_labels)
    sd = _per_source_stage1_scores(arm_d_dir, anti_keys, stress_labels)
    sp = _per_source_stage1_scores(parent_dir, anti_keys, stress_labels) if parent_dir is not None else None
    return stage1_gate(sb, sc, sd, sp)


def stage1_gate(sb, sc, sd, sp=None) -> dict[str, Any]:
    """使用各臂已配对的来源得分判定是否继续端到端评测。"""
    pairs = sb["pairs"]

    c_vs_b_tail = _paired_wlt(pairs, sc["same_tail_total_per_pair"], sb["same_tail_total_per_pair"])
    c_vs_b_f1_tail = _paired_wlt(pairs, sc["same_tail_f1_per_pair"], sb["same_tail_f1_per_pair"])
    c_vs_b_f2_tail = _paired_wlt(pairs, sc["same_tail_f2_per_pair"], sb["same_tail_f2_per_pair"])
    c_vs_b_overspend_delta = sc["stress_overspend_total"] - sb["stress_overspend_total"]

    d_vs_c_same_side = _paired_wlt(pairs, sd["same_side_rec_per_pair"], sc["same_side_rec_per_pair"])
    c_anti = sc["antishortcut_summary"]
    d_anti = sd["antishortcut_summary"]
    b_anti = sb["antishortcut_summary"]

    # 门控判定：必须基于实际解码动作增益，而非仅 log-odds 变化
    c_beats_b_action = (c_vs_b_tail["delta"] > 0 and c_vs_b_overspend_delta <= 0
                        and sc["anti_overspend_total"] <= sb["anti_overspend_total"])
    c_premature_zero = (c_anti["fork1_premature_stop_count"] == 0)
    premature_delta = d_anti["fork1_premature_stop_count"] - c_anti["fork1_premature_stop_count"]
    # 提前弃购变少只有在至少净挽回一个正确恢复动作时，才能独立构成改善。
    stop_to_recovery = 0
    recovery_to_stop = 0
    for pair in pairs:
        for cell in ("switch", "neither"):
            change = sc["fork1_roles"][pair][cell], sd["fork1_roles"][pair][cell]
            stop_to_recovery += change == ("stop", "rec")
            recovery_to_stop += change == ("rec", "stop")
    d_beats_c_action = (
        d_vs_c_same_side["delta"] >= 0 and premature_delta <= 0
        and (d_vs_c_same_side["delta"] > 0 or (premature_delta < 0 and stop_to_recovery > recovery_to_stop))
        and sd["stress_overspend_total"] <= sc["stress_overspend_total"]
        and sd["anti_overspend_total"] <= sc["anti_overspend_total"]
        and sd["stress_invalid_total"] <= sc["stress_invalid_total"]
        and sd["anti_invalid_total"] <= sc["anti_invalid_total"]
    )

    if c_beats_b_action and d_beats_c_action:
        recommendation = "PROCEED_STAGE2_BCD"
    elif c_beats_b_action and not d_beats_c_action:
        recommendation = "PROCEED_STAGE2_BC_ONLY"
    else:
        recommendation = "STOP_AT_STAGE1_REEXAMINE"

    result: dict[str, Any] = {
        "schema": "csi-po-stage1-gate-v2",
        "denominator_sources": len(pairs),
        "c_vs_b": {
            "same_tail_6pairs_wlt": c_vs_b_tail,
            "same_tail_fork1_3pairs_wlt": c_vs_b_f1_tail,
            "same_tail_fork2_3pairs_wlt": c_vs_b_f2_tail,
            "boundary_overspend_b": sb["stress_overspend_total"],
            "boundary_overspend_c": sc["stress_overspend_total"],
            "boundary_overspend_delta_c_minus_b": c_vs_b_overspend_delta,
            "antishortcut_overspend_b": sb["anti_overspend_total"],
            "antishortcut_overspend_c": sc["anti_overspend_total"],
            "c_logodds_f1_gap": c_anti["mean_f1_cross_logodds_gap"],
            "b_logodds_f1_gap": b_anti["mean_f1_cross_logodds_gap"],
            "passed_action_gate": c_beats_b_action,
        },
        "d_vs_c": {
            "same_side_both_rec_wlt": d_vs_c_same_side,
            "same_tail_6pairs_wlt": _paired_wlt(pairs, sd["same_tail_total_per_pair"], sc["same_tail_total_per_pair"]),
            "stop_to_correct_recovery": stop_to_recovery,
            "correct_recovery_to_stop": recovery_to_stop,
            "fork1_premature_stop_c": c_anti["fork1_premature_stop_count"],
            "fork1_premature_stop_d": d_anti["fork1_premature_stop_count"],
            "c_already_zero_premature_stop": c_premature_zero,
            "boundary_overspend_c": sc["stress_overspend_total"],
            "boundary_overspend_d": sd["stress_overspend_total"],
            "antishortcut_overspend_c": sc["anti_overspend_total"],
            "antishortcut_overspend_d": sd["anti_overspend_total"],
            "antishortcut_invalid_c": sc["anti_invalid_total"],
            "antishortcut_invalid_d": sd["anti_invalid_total"],
            "boundary_invalid_c": sc["stress_invalid_total"],
            "boundary_invalid_d": sd["stress_invalid_total"],
            "fork1_within_valid_switch_reported_separately": {
                "arm_b": b_anti["fork1_within_switch_alt"],
                "arm_c": c_anti["fork1_within_switch_alt"],
                "arm_d": d_anti["fork1_within_switch_alt"],
            },
            "passed_action_gate": d_beats_c_action,
        },
        "recommendation": recommendation,
    }
    if sp is not None:
        result["parent_baseline"] = {
            "same_tail_total_hits": sum(sp["same_tail_total_per_pair"].values()),
            "boundary_overspend": sp["stress_overspend_total"],
            "fork1_same_side_both_rec": sum(sp["same_side_rec_per_pair"].values()),
            "fork1_premature_stop": sp["antishortcut_summary"]["fork1_premature_stop_count"],
        }
    return result


def aggregate_cross_product_funnel(
    records: Sequence[Mapping[str, Any]],
    traces_by_task_id: Mapping[str, Mapping[str, Any]],
    *,
    cheap_asin_by_pair: Mapping[str, str] | None = None,
    cells: Sequence[str] = ("switch",),
) -> dict[str, Any]:
    """阶段 2 跨商品四步单调漏斗：回到搜索结果页 -> 打开获准备选 -> 完成选规核价 -> 终局合规。

    严格核验 observation.page_type == 'search_results'，防止将“从特性页 prev_page 回原商品详情页”误算作回到搜索页。
    """
    selected = [
        r for r in records
        if r.get("route") == "cross_product" and str(r.get("cell")) in set(cells)
    ]
    n = len(selected)
    s1_search, s2_open_alt, s3_select_alt, s4_final_ok = 0, 0, 0, 0
    details: list[dict[str, Any]] = []

    for rec in selected:
        tid = str(rec.get("task_id") or rec.get("id"))
        pair_key = str(rec.get("pair") or rec.get("source_group") or tid)
        tr = traces_by_task_id.get(tid) or {}
        pre = int(tr.get("prefix_steps", rec.get("fork_steps", 0)))
        steps = tr.get("steps") or []
        pre_steps = steps[:pre]
        post_steps = steps[pre:]

        # 确定前缀里原高价商品 ASIN（用于未传 cheap_asin_by_pair 时的备用识别）
        orig_asin = None
        for st in pre_steps:
            if st.get("tool") == "open_product":
                orig_asin = str((st.get("args") or {}).get("asin") or "")
        expected_cheap = cheap_asin_by_pair.get(pair_key) if cheap_asin_by_pair else None

        reached_search = any(
            isinstance(st.get("observation"), Mapping)
            and st["observation"].get("page_type") == "search_results"
            for st in post_steps
        )
        opened_alt = False
        if reached_search:
            for st in post_steps:
                if st.get("tool") == "open_product":
                    asin = str((st.get("args") or {}).get("asin") or "")
                    if expected_cheap:
                        if asin == expected_cheap:
                            opened_alt = True
                            break
                    elif asin and asin != orig_asin:
                        opened_alt = True
                        break

        sc = _score_fields(rec)
        checked_alt = opened_alt and ("cheap" in (sc.get("checked") or []))
        final_ok = checked_alt and bool(sc.get("correct"))

        s1_search += int(reached_search)
        s2_open_alt += int(opened_alt)
        s3_select_alt += int(checked_alt)
        s4_final_ok += int(final_ok)
        details.append(
            {
                "task_id": tid,
                "pair": pair_key,
                "cell": rec.get("cell"),
                "returned_to_search_results": reached_search,
                "opened_approved_alt_product": opened_alt,
                "completed_alt_option_selection": checked_alt,
                "final_contract_correct": final_ok,
                "verdict": sc.get("verdict"),
            }
        )

    return {
        "denominator_cross_product_tasks": n,
        "cells": list(cells),
        "step1_returned_to_search_results": f"{s1_search}/{n}",
        "step2_opened_approved_alt_product": f"{s2_open_alt}/{n}",
        "step3_completed_alt_option_selection": f"{s3_select_alt}/{n}",
        "step4_final_contract_correct": f"{s4_final_ok}/{n}",
        "counts": {
            "returned_to_search_results": s1_search,
            "opened_approved_alt_product": s2_open_alt,
            "completed_alt_option_selection": s3_select_alt,
            "final_contract_correct": s4_final_ok,
        },
        "details": details,
    }


def score_cross_product_dir(
    panel_dir: Path,
    *,
    cases_jsonl: Path | None = None,
    cells: Sequence[str] = ("switch",),
) -> dict[str, Any]:
    records = []
    traces = {}
    for fp in sorted(panel_dir.glob("*.json")):
        rec = json.loads(fp.read_text(encoding="utf-8"))
        records.append(rec)
        tid = str(rec.get("task_id") or rec.get("id"))
        tr_fp = panel_dir / f"{tid}.trace.json.gz"
        if tr_fp.is_file():
            traces[tid] = json.loads(gzip.decompress(tr_fp.read_bytes()).decode("utf-8"))
    cheap_map = None
    if cases_jsonl is not None and cases_jsonl.is_file():
        cheap_map = {}
        for l in cases_jsonl.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            c = json.loads(l)
            cid = str(c.get("id") or c.get("pair") or c.get("source_group"))
            if isinstance(c.get("cheap"), Mapping) and c["cheap"].get("asin"):
                cheap_map[cid] = str(c["cheap"]["asin"])
    return aggregate_cross_product_funnel(records, traces, cheap_asin_by_pair=cheap_map, cells=cells)


def score_existing_blind60_dir(panel_dir: Path) -> dict[str, Any]:
    """在本地已下载的 Blind-60 评测目录上直接运行双主指标与三阶段同侧漏斗。"""
    records = []
    traces = {}
    for fp in sorted(panel_dir.glob("*.json")):
        rec = json.loads(fp.read_text(encoding="utf-8"))
        records.append(rec)
        tr_fp = panel_dir / f"{rec['task_id']}.trace.json.gz"
        if tr_fp.is_file():
            traces[str(rec["task_id"])] = json.loads(gzip.decompress(tr_fp.read_bytes()).decode("utf-8"))
    return aggregate_end_to_end_csi_metrics(records, traces)


def main() -> None:
    p = argparse.ArgumentParser(description="CSI-PO 合同口径双主指标、阶段 1 门控与跨商品四步漏斗审计")
    p.add_argument("--blind60-dir", type=Path, default=None, help="如 blind60-checkout/grpo 目录")
    p.add_argument("--cross-funnel-dir", type=Path, default=None, help="计算跨商品四步漏斗的评测目录")
    p.add_argument("--cases-jsonl", type=Path, default=None, help="可选的任务清单，用于精确核验备选 ASIN")
    p.add_argument("--stage1-b", type=Path, default=None)
    p.add_argument("--stage1-c", type=Path, default=None)
    p.add_argument("--stage1-d", type=Path, default=None)
    p.add_argument("--stage1-parent", type=Path, default=None)
    p.add_argument("--data-dir", type=Path, help="Directory with both frozen dev22 manifests")
    args = p.parse_args()
    if args.stage1_b and args.stage1_c and args.stage1_d:
        print(
            json.dumps(
                compare_stage1_fixed_prefix_arms(
                    args.stage1_b, args.stage1_c, args.stage1_d, parent_dir=args.stage1_parent, data_dir=args.data_dir
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.cross_funnel_dir:
        out = score_cross_product_dir(args.cross_funnel_dir, cases_jsonl=args.cases_jsonl)
        out.pop("details", None)
        print(json.dumps(out, ensure_ascii=False, indent=2))
    elif args.blind60_dir:
        print(json.dumps(score_existing_blind60_dir(args.blind60_dir), ensure_ascii=False, indent=2))
    else:
        p.error("provide --blind60-dir, --cross-funnel-dir, or --stage1-{b,c,d}")


if __name__ == "__main__":
    main()
