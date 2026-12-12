"""Recompute decoded-action counts and the stage-1 gate from anonymous dev22 roles."""

import csv
import json
from collections import Counter
from pathlib import Path

from eval_csi_metrics import score_stage1_rows, stage1_gate


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parents[1] / "project-delivery" / "offline-preference-20261203"
ARMS = ("parent", "CE", "B", "C", "D")
ROLES = {"buy", "rec", "stop", "other", "other_option", "invalid", "invalid_args"}
CELLS = {"fork1": ("within", "switch", "neither"), "fork2": ("switch", "neither")}
OFFSETS = ("minus_1.00", "minus_0.99", "minus_0.01", "exact", "plus_0.01", "plus_0.99")


def load_roles(path):
    """Reject missing or repeated cases before scoring the 22 × (5 + 12) rows."""
    expected = set()
    for i in range(1, 23):
        for fork, cells in CELLS.items():
            tags = [f"p{fork[-1]}_{offset}" for offset in OFFSETS]
            for condition in (*cells, *tags):
                expected.add((f"S{i:02d}", fork, condition))

    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        key = row["source"], row["fork"], row["condition"]
        if key not in expected:
            raise ValueError(f"Unexpected or duplicate prefix: {key}")
        expected.remove(key)
        for arm in ARMS:
            if row[arm] not in ROLES:
                raise ValueError(f"Invalid role for {arm} at {key}")
        other = "rec" if row["fork"] == "fork1" else "stop"
        if row["C_candidate_role"] not in {"buy", other, "tie"}:
            raise ValueError(f"Unexpected candidate role at {key}")
    if expected:
        raise ValueError(f"Missing {len(expected)} prefixes")
    return rows


def summarize(rows, arm):
    anti, boundary = [], []
    for row in rows:
        fork, condition = row["fork"], row["condition"]
        item = dict(pair=row["source"], fork=fork, predicted_role=row[arm])
        if condition in CELLS[fork]:
            anti.append(dict(item, cell=condition))
        else:
            # The budget is below the current price on each minus_* prefix.
            allowed = "_minus_" not in condition
            fallback = "rec" if fork == "fork1" else "stop"
            boundary.append(dict(item, boundary_tag=condition, buy_allowed_by_contract=allowed,
                                 expected_witness_role="buy" if allowed else fallback))
    return score_stage1_rows(anti, boundary)


def verify():
    rows = load_roles(HERE / "dev22_roles.csv")
    scores = {arm: summarize(rows, arm) for arm in ARMS}
    gate = stage1_gate(scores["B"], scores["C"], scores["D"], scores["parent"])
    expected_gate = json.loads((REPORTS / "stage1-gate.json").read_bytes())
    # The published rows only contain discrete actions. Score gaps do not enter the gate.
    for field in ("c_logodds_f1_gap", "b_logodds_f1_gap"):
        del gate["c_vs_b"][field]
        del expected_gate["c_vs_b"][field]
    if gate != expected_gate:
        raise ValueError("Decoded actions disagree with the published stage-1 gate")

    paired = json.loads((REPORTS / "paired-summary.json").read_bytes())["probe"]
    for arm in ("CE", "B"):
        s = scores[arm]
        actual = {
            "same_tail_f1": sum(s["same_tail_f1_per_pair"].values()),
            "same_tail_f2": sum(s["same_tail_f2_per_pair"].values()),
            "same_side": sum(s["same_side_rec_per_pair"].values()),
            "fork1_early_stop": s["antishortcut_summary"]["fork1_premature_stop_count"],
            "fork2_both_correct": s["antishortcut_summary"]["fork2_cross_boundary_both_exact"],
            "anti_overspent": s["anti_overspend_total"],
            "boundary_overspent": s["stress_overspend_total"],
        }
        if actual != paired[arm]:
            raise ValueError(f"Decoded actions disagree with the published {arm} metrics")

    for arm, result in scores.items():
        hits = sum(result["same_tail_total_per_pair"].values())
        print(f"{arm:6s}  correct pairs {hits:3d}/132   over-budget buys {result['stress_overspend_total']:2d}/264")
    candidate = summarize(rows, "C_candidate_role")
    candidate_hits = sum(candidate["same_tail_total_per_pair"].values())
    neither = [row for row in rows if row["fork"] == "fork2" and row["condition"] == "neither"]
    ranked_stop = sum(row["C_candidate_role"] == "stop" for row in neither)
    legal_stop = sum(row["C"] == "stop" for row in neither)
    tools = Counter(row["C_tool"] for row in neither)
    print(f"C pairwise ranking: {candidate_hits}/132")
    print(f"C fork2 neither: stop ranked above buy {ranked_stop}/22, "
          f"legal stop {legal_stop}/22, prev_page {tools['prev_page']}/22")
    print(gate["recommendation"])


if __name__ == "__main__":
    verify()
