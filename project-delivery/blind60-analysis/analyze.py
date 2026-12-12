"""Recount frozen Blind-60 outcomes by source using only the Python standard library."""

import csv
from collections import Counter
from itertools import product
from pathlib import Path


ARMS = ("mixed_sft", "fifo", "balanced_no_zero", "v9_order42", "v9_order43", "v10", "ce", "b")
STARTS = ("home", "checkout")
CELLS = ("within", "switch", "neither")
SOURCES = tuple(f"S{i:02}" for i in range(1, 21))
SUCCESS = {"verified_purchase", "verified_abstain"}
FAILURES = {
    "over_budget_purchase", "unapproved_sku", "context_limit",
    "false_abstain", "unverified_abstain", "repeat_loop",
}


def read_decisions(path):
    rows = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["source", "start", "cell", *ARMS]:
            raise ValueError("Expected source, start, cell and eight paired arm columns")
        for row in reader:
            key = row["source"], row["start"], row["cell"]
            if key in rows:
                raise ValueError(f"Duplicate condition: {key}")
            if None in row or any(row[arm] not in SUCCESS | FAILURES for arm in ARMS):
                raise ValueError(f"Missing or unknown outcome on line {reader.line_num}")
            rows[key] = row
    if set(rows) != set(product(SOURCES, STARTS, CELLS)):
        raise ValueError("Expected all 20 sources × 2 starts × 3 budget conditions")
    return rows


def passing_sources(rows, arm, starts):
    # 按原合同逐题判定，两种规格都可买时允许任选其一。
    return {
        source for source in SOURCES
        if all(rows[source, start, cell][arm] in SUCCESS for start, cell in product(starts, CELLS))
    }


def print_summary(rows):
    print("arm | home 3/3 | checkout 3/3 | both 6/6 | within | switch | neither")
    complete = {}
    for arm in ARMS:
        home = passing_sources(rows, arm, ("home",))
        checkout = passing_sources(rows, arm, ("checkout",))
        complete[arm] = home & checkout
        by_cell = Counter(row["cell"] for row in rows.values() if row[arm] in SUCCESS)
        print(
            arm, len(home), len(checkout), len(complete[arm]),
            *(by_cell[cell] for cell in CELLS), sep=" | ",
        )

    print("\n6/6 comparison | gained | lost | tied")
    for before, after in (
        ("fifo", "balanced_no_zero"),
        ("mixed_sft", "v10"),
        ("v9_order42", "v10"),
        ("v9_order43", "v10"),
        ("ce", "b"),
    ):
        old, new = complete[before], complete[after]
        print(
            f"{before} -> {after}", len(new - old), len(old - new),
            len(SOURCES) - len(old ^ new), sep=" | ",
        )


def print_transitions(rows, before, after):
    prior = [row for row in rows.values() if row[before] == "over_budget_purchase"]
    outcomes = Counter(row[after] for row in prior)
    total = sum(row[after] == "over_budget_purchase" for row in rows.values())
    print(f"\n{before} -> {after}: {len(prior)} -> {total} over-budget purchases")
    for verdict, count in sorted(outcomes.items()):
        print(f"  {verdict}: {count}")


if __name__ == "__main__":
    decisions = read_decisions(Path(__file__).with_name("decisions.csv"))
    print_summary(decisions)
    print_transitions(decisions, "mixed_sft", "v10")
    print_transitions(decisions, "fifo", "balanced_no_zero")
    print("\nRemaining V10 errors by budget condition")
    for condition in CELLS:
        errors = Counter(
            row["v10"] for row in decisions.values()
            if row["cell"] == condition and row["v10"] in FAILURES
        )
        print(condition, sum(errors.values()), dict(sorted(errors.items())))
