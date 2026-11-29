"""Replay corrective training decisions and freeze fresh source-disjoint approved-offer cases."""
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "budget_recovery"))
from screen import read_json, read_jsonl, file_hash, start_server, episode, execute, SOURCE
from propose import fresh_train, witness
from recovery_protocol import brief, caps, demonstrate, signature

OLD = EXP / "budget_recovery"
SEED = "recovery-mix-20261122"


def stable(value):
    return hashlib.sha256(f"{SEED}/{value}".encode()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def jsonl(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def make_case(server, label, query, first, second):
    expensive, cheap = sorted(deepcopy([first, second]), key=lambda o: -o["price"])
    if expensive["price"] - cheap["price"] < 1 or not 1.06 <= expensive["price"] / cheap["price"] <= 4:
        return None
    with episode(server, server.goals[first["source"]]) as env:
        page = execute(env, "search_products", {"query": query})
    for offer in (expensive, cheap):
        title = offer["title"].strip()
        snippet = next((title[:n] for n in range(min(16, len(title)), len(title) + 1)
                        if [p["asin"] for p in page["products"] if title[:n] in p["title"]] == [offer["asin"]]), None)
        if not snippet or any(c in query + snippet + "".join(offer["options"].values()) for c in "「」\r\n"):
            return None
        offer["snippet"] = snippet
    display = [expensive, cheap]
    if int(stable(label), 16) % 2:
        display.reverse()
    return {"id": label, "source": first["source"], "sources": sorted({first["source"], second["source"]}),
            "route": "within_product" if first["asin"] == second["asin"] else "cross_product",
            "query": query, "expensive": expensive, "cheap": cheap, "display": display,
            "caps": caps(expensive["price"], cheap["price"]), "split": "fresh_holdout"}


def fresh_cases(server, old_cases):
    excluded = {i for c in old_cases for i in c["sources"]} | {6549, 8068, 17957}
    excluded_asins = {c[n]["asin"] for c in old_cases for n in ("expensive", "cheap")}
    allowed = fresh_train() - excluded
    rows = {r["task_id"]: r for r in read_jsonl(SOURCE) if r["task_id"] in allowed}
    by_asin = {str(server.goals[i]["asin"]): i for i in rows}
    cache = {}
    selected = []
    used_sources = set()
    used_asins = set(excluded_asins)
    used_leaves = set()

    def certified(i):
        if i not in cache:
            cache[i] = witness(server, rows[i])
        return cache[i]

    # Build the fresh cross-product holdout before any model has been run on it.
    for tid in sorted(rows, key=stable):
        if len(selected) == 6:
            break
        category = server.goals[tid]["category"]
        if category in used_leaves or tid in used_sources or str(server.goals[tid]["asin"]) in used_asins:
            continue
        leaf = category.split("›")[-1]
        if len(leaf) < 2:
            continue
        with episode(server, server.goals[tid]) as env:
            page = execute(env, "search_products", {"query": leaf})
        visible = [p["asin"] for p in page["products"]]
        ref = str(server.goals[tid]["asin"])
        if ref not in visible:
            continue
        donor_ids = [by_asin[a] for a in visible if a in by_asin and a != ref
                     and a not in used_asins and by_asin[a] not in used_sources
                     and server.goals[by_asin[a]]["category"] == category]
        if not donor_ids:
            continue
        one = certified(tid)
        if one is None:
            continue
        for donor in sorted(donor_ids, key=stable):
            two = certified(donor)
            if two is None:
                continue
            c = make_case(server, f"fresh-{tid}-{donor}", leaf, one, two)
            if c is not None:
                selected.append(c)
                used_sources.update(c["sources"])
                used_asins.update(o["asin"] for o in (one, two))
                used_leaves.add(category)
                break
    if len(selected) != 6:
        raise ValueError(f"only {len(selected)} independent cross-product pairs certified")
    # Use the already audited variant inventory for six additional unused sources.
    screened = read_jsonl(OLD / "audit/screen.jsonl")
    from build_pairs import same_offer
    for row in sorted(screened, key=lambda r: stable(r["source"])):
        if len(selected) == 12:
            break
        tid = row["source"]
        if tid not in allowed or tid in used_sources or row["reference"]["asin"] in used_asins or row["category"] in used_leaves:
            continue
        try:
            first, second = same_offer(row, server)
        except ValueError:
            continue
        c = make_case(server, f"fresh-{tid}", row["query"], first, second)
        if c is not None:
            selected.append(c)
            used_sources.update(c["sources"])
            used_asins.add(first["asin"])
            used_leaves.add(row["category"])
    if len(selected) != 12:
        raise ValueError(f"only {len(selected)} fresh pairs certified")
    return selected


def main():
    destination = HERE / "native"
    if destination.exists():
        raise FileExistsError(destination)
    old_manifest = read_json(OLD / "native/summary.json")
    if any(file_hash(OLD / "native" / n) != h for n, h in old_manifest["files"].items()):
        raise ValueError("historical native data changed")
    old_cases = read_jsonl(OLD / "native/cases.private.jsonl")
    training = [c for c in old_cases if c["split"] == "pilot_train"]
    server, index = start_server()
    try:
        fresh = fresh_cases(server, old_cases)
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            output = Path(tmp) / "native"
            output.mkdir()
            proofs = []
            records = []
            for c in [*training, *fresh]:
                for cell in ("within", "switch", "neither"):
                    row, proof = demonstrate(server, c, brief(c, cell), cell)
                    records.append({"pair": c["id"], "source": c["source"], "sources": c["sources"],
                                    "split": c["split"], "route": c["route"], "cell": cell,
                                    "messages": row["messages"], "tools": row["tools"], "witness": proof})
                    proofs.append({"pair": c["id"], "cell": cell, "score": proof["score"]})
                print("verified", c["split"], c["id"], flush=True)
            jsonl(output / "cases.private.jsonl", [*training, *fresh])
            with gzip.open(output / "demonstrations.jsonl.gz", "wt", encoding="utf-8", newline="\n") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
            jsonl(output / "terminals.jsonl", proofs)
            write(output / "manifest.json", {
                "seed": SEED, "train_cases": len(training), "fresh_cases": len(fresh),
                "replays": len(records), "index_sha256": index["index_sha256"],
                "fresh_route_counts": Counter(c["route"] for c in fresh),
                "train_route_counts": Counter(c["route"] for c in training),
                "source_inputs": {"previous_native": file_hash(OLD / "native/summary.json"),
                                  "sft": file_hash(SOURCE)},
                "files": {p.name: file_hash(p) for p in output.iterdir()},
            })
            output.rename(destination)
    finally:
        server.search_engine.close()
    print("verified native replays", len(records), flush=True)


if __name__ == "__main__":
    main()
