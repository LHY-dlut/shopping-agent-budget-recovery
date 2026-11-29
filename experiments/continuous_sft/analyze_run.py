"""Summarize task pairing, request costs, and the pre-purchase budget intervention."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import tarfile
import paired_sft as pilot
import budget_probe
import history_probe

base=pilot.base


def check_budget_traces(session, name, arms, snapshot):
    cases=base.read_json(budget_probe.FROZEN)["cases"]
    counts={}
    for arm in arms:
        receipt=pilot.receipt(session,"prompted_base" if arm=="plain_base" else arm).copy()
        receipt.pop("prompt_sha256",None)
        folder=pilot.HERE/"outputs"/session/name/arm
        completed=0
        for case in cases:
            for cell,cap in zip(("within","over"),case["caps"]):
                p=folder/f"{case['source']}-{cell}.json"
                if not p.exists():continue
                row=base.read_json(p)
                if (row["source"],row["cell"],row["arm"])!=(case["source"],cell,arm) or row["actor" if snapshot else "lineage"]!=receipt:
                    raise ValueError("mismatched probe checkpoint or cell")
                if row["status"]=="running":continue
                if len(row["turns"])!=1 or row["turns"][0]["decision"]!=1:
                    raise ValueError("single-decision protocol violated")
                card=row["served_model" if snapshot else "card"]
                if card["id"]!=receipt["alias"] or card["root"]!=receipt["root"] or card["max_model_len"]!=40960:
                    raise ValueError("model card mismatch")
                if snapshot and (row["cap"],row["observed_price"])!=(cap,case["price"]):
                    raise ValueError("budget changed")
                completed+=1
        counts[arm]=completed
    return counts


def run(session):
    pilot.report(session)
    budget_probe.summarize(session)
    history_probe.report(session)
    root=pilot.HERE/"outputs"/session
    evidence=pilot.HERE/"checks"/session
    manifest,_,truth=base.panel()
    protocol=base.locked(manifest)
    cohorts={}
    for arm in ("base",*base.RULES,*pilot.ARMS):
        src=base.REAL if arm in ("base",*base.RULES) else root
        rows=pilot.read_arm(src,arm,manifest,truth,pilot.protocol_for_arm(protocol,arm))
        finished=[r for r in rows.values() if "grade" in r]
        both_pass=[s for s in manifest["sources"] if sum(r["source"]==s and r["grade"]["verified"] for r in finished)==2]
        by_cell={cell:{"finished":sum(r["cell"]==cell for r in finished),
                       "verified":sum(r["cell"]==cell and r["grade"]["verified"] for r in finished)}
                 for cell in {t["cell"] for t in truth.values()}}
        lengths=[]
        for r in finished:
            with gzip.open(src/arm/(r["id"]+".trace.json.gz"),"rt",encoding="utf-8") as f:
                transcript=json.load(f)
            if transcript["run_id"]!=r["run_id"]: raise ValueError("row and trace have different attempt IDs")
            lengths.extend(i["elapsed_seconds"] for i in transcript.get("model_turns",[]) if "elapsed_seconds" in i)
        cohorts[arm]={"both_siblings_verified":len(both_pass),"source_count":len(manifest["sources"]),"cells":by_cell,
                      "total_task_seconds":sum(r["seconds"] for r in finished),"requests":len(lengths),
                      "median_request_seconds":statistics.median(lengths) if lengths else None,
                      "tokens":{k:sum(r.get("tokens",{}).get(k) or 0 for r in finished) for k in ("prompt_tokens","completion_tokens")}}
    verified_archives={}
    for arm in pilot.TRAINED:
        ck=evidence/arm
        archive=ck/(arm+".adapter.tar.gz")
        expected=(ck/"weights.sha256").read_text().splitlines()[0].split()[0]
        with tarfile.open(archive) as tar:
            if sorted(tar.getnames())!=["adapter_config.json","adapter_model.safetensors"]:
                raise ValueError("unexpected adapter contents")
            if hashlib.file_digest(tar.extractfile("adapter_model.safetensors"),"sha256").hexdigest()!=expected:
                raise ValueError("adapter tensor file differs from server receipt")
        with archive.open("rb") as f:
            archive_hash=hashlib.file_digest(f,"sha256").hexdigest()
        if archive_hash!=(ck/(archive.name+".sha256")).read_text().split()[0]:raise ValueError("archive sha mismatch")
        verified_archives[arm]={"adapter_sha256":expected,"archive_sha256":archive_hash,
                                "initial_tensors":(ck/"initial-tensors.sha256").read_text().strip()}
    if len({r["initial_tensors"] for r in verified_archives.values()})!=1:raise ValueError("arms started from different LoRA parameters")
    base.atomic(root/"run-analysis.json",{"panels":cohorts,"verified_archives":verified_archives,
                "checked_snapshot_attempts":check_budget_traces(session,"budget-probe",budget_probe.ARMS,True),
                "checked_history_attempts":check_budget_traces(session,"budget-history",history_probe.ARMS,False)})
    cases=base.read_json(budget_probe.FROZEN)["cases"]
    with (root/"budget-probe"/"by_source.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f); w.writerow(["source","within_cap","over_cap","displayed_price","arm","within_action","over_action","within_status","over_status"])
        for c in cases:
            for arm in budget_probe.ARMS:
                rs=[]
                for cell in ("within","over"):
                    p=root/"budget-probe"/arm/f"{c['source']}-{cell}.json"
                    rs.append(base.read_json(p) if p.is_file() else {})
                w.writerow([c["source"],*c["caps"],c["price"],arm,*[r.get("action") for r in rs],*[r.get("verdict","missing") for r in rs]])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("session")
    run(p.parse_args().session)
