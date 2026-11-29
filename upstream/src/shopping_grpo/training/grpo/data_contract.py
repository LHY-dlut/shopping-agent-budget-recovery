"""Validate versioned GRPO mixtures against raw data, registry IDs and excluded source groups."""
import json
from pathlib import Path

from shopping_grpo.environment.approved_tasks import digest, load_registry_document
from shopping_grpo.environment.observation import render_json_observation

SCHEMA = "shopping-grpo-approved-mixture-v1"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical_prompt(system, instruction, initial_state):
    return [{"role": "system", "content": system},
            {"role": "user", "content": instruction + "\n" + render_json_observation(initial_state)}]


def validate_data(path, root, registry_path=None):
    """Return the audited manifest. All paths are relative to its own data directory."""
    import pyarrow.parquet as pq
    path, root = Path(path).resolve(), Path(root).resolve()
    folder = path.parent
    manifest = read(folder / "manifest.json")
    if manifest.get("schema") != SCHEMA:
        raise ValueError("unknown approved GRPO data schema")
    tools = (folder / manifest["tool_config_file"]).resolve()
    if not tools.is_relative_to(folder) or digest(tools) != manifest["tool_config_sha256"]:
        raise ValueError("frozen SFT/GRPO tool schema differs")
    registry_file = (folder / manifest["registry_file"]).resolve()
    if not registry_file.is_relative_to(folder) or registry_path is not None and registry_file != Path(registry_path).resolve():
        raise ValueError("registry differs from the data contract")
    registry = load_registry_document(registry_file)
    if digest(registry_file) != manifest["registry_sha256"]:
        raise ValueError("registry checksum mismatch")
    tasks = {t["task_id"]: t for t in registry["tasks"]}
    split = read(root / "data/sft_curriculum/manifest.json")
    if digest(root / "data/sft_curriculum/manifest.json") != manifest["sft_split_sha256"]:
        raise ValueError("SFT split lineage mismatch")
    protected = {i for b in split["buckets"].values() for i in b["validation_task_ids"]}
    protected.update(r["task_id"] for r in (
        json.loads(s) for s in (root / "data/evaluation/tasks.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()))
    exclusion_file = (folder / manifest["exclusion_file"]).resolve()
    if not exclusion_file.is_relative_to(folder) or digest(exclusion_file) != manifest["exclusion_sha256"]:
        raise ValueError("source exclusion manifest changed")
    exclusions = read(exclusion_file)
    for values in exclusions["groups"].values():
        protected.update(values)
    protected.update(i for t in registry["tasks"] if t["split"] != "train" for i in t["source_task_ids"])
    if sorted(protected) != manifest["excluded_sources"]:
        raise ValueError("evaluation source exclusion closure differs")
    raw_path = root / "data/grpo/train.parquet"
    if digest(raw_path) != manifest["source_grpo_sha256"]:
        raise ValueError("raw GRPO source lineage mismatch")
    raw = pq.read_table(raw_path).to_pylist()
    original = {r["extra_info"]["task_id"]: r for r in raw}
    expected_native = set(original) - protected
    clean = (folder / manifest["ordinary_file"]).resolve()
    if not clean.is_relative_to(folder):
        raise ValueError("ordinary pool escapes data directory")
    if digest(clean) != manifest["ordinary_sha256"]:
        raise ValueError("ordinary clean pool checksum mismatch")
    clean_rows = pq.read_table(clean).to_pylist()
    if {r["extra_info"]["task_id"] for r in clean_rows} != expected_native or len(clean_rows) != len(expected_native):
        raise ValueError("ordinary pool removed or duplicated unexpected tasks")
    for r in clean_rows:
        if r != original[r["extra_info"]["task_id"]]:
            raise ValueError("ordinary filtering modified another record")
    train_sources, val_sources = set(), set()
    for name, spec in manifest["datasets"].items():
        if spec.get("split") not in {"train", "validation"}:
            raise ValueError("unknown executable split")
        file = (folder / name).resolve()
        if not file.is_relative_to(folder) or digest(file) != spec["sha256"]:
            raise ValueError("GRPO dataset checksum mismatch: " + name)
        rows = pq.read_table(file).to_pylist()
        if len(rows) != spec["rows"]:
            raise ValueError("GRPO row count mismatch")
        seen = set()
        for r in rows:
            info = r["extra_info"]
            tid = info["task_id"]
            if tid in seen:
                raise ValueError("duplicated GRPO task")
            seen.add(tid)
            if info["registry_sha256"] != manifest["registry_sha256"]:
                raise ValueError("sample bound to a different task registry")
            if tid in tasks:
                t = tasks[tid]
                sources, instruction = t["source_task_ids"], t["instruction"]
                if info["case_id"] != t["case_id"] or info["task_family"] != "approved_recovery_v1":
                    raise ValueError("sample does not identify its registry case")
                if spec["split"] == "train" and t["split"] != "train" or spec["split"] == "validation" and t["split"] != "validation":
                    raise ValueError("registry split used in the wrong dataset")
            else:
                if tid not in expected_native or info["case_id"] is not None or info["task_family"] != "native":
                    raise ValueError("unknown ordinary sample")
                sources = [tid]
                instruction = original[tid]["prompt"][-1]["content"].removeprefix("Instruction: ").strip()
            if info["source_task_ids"] != sources or r["prompt"] != canonical_prompt(
                manifest["system_prompt"], instruction, manifest["initial_observation"]):
                raise ValueError("sample instruction/source/JSON state differs from its task")
            if spec["split"] == "train":
                if set(sources) & protected:
                    raise ValueError("evaluation source leaked into GRPO training")
                train_sources.update(sources)
            else:
                val_sources.update(sources)
        if sorted(seen) != spec["task_ids"]:
            raise ValueError("frozen task ID set differs")
    if train_sources & val_sources:
        raise ValueError("train/validation source overlap")
    if path.name not in manifest["datasets"]:
        raise ValueError("requested GRPO input is not a frozen executable dataset")
    return manifest
